#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 2: ORACLE_AND_NOISE_FLOOR

1. Solves the Weighted Oracle optimal control problem on the deterministic ODE plant
   to find smooth, biophysically feasible actuator trajectories u*(t) in [0, 1]^M.
2. Runs Oracle-RSSA (injecting u*(t) into the exact stochastic simulator) to measure
   the irreducible intrinsic noise floor sigma_plant(t | u*) of the host + plant.
3. Constructs calibrated time-varying "breathing" corridors delta_i(t) for:
     - Branch A ('branch_a_low_burden'): wider corridor tolerating shot noise to save ribosomes.
     - Branch B ('branch_b_strict_noise'): tight corridor hugging the intrinsic noise floor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.sim_kernels import (
    PlantSimulator,
    SimulationTrajectorySet,
    evaluate_ensemble_metrics,
)
from lib.spec import ProblemSpec, SafeFormula


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Weighted Oracle u*(t) and calibrate RSSA noise floor corridors."
    )
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--baseline", required=True, help="Path to openloop_baseline.json.")
    parser.add_argument("--n-cells", type=int, default=100, help="Number of Oracle-RSSA cells.")
    parser.add_argument("--n-knots", type=int, default=18, help="Number of spline control knots for u*(t).")
    parser.add_argument("--seed", type=int, default=101, help="Random seed for Oracle-RSSA.")
    parser.add_argument("--out-oracle", default="oracle_profile.json", help="Output Oracle profile JSON.")
    parser.add_argument("--out-corridors", default="calibrated_corridors.json", help="Output corridors JSON.")
    return parser.parse_args()


def _knots_to_grid(
    u_knots_flat: np.ndarray,
    t_knots: np.ndarray,
    t_grid_min: np.ndarray,
    n_actuators: int,
) -> np.ndarray:
    """Interpolates knot matrix (n_knots, n_actuators) onto t_grid_min."""
    u_knots = u_knots_flat.reshape((len(t_knots), n_actuators))
    u_grid = np.empty((len(t_grid_min), n_actuators), dtype=np.float64)
    for a in range(n_actuators):
        u_grid[:, a] = np.interp(t_grid_min, t_knots, u_knots[:, a])
    return u_grid


def solve_weighted_oracle(
    spec: ProblemSpec,
    sim: PlantSimulator,
    t_grid_min: np.ndarray,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    n_knots: int = 18,
) -> Dict[str, Any]:
    """
    Finds optimal smooth actuator trajectories u*(t) minimizing tracking error,
    safety ceiling violations, ribosome starvation, and actuator effort/chattering.
    """
    n_act = sim.n_actuators
    sp_idx = spec.species_index()
    allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}

    # Pre-compile target observable formulas and scales
    compiled_targets: List[Tuple[str, SafeFormula, float, np.ndarray, float]] = []
    for tgt in spec.objective.targets:
        f_obs = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        y_ref = ref_curves[tgt.name]["smoothed"]
        scale = max(float(np.max(np.abs(y_ref))), 1.0)
        compiled_targets.append((tgt.name, f_obs, tgt.weight, y_ref, scale))

    t_knots = np.linspace(float(t_grid_min[0]), float(t_grid_min[-1]), int(n_knots))
    rib_floor = float(spec.objective.min_free_ribosomes)

    def objective_fn(u_flat: np.ndarray) -> float:
        u_grid = _knots_to_grid(u_flat, t_knots, t_grid_min, n_act)
        try:
            ode_res = sim.simulate_ode(t_grid_min, u_profile=u_grid)
        except RuntimeError:
            return 1e6

        traj = ode_res.species[0]      # (n_grid, n_species)
        phi_tx = ode_res.phi_tx[0]
        phi_tl = ode_res.phi_tl[0]
        mu_h = ode_res.mu_per_h[0]

        env: Dict[str, Any] = dict(spec.parameters)
        for name, idx in sp_idx.items():
            env[name] = traj[:, idx]
        env["t"] = t_grid_min
        env["phi_tx"] = phi_tx
        env["phi_tl"] = phi_tl
        env["mu"] = mu_h

        # 1. Trajectory tracking loss across all time points
        loss_track = 0.0
        for _, f_obs, weight, y_ref, scale in compiled_targets:
            obs_val = np.asarray(f_obs.evaluate(env), dtype=np.float64)
            if obs_val.ndim == 0:
                obs_val = np.full_like(t_grid_min, float(obs_val))
            norm_err = (obs_val - y_ref) / scale
            loss_track += weight * float(np.mean(norm_err ** 2))

        # 2. Safety ceiling penalty across all time points
        loss_safe = 0.0
        for sp_name, ceil_val in spec.objective.safety_ceilings.items():
            vals = traj[:, sp_idx[sp_name]]
            excess = np.maximum(0.0, (vals - ceil_val) / ceil_val)
            loss_safe += 12.0 * float(np.mean(excess ** 2))

        # 3. Free ribosome floor penalty
        rib_deficit = np.maximum(0.0, (rib_floor - phi_tl) / max(rib_floor, 0.1))
        loss_rib = 10.0 * float(np.mean(rib_deficit ** 2))

        # 4. Weighted Oracle effort + temporal smoothness penalty (prevents chattering)
        u_knots = u_flat.reshape((n_knots, n_act))
        loss_effort = 0.03 * float(np.mean(u_knots ** 2))
        du = np.diff(u_knots, axis=0)
        loss_smooth = 0.08 * float(np.mean(du ** 2))

        return loss_track + loss_safe + loss_rib + loss_effort + loss_smooth

    u_init = np.full(n_knots * n_act, 0.35, dtype=np.float64)
    bounds = [(0.0, 1.0)] * (n_knots * n_act)

    opt_res = minimize(
        objective_fn,
        u_init,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 140, "ftol": 1e-6, "eps": 1e-4},
    )

    u_star_grid = _knots_to_grid(opt_res.x, t_knots, t_grid_min, n_act)
    oracle_ode_sim = sim.simulate_ode(t_grid_min, u_profile=u_star_grid)

    return {
        "converged": bool(opt_res.success),
        "nit": int(opt_res.nit),
        "final_loss": float(opt_res.fun),
        "t_knots": t_knots.tolist(),
        "u_star_knots": opt_res.x.reshape((n_knots, n_act)).tolist(),
        "u_star_grid": u_star_grid,
        "oracle_ode_sim": oracle_ode_sim,
    }


def calibrate_corridors_from_oracle_rssa(
    spec: ProblemSpec,
    oracle_rssa: SimulationTrajectorySet,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """
    Measures the intrinsic plant noise floor sigma_plant(t | u*) from Oracle-RSSA
    and builds time-varying breathing corridors delta_i(t) for Branch A and Branch B.
    """
    n_cells, n_grid, _ = oracle_rssa.species.shape
    sp_idx = spec.species_index()
    allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}

    env: Dict[str, Any] = dict(spec.parameters)
    for name, idx in sp_idx.items():
        env[name] = oracle_rssa.species[:, :, idx]
    env["t"] = np.broadcast_to(oracle_rssa.t_grid_min[None, :], (n_cells, n_grid))
    env["phi_tx"] = oracle_rssa.phi_tx
    env["phi_tl"] = oracle_rssa.phi_tl
    env["mu"] = oracle_rssa.mu_per_h

    branch_a_corridors: Dict[str, Any] = {}
    branch_b_corridors: Dict[str, Any] = {}
    noise_floor_summary: Dict[str, Any] = {}

    for tgt in spec.objective.targets:
        f_obs = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        obs_vals = np.asarray(f_obs.evaluate(env), dtype=np.float64)
        if obs_vals.ndim == 0:
            obs_vals = np.full((n_cells, n_grid), float(obs_vals))

        y_ref = ref_curves[tgt.name]["smoothed"]
        ref_scale = max(float(np.max(np.abs(y_ref))), 1.0)

        oracle_mean = np.mean(obs_vals, axis=0)
        sigma_plant = np.std(obs_vals, axis=0)

        # Branch A: resource-economical corridor (tolerates natural shot noise)
        delta_a = np.maximum(0.05 * ref_scale, 2.2 * sigma_plant + 0.08 * ref_scale)

        # Branch B: strict variance-suppression corridor (hugs irreducible noise floor)
        delta_b = np.maximum(0.025 * ref_scale, 1.15 * sigma_plant + 0.02 * ref_scale)

        noise_floor_summary[tgt.name] = {
            "ref_scale": ref_scale,
            "mean_sigma_plant": float(np.mean(sigma_plant)),
            "max_sigma_plant": float(np.max(sigma_plant)),
            "mean_relative_cv": float(np.mean(sigma_plant / np.maximum(np.abs(oracle_mean), 0.1 * ref_scale))),
            "oracle_rssa_mean_traj": oracle_mean.tolist(),
            "sigma_plant_traj": sigma_plant.tolist(),
        }

        branch_a_corridors[tgt.name] = {
            "weight": tgt.weight,
            "ref_scale": ref_scale,
            "center_traj": y_ref.tolist(),
            "delta_traj": delta_a.tolist(),
            "lower_traj": (y_ref - delta_a).tolist(),
            "upper_traj": (y_ref + delta_a).tolist(),
        }

        branch_b_corridors[tgt.name] = {
            "weight": tgt.weight,
            "ref_scale": ref_scale,
            "center_traj": y_ref.tolist(),
            "delta_traj": delta_b.tolist(),
            "lower_traj": (y_ref - delta_b).tolist(),
            "upper_traj": (y_ref + delta_b).tolist(),
        }

    return {
        "system_name": spec.name,
        "t_grid_min": oracle_rssa.t_grid_min.tolist(),
        "noise_floor": noise_floor_summary,
        "branches": {
            "branch_a_low_burden": {
                "description": "Resource-economical branch: wider corridor + higher penalty on RNAP/ribosome load.",
                "w_corridor": 1.0,
                "w_safety": 12.0,
                "w_ribosome": 10.0,
                "w_resource": 1.8,
                "w_cvar": 0.4,
                "w_complexity": 0.15,
                "targets": branch_a_corridors,
            },
            "branch_b_strict_noise": {
                "description": "Strict variance-suppression branch: tight corridor + high CVaR tail penalty.",
                "w_corridor": 2.0,
                "w_safety": 15.0,
                "w_ribosome": 10.0,
                "w_resource": 0.4,
                "w_cvar": 1.6,
                "w_complexity": 0.05,
                "targets": branch_b_corridors,
            },
        },
    }


def main() -> int:
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    t_grid_min = np.asarray(baseline["t_grid_min"], dtype=np.float64)

    ref_curves: Dict[str, Dict[str, np.ndarray]] = {}
    for tgt_name, ref_dict in baseline["references"].items():
        ref_curves[tgt_name] = {
            "ideal": np.asarray(ref_dict["ideal"], dtype=np.float64),
            "smoothed": np.asarray(ref_dict["smoothed"], dtype=np.float64),
        }

    sim = PlantSimulator(spec)

    # 1. Solve Weighted Oracle optimal control u*(t) on ODE plant
    oracle_res = solve_weighted_oracle(
        spec=spec,
        sim=sim,
        t_grid_min=t_grid_min,
        ref_curves=ref_curves,
        n_knots=int(args.n_knots),
    )
    u_star_grid = oracle_res["u_star_grid"]

    # 2. Run Oracle-RSSA to measure irreducible plant noise floor sigma_plant(t | u*)
    oracle_rssa_sim = sim.simulate_rssa_ensemble(
        t_grid_min=t_grid_min,
        n_cells=int(args.n_cells),
        seed=int(args.seed),
        param_uncertainty=0.0,
        u_profile=u_star_grid,
    )

    oracle_ode_metrics = evaluate_ensemble_metrics(spec, oracle_res["oracle_ode_sim"], ref_curves)
    oracle_rssa_metrics = evaluate_ensemble_metrics(spec, oracle_rssa_sim, ref_curves)

    # 3. Calibrate breathing corridors for Branch A and Branch B
    corridors_payload = calibrate_corridors_from_oracle_rssa(spec, oracle_rssa_sim, ref_curves)

    # Check biophysical feasibility under ideal Oracle control
    max_ceil_viol = max(
        (c["time_fraction_violated"] for c in oracle_rssa_metrics["safety_ceilings"].values()),
        default=0.0,
    )
    rib_viol = oracle_rssa_metrics["ribosome_pool"]["time_fraction_violated"]
    feasible = bool(max_ceil_viol <= 0.15 and rib_viol <= 0.15)

    actuator_labels = [
     f"{a.mode}:{a.reaction or a.target_species}" for a in spec.active_actuators()
 ]

    oracle_payload = {
        "system_name": spec.name,
        "feasible_under_oracle": feasible,
        "optimizer": {
            "converged": oracle_res["converged"],
            "nit": oracle_res["nit"],
            "final_loss": oracle_res["final_loss"],
        },
        "actuators": actuator_labels,
        "t_grid_min": t_grid_min.tolist(),
        "t_knots": oracle_res["t_knots"],
        "u_star_knots": oracle_res["u_star_knots"],
        "u_star_grid": u_star_grid.tolist(),
        "oracle_ode": oracle_ode_metrics,
        "oracle_rssa": oracle_rssa_metrics,
    }

    Path(args.out_oracle).write_text(json.dumps(oracle_payload, indent=2), encoding="utf-8")
    Path(args.out_corridors).write_text(json.dumps(corridors_payload, indent=2), encoding="utf-8")

    # Diagnostic summary
    print(f"=== TRISMEGISTUS Stage 2 Oracle & Noise Floor: {spec.name} ===")
    print(f"Oracle Optimization : loss = {oracle_res['final_loss']:.4f} (iters = {oracle_res['nit']})")
    print(f"Target Feasibility  : {'PASS (Biophysically Reachable)' if feasible else 'WARNING (Tight Constraints)'}")
    print(f"Oracle-RSSA Ensemble: {args.n_cells} stochastic cells driven by u*(t)\n")

    print("--- Ideal Oracle-RSSA Target Tracking & Intrinsic Noise Floor ---")
    for tgt_name, m in oracle_rssa_metrics["targets"].items():
        nf = corridors_payload["noise_floor"][tgt_name]
        da_mean = float(np.mean(corridors_payload["branches"]["branch_a_low_burden"]["targets"][tgt_name]["delta_traj"]))
        db_mean = float(np.mean(corridors_payload["branches"]["branch_b_strict_noise"]["targets"][tgt_name]["delta_traj"]))
        print(
            f"  * {tgt_name:24s}: rel_err = {m['mean_rel_error']:.3f} | "
            f"sigma_plant = {nf['mean_sigma_plant']:.1f} | "
            f"corridor A/B = +/-{da_mean:.1f} / +/-{db_mean:.1f}"
        )

    print("\n--- Safety Ceilings & Host Burden Under Ideal Control u*(t) ---")
    for sp_name, c in oracle_rssa_metrics["safety_ceilings"].items():
        print(
            f"  * {sp_name:24s}: 95th_peak = {c['peak_95th']:.1f} / ceiling = {c['ceiling']:.1f} "
            f"({100.0 * c['time_fraction_violated']:.1f}% violated)"
        )

    rib = oracle_rssa_metrics["ribosome_pool"]
    print(
        f"  * {'Free Ribosomes (Phi_TL)':24s}: 5th_pct = {rib['min_phi_tl_5th']:.3f} / "
        f"floor = {rib['min_free_ribosomes_floor']:.3f} "
        f"({100.0 * rib['time_fraction_violated']:.1f}% violated)"
    )

    print("\n--- Mean Optimal Actuator Effort u*(t) ---")
    u_means = np.mean(u_star_grid, axis=0)
    u_peaks = np.max(u_star_grid, axis=0)
    for lbl, um, up in zip(actuator_labels, u_means, u_peaks):
        print(f"  * {lbl:24s}: mean = {um:.3f}, peak = {up:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
