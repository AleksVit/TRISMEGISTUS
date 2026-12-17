#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 2: ORACLE_AND_NOISE_FLOOR

1. Solves the Weighted Oracle optimal control problem on the deterministic ODE plant
   using importance-adaptive spline knots to resolve sharp pulses and transients.
2. Runs Oracle-RSSA (injecting u*(t) into the exact stochastic simulator) to measure
   the irreducible intrinsic noise floor sigma_plant(t | u*) of the host + plant.
3. Constructs calibrated time-varying "breathing" corridors delta_i(t) scaled to the
   local signal envelope and temporal importance weights w(t):
     - Branch A ('branch_a_low_burden'): wider corridor tolerating shot noise to save ribosomes.
     - Branch B ('branch_b_strict_noise'): tight corridor hugging the intrinsic noise floor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    parser.add_argument(
        "--corridor-center",
        choices=["reference", "oracle_ode", "oracle_rssa"],
        default="oracle_ode",
        help="Center trajectory for calibrated corridors: user 'reference', deterministic 'oracle_ode', or stochastic 'oracle_rssa' mean.",
    )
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


def _place_adaptive_knots(
    t_grid_min: np.ndarray,
    compiled_targets: List[Tuple[str, SafeFormula, float, np.ndarray, float, np.ndarray]],
    n_knots: int,
) -> np.ndarray:
    """
    Places spline control knots non-uniformly by blending uniform coverage (50%)
    with the cumulative temporal importance weights (50%) across targets so fast
    pulses and steep slew edges receive higher temporal resolution.
    """
    t0 = float(t_grid_min[0])
    t1 = float(t_grid_min[-1])
    if n_knots <= 2 or len(t_grid_min) <= 2:
        return np.linspace(t0, t1, max(2, int(n_knots)))

    agg_weights = np.zeros_like(t_grid_min, dtype=np.float64)
    total_w = 0.0
    for _, _, weight, _, _, t_weights in compiled_targets:
        agg_weights += float(weight) * t_weights
        total_w += float(weight)

    if total_w <= 1e-12 or float(np.sum(agg_weights)) <= 1e-12:
        return np.linspace(t0, t1, int(n_knots))

    agg_weights /= float(np.sum(agg_weights))
    uniform_weights = np.full_like(agg_weights, 1.0 / float(len(t_grid_min)))
    blended = 0.5 * uniform_weights + 0.5 * agg_weights

    cdf = np.cumsum(blended)
    cdf[0] = 0.0
    cdf /= max(float(cdf[-1]), 1e-12)

    quantiles = np.linspace(0.0, 1.0, int(n_knots))
    t_knots = np.interp(quantiles, cdf, t_grid_min)
    t_knots[0] = t0
    t_knots[-1] = t1

    # Enforce strictly increasing knot timestamps for np.interp stability
    min_gap = max((t1 - t0) / (10.0 * max(n_knots, 1)), 1e-4)
    for k in range(1, len(t_knots) - 1):
        if t_knots[k] <= t_knots[k - 1] + min_gap:
            t_knots[k] = min(t1 - min_gap * (len(t_knots) - 1 - k), t_knots[k - 1] + min_gap)
    return t_knots


def compute_temporal_importance_weights(
    t_grid_min: np.ndarray,
    y_ref: np.ndarray,
    n_bins: int = 12,
    alpha_vel: float = 1.0,
    alpha_acc: float = 0.5,
    max_contrast: float = 4.0,
) -> np.ndarray:
    """
    Computes normalized time-point weights w(t_j) (sum = 1) combining:
      1. Inverse-frequency rarity across amplitude bins (balances short pulses vs flat plateaus).
      2. First and second derivative slew-rate emphasis (sharpens rising/falling edges).
    Degenerates automatically to uniform 1/N_grid weights for constant setpoints.
    """
    n_grid = len(y_ref)
    if n_grid == 0:
        return np.array([], dtype=np.float64)

    y_min = float(np.min(y_ref))
    y_max = float(np.max(y_ref))
    if (y_max - y_min) <= 1e-9 or n_grid < 3:
        return np.full(n_grid, 1.0 / float(n_grid), dtype=np.float64)

    bins = np.linspace(y_min, y_max + 1e-9, int(n_bins) + 1)
    bin_idx = np.clip(np.digitize(y_ref, bins) - 1, 0, int(n_bins) - 1)
    counts = np.bincount(bin_idx, minlength=int(n_bins)).astype(np.float64)
    freq = counts[bin_idx] / float(n_grid)
    w_rarity = 1.0 / (freq + 0.05)
    w_rarity /= float(np.min(w_rarity))

    dy_raw = np.gradient(y_ref, t_grid_min)
    d2y_raw = np.gradient(dy_raw, t_grid_min)
    dy = np.abs(dy_raw)
    d2y = np.abs(d2y_raw)

    dy_norm = dy / max(float(np.max(dy)), 1e-12)
    d2y_norm = d2y / max(float(np.max(d2y)), 1e-12)
    w_dyn = 1.0 + float(alpha_vel) * dy_norm + float(alpha_acc) * d2y_norm

    w_clipped = np.clip(w_rarity * w_dyn, 1.0, float(max_contrast))
    return w_clipped / float(np.sum(w_clipped))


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

    compiled_targets: List[Tuple[str, SafeFormula, float, np.ndarray, float, np.ndarray]] = []
    for tgt in spec.objective.targets:
        f_obs = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        y_ref = ref_curves[tgt.name]["smoothed"]
        scale = max(float(np.max(np.abs(y_ref))), 1.0)
        t_weights = compute_temporal_importance_weights(t_grid_min, y_ref)
        compiled_targets.append((tgt.name, f_obs, tgt.weight, y_ref, scale, t_weights))

    t_knots = _place_adaptive_knots(t_grid_min, compiled_targets, int(n_knots))
    dt_knots = np.maximum(np.diff(t_knots), 1e-3)[:, None]
    mean_dt = float(np.mean(dt_knots))
    rib_floor = float(spec.objective.min_free_ribosomes)

    def objective_fn(u_flat: np.ndarray) -> float:
        u_grid = _knots_to_grid(u_flat, t_knots, t_grid_min, n_act)
        try:
            ode_res = sim.simulate_ode(t_grid_min, u_profile=u_grid)
        except RuntimeError:
            return 1e6

        traj = ode_res.species[0]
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

        loss_track = 0.0
        for _, f_obs, weight, y_ref, scale, t_weights in compiled_targets:
            obs_val = np.asarray(f_obs.evaluate(env), dtype=np.float64)
            if obs_val.ndim == 0:
                obs_val = np.full_like(t_grid_min, float(obs_val))
            norm_err = (obs_val - y_ref) / scale
            loss_track += weight * float(np.sum(t_weights * (norm_err ** 2)))

        loss_safe = 0.0
        for sp_name, ceil_val in spec.objective.safety_ceilings.items():
            vals = traj[:, sp_idx[sp_name]]
            excess = np.maximum(0.0, (vals - ceil_val) / ceil_val)
            loss_safe += 12.0 * float(np.mean(excess ** 2))

        rib_deficit = np.maximum(0.0, (rib_floor - phi_tl) / max(rib_floor, 0.1))
        loss_rib = 10.0 * float(np.mean(rib_deficit ** 2))

        u_knots = u_flat.reshape((n_knots, n_act))
        loss_effort = 0.03 * float(np.mean(u_knots ** 2))
        du_dt = np.diff(u_knots, axis=0) / (dt_knots / max(mean_dt, 1e-3))
        loss_smooth = 0.06 * float(np.mean(du_dt ** 2))

        return loss_track + loss_safe + loss_rib + loss_effort + loss_smooth

    u_init = np.full(n_knots * n_act, 0.35, dtype=np.float64)
    bounds = [(0.0, 1.0)] * (n_knots * n_act)

    opt_res = minimize(
        objective_fn,
        u_init,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 160, "ftol": 1e-6, "eps": 1e-4},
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
    oracle_ode: SimulationTrajectorySet,
    oracle_rssa: SimulationTrajectorySet,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    corridor_center: str = "oracle_ode",
) -> Dict[str, Any]:
    """
    Measures the intrinsic plant noise floor sigma_plant(t | u*) from Oracle-RSSA
    and builds time-varying breathing corridors delta_i(t) scaled to the local
    signal envelope so low-baseline intervals remain tight around pulses.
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

    env_ode: Dict[str, Any] = dict(spec.parameters)
    for name, idx in sp_idx.items():
        env_ode[name] = oracle_ode.species[0, :, idx]
    env_ode["t"] = oracle_ode.t_grid_min
    env_ode["phi_tx"] = oracle_ode.phi_tx[0]
    env_ode["phi_tl"] = oracle_ode.phi_tl[0]
    env_ode["mu"] = oracle_ode.mu_per_h[0]

    branch_a_corridors: Dict[str, Any] = {}
    branch_b_corridors: Dict[str, Any] = {}
    noise_floor_summary: Dict[str, Any] = {}

    for tgt in spec.objective.targets:
        f_obs = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        obs_vals = np.asarray(f_obs.evaluate(env), dtype=np.float64)
        if obs_vals.ndim == 0:
            obs_vals = np.full((n_cells, n_grid), float(obs_vals))

        ode_vals = np.asarray(f_obs.evaluate(env_ode), dtype=np.float64)
        if ode_vals.ndim == 0:
            ode_vals = np.full(n_grid, float(ode_vals))

        y_ref = ref_curves[tgt.name]["smoothed"]
        oracle_mean = np.mean(obs_vals, axis=0)
        sigma_plant = np.std(obs_vals, axis=0)

        if corridor_center == "oracle_ode":
            center = ode_vals
        elif corridor_center == "oracle_rssa":
            center = oracle_mean
        else:
            center = y_ref

        ref_scale = max(float(np.max(np.abs(center))), 1.0)
        local_env = np.maximum(np.abs(center), 0.12 * ref_scale)
        t_weights = compute_temporal_importance_weights(oracle_rssa.t_grid_min, center)

        # Branch A: resource-economical corridor (local-envelope scaled)
        delta_a = np.maximum(0.025 * ref_scale, 2.2 * sigma_plant + 0.08 * local_env)

        # Branch B: strict variance-suppression corridor (hugs local noise floor)
        delta_b = np.maximum(0.015 * ref_scale, 1.15 * sigma_plant + 0.025 * local_env)

        noise_floor_summary[tgt.name] = {
            "ref_scale": ref_scale,
            "corridor_center_mode": corridor_center,
            "mean_sigma_plant": float(np.mean(sigma_plant)),
            "max_sigma_plant": float(np.max(sigma_plant)),
            "mean_relative_cv": float(np.mean(sigma_plant / np.maximum(np.abs(oracle_mean), 0.1 * ref_scale))),
            "oracle_ode_traj": ode_vals.tolist(),
            "oracle_rssa_mean_traj": oracle_mean.tolist(),
            "sigma_plant_traj": sigma_plant.tolist(),
        }

        branch_a_corridors[tgt.name] = {
            "weight": tgt.weight,
            "ref_scale": ref_scale,
            "ref_traj": y_ref.tolist(),
            "center_traj": center.tolist(),
            "delta_traj": delta_a.tolist(),
            "lower_traj": (center - delta_a).tolist(),
            "upper_traj": (center + delta_a).tolist(),
            "time_weights": t_weights.tolist(),
        }

        branch_b_corridors[tgt.name] = {
            "weight": tgt.weight,
            "ref_scale": ref_scale,
            "ref_traj": y_ref.tolist(),
            "center_traj": center.tolist(),
            "delta_traj": delta_b.tolist(),
            "lower_traj": (center - delta_b).tolist(),
            "upper_traj": (center + delta_b).tolist(),
            "time_weights": t_weights.tolist(),
        }

    return {
        "system_name": spec.name,
        "corridor_center_mode": corridor_center,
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
                "w_swing": 0.7,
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
                "w_swing": 0.7,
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

    oracle_res = solve_weighted_oracle(
        spec=spec,
        sim=sim,
        t_grid_min=t_grid_min,
        ref_curves=ref_curves,
        n_knots=int(args.n_knots),
    )
    u_star_grid = oracle_res["u_star_grid"]

    oracle_rssa_sim = sim.simulate_rssa_ensemble(
        t_grid_min=t_grid_min,
        n_cells=int(args.n_cells),
        seed=int(args.seed),
        param_uncertainty=0.0,
        u_profile=u_star_grid,
    )

    oracle_ode_metrics = evaluate_ensemble_metrics(spec, oracle_res["oracle_ode_sim"], ref_curves)
    oracle_rssa_metrics = evaluate_ensemble_metrics(spec, oracle_rssa_sim, ref_curves)

    corridors_payload = calibrate_corridors_from_oracle_rssa(
        spec,
        oracle_res["oracle_ode_sim"],
        oracle_rssa_sim,
        ref_curves,
        corridor_center=args.corridor_center,
    )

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

    print(f"=== TRISMEGISTUS Stage 2 Oracle & Noise Floor: {spec.name} ===")
    print(f"Oracle Optimization : loss = {oracle_res['final_loss']:.4f} (iters = {oracle_res['nit']})")
    print(f"Target Feasibility  : {'PASS (Biophysically Reachable)' if feasible else 'WARNING (Tight Constraints)'}")
    print(f"Corridor Center     : {args.corridor_center}")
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
        ref_arr = np.asarray(corridors_payload["branches"]["branch_a_low_burden"]["targets"][tgt_name]["ref_traj"])
        ode_arr = np.asarray(nf["oracle_ode_traj"])
        ref_span = float(np.max(ref_arr) - np.min(ref_arr))
        ode_span = float(np.max(ode_arr) - np.min(ode_arr))
        if ref_span > 1e-6 and ode_span < 0.25 * ref_span and args.corridor_center != "reference":
            print(
                f"    [WARNING] Oracle dynamic range ({ode_span:.1f}) is <25% of user reference ({ref_span:.1f}); "
                "check safety_ceilings or min_free_ribosomes."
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
