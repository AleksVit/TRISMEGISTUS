#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 1: VALIDATE_AND_OPENLOOP

1. Parses and validates the declarative YAML system specification.
2. Checks Lin's structural graph controllability from actuators to targets.
3. Evaluates and inertia-smoothes all target reference trajectories (formulas & CSV tables).
4. Runs deterministic ODE and stochastic RSSA Open-Loop baselines (without controller)
   to measure natural host burden, safety violations, and variable scaling ranges.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure repository root is on sys.path when executed by Nextflow inside work/
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.sim_kernels import (
    PlantSimulator,
    build_reference_trajectories,
    evaluate_ensemble_metrics,
)
from lib.spec import SpecValidationError, load_and_validate_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate ProblemSpec YAML and compute Open-Loop baseline."
    )
    parser.add_argument("--config", required=True, help="Path to system YAML config.")
    parser.add_argument(
        "--parts",
        default=None,
        help="Optional parts library JSON to resolve controller part_id.",
    )  # <--- ДОБАВЛЕНО
    parser.add_argument("--n-cells", type=int, default=64, help="Number of RSSA cells for Open-Loop.")
    parser.add_argument("--grid-points", type=int, default=144, help="Number of evaluation time grid points.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for RSSA ensemble.")
    parser.add_argument("--out-spec", default="validated_spec.json", help="Output validated spec JSON.")
    parser.add_argument("--out-baseline", default="openloop_baseline.json", help="Output baseline JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        spec = load_and_validate_spec(args.config, base_parts_lib=args.parts)  
    except SpecValidationError as exc:
        print(f"[SPEC VALIDATION ERROR] {exc}", file=sys.stderr)
        return 1

    t_grid_min = np.linspace(0.0, spec.objective.t_horizon_min, int(args.grid_points))
    ref_curves = build_reference_trajectories(spec, t_grid_min)

    sim = PlantSimulator(spec)
    ode_traj = sim.simulate_ode(t_grid_min)
    rssa_traj = sim.simulate_rssa_ensemble(
        t_grid_min=t_grid_min,
        n_cells=int(args.n_cells),
        seed=int(args.seed),
        param_uncertainty=0.0,
    )

    ode_metrics = evaluate_ensemble_metrics(spec, ode_traj, ref_curves)
    rssa_metrics = evaluate_ensemble_metrics(spec, rssa_traj, ref_curves)

    # Save validated spec
    spec.to_json(args.out_spec)

    # Save open-loop baseline package
    baseline_payload = {
        "system_name": spec.name,
        "t_grid_min": t_grid_min.tolist(),
        "references": {
            name: {
                "ideal": curves["ideal"].tolist(),
                "smoothed": curves["smoothed"].tolist(),
            }
            for name, curves in ref_curves.items()
        },
        "openloop_ode": ode_metrics,
        "openloop_rssa": rssa_metrics,
    }
    Path(args.out_baseline).write_text(json.dumps(baseline_payload, indent=2), encoding="utf-8")

    # Human-readable diagnostic summary
    print(f"=== TRISMEGISTUS Stage 1 Audit: {spec.name} ===")
    print(f"Lin Controllability : PASS (actuators -> {spec.audit_report['actuated_species']})")
    print(f"Time Horizon        : {spec.objective.t_horizon_min:.1f} min ({len(t_grid_min)} grid points)")
    print(f"Open-Loop Ensemble  : {args.n_cells} RSSA cells + 1 ODE nominal trajectory\n")

    print("--- Target Tracking (Open-Loop RSSA Mean Rel. Error) ---")
    for tgt_name, m in rssa_metrics["targets"].items():
        print(f"  * {tgt_name:24s}: rel_err = {m['mean_rel_error']:.3f} (tau_eff = {m['eff_tau_min']:.1f} min)")

    print("\n--- Safety Ceilings & Host Burden (Open-Loop RSSA) ---")
    for sp_name, c in rssa_metrics["safety_ceilings"].items():
        status = "VIOLATED" if c["time_fraction_violated"] > 0.0 else "OK"
        print(
            f"  * {sp_name:24s}: 95th_peak = {c['peak_95th']:.1f} / ceiling = {c['ceiling']:.1f} "
            f"[{status}, {100.0 * c['time_fraction_violated']:.1f}% of time]"
        )

    rib = rssa_metrics["ribosome_pool"]
    rib_status = "COLLAPSED" if rib["time_fraction_violated"] > 0.05 else "OK"
    print(
        f"  * {'Free Ribosomes (Phi_TL)':24s}: 5th_pct = {rib['min_phi_tl_5th']:.3f} / "
        f"floor = {rib['min_free_ribosomes_floor']:.3f} "
        f"[{rib_status}, {100.0 * rib['time_fraction_violated']:.1f}% of time]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
