#!/usr/bin/env python3
"""
TRISMEGISTUS — Standalone Fast BOM Re-Quantizer (Stage 5 utility).

Re-maps synthesized/denoised circuits (Stage 3 supergraph_candidates.json,
Stage 4 denoised_candidates.json, or Stage 5 pareto_front_circuits.json) onto
an updated/custom parts library, different cognate pairing mode, or new
pin/exclude constraints — without re-running optimization or denoising.

Set --n-final-cells 0 for instant BOM-only re-mapping (<1 s), or >0 to run
full extrinsic stochastic tRSSA re-auditing and 4D Pareto re-ranking.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.closed_loop import ClosedLoopSimulator, normalize_circuit_dict
from lib.metrics import compute_complexity, compute_quantile_bands, score_circuit_ensemble
from lib.parts_lib import PartMatcher, load_parts_library
from lib.sim_kernels import PlantSimulator, build_reference_trajectories
from lib.spec import ProblemSpec
from lib.supergraph import DEFAULT_ACTIVATE_GAIN, DEFAULT_SRNA_DEG_RATE

_AUDIT_SPEC = importlib.util.spec_from_file_location("pareto_audit", REPO_ROOT / "bin" / "pareto_audit.py")
assert _AUDIT_SPEC is not None and _AUDIT_SPEC.loader is not None
_AUDIT_MOD = importlib.util.module_from_spec(_AUDIT_SPEC)
sys.modules["pareto_audit"] = _AUDIT_MOD
_AUDIT_SPEC.loader.exec_module(_AUDIT_MOD)

extract_final_metrics = _AUDIT_MOD.extract_final_metrics
compute_pareto_front = _AUDIT_MOD.compute_pareto_front
_compute_ctrl_quantile_bands = _AUDIT_MOD._compute_ctrl_quantile_bands
load_candidates = _AUDIT_MOD.load_candidates
load_oracle_context = _AUDIT_MOD.load_oracle_context
render_markdown_report = _AUDIT_MOD.render_markdown_report


def _load_any_entries(
    input_paths: List[str],
    spec: ProblemSpec,
    parts_lib: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Supports Stage 3/4 ('candidates') and Stage 5 ('all_audited_constructs'/'pareto_front')."""
    stage34_paths: List[str] = []
    stage5_payloads: List[Dict[str, Any]] = []
    for p_str in input_paths:
        payload = json.loads(Path(p_str).read_text(encoding="utf-8"))
        if payload.get("candidates"):
            stage34_paths.append(p_str)
        elif payload.get("all_audited_constructs") or payload.get("pareto_front"):
            stage5_payloads.append(payload)

    entries: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "activate_gain": None,
        "srna_deg_rate": None,
        "use_oracle_target": None,
        "t_grid_min": None,
        "denoising_active": False,
    }
    if stage34_paths:
        s34_entries, s34_meta = load_candidates(None, stage34_paths, spec, parts_lib)
        entries.extend(s34_entries)
        meta.update(s34_meta)

    for payload in stage5_payloads:
        cfg = payload.get("audit_settings") or {}
        for key in ("activate_gain", "srna_deg_rate"):
            if meta[key] is None and cfg.get(key) is not None:
                meta[key] = float(cfg[key])
        if meta["use_oracle_target"] is None and cfg.get("use_oracle_target") is not None:
            meta["use_oracle_target"] = bool(cfg["use_oracle_target"])
        if meta["t_grid_min"] is None and payload.get("t_grid_min"):
            meta["t_grid_min"] = payload["t_grid_min"]
        if cfg.get("denoising_active"):
            meta["denoising_active"] = True

        records = payload.get("all_audited_constructs") or payload.get("pareto_front") or []
        for rec in records:
            nom_raw = rec.get("theta_nom") or rec.get("continuous_circuit") or rec.get("quantized_circuit")
            den_raw = rec.get("theta_denoised") or rec.get("continuous_circuit") or nom_raw
            if den_raw is None:
                continue
            theta_nom = normalize_circuit_dict(nom_raw) if nom_raw is not None else None
            theta_den = normalize_circuit_dict(den_raw)
            accepted = bool(rec.get("denoising_accepted", False))
            sel_raw = rec.get("continuous_circuit")
            if sel_raw is not None:
                selected = normalize_circuit_dict(sel_raw)
            elif not accepted and theta_nom is not None:
                selected = theta_nom
            else:
                selected = theta_den
            entries.append({
                "source_stage": str(rec.get("source_stage", "stage5_pareto")),
                "portfolio": str(rec.get("portfolio") or rec.get("source_branch") or "supergraph"),
                "topology_hash": str(rec.get("topology_hash", "")),
                "pre_quant_loss": float(rec.get("pre_quant_loss", 0.0)),
                "theta_nom": theta_nom,
                "theta_denoised": theta_den,
                "theta_selected": selected,
                "denoising_accepted": accepted,
                "denoising_deltas": rec.get("denoising_deltas"),
                "intrinsic_audit_pre": rec.get("intrinsic_audit_pre"),
                "intrinsic_audit_post": rec.get("intrinsic_audit_post"),
            })

    return entries, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-quantize TRISMEGISTUS circuits onto new/custom DNA parts."
    )
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--oracle", default=None, help="Optional path to oracle_profile.json.")
    parser.add_argument("--corridors", default=None, help="Optional path to calibrated_corridors.json.")
    parser.add_argument("--parts", required=True, help="Path to base igem_parts_library.json.")
    parser.add_argument("--extra-parts", nargs="*", default=[], help="Optional custom parts overlay files.")
    parser.add_argument("--input", nargs="+", required=True, help="Stage 3/4/5 candidate or Pareto JSON file(s).")
    parser.add_argument("--pairing-mode", choices=["strict", "prefer", "free", "off"], default=None)
    parser.add_argument("--pin", action="append", default=[], metavar="TARGET=PART_ID")
    parser.add_argument("--exclude", action="append", default=[], metavar="PART_ID")
    parser.add_argument("--n-final-cells", type=int, default=48, help="Set 0 for instant BOM-only remapping.")
    parser.add_argument("--plant-uncertainty", type=float, default=0.20)
    parser.add_argument("--ctrl-uncertainty", type=float, default=None)
    parser.add_argument("--activate-gain", type=float, default=None)
    parser.add_argument("--srna-deg-rate", type=float, default=None)
    parser.add_argument("--use-oracle-target", dest="use_oracle_target", action="store_true", default=None)
    parser.add_argument("--no-use-oracle-target", dest="use_oracle_target", action="store_false")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", default="requantized_pareto.json")
    parser.add_argument("--out-report", default="requantized_report.md")
    return parser.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None
    corridors_payload = json.loads(Path(args.corridors).read_text(encoding="utf-8")) if args.corridors else None

    extra_paths = list(dict.fromkeys(
        str(p)
        for p in list(getattr(spec.interface.library, "extra_parts_lib", None) or []) + list(args.extra_parts or [])
        if p
    ))
    parts_lib = load_parts_library(args.parts, extra_paths=extra_paths)

    raw_entries, meta = _load_any_entries(list(args.input), spec, parts_lib)
    if not raw_entries:
        print("[ERROR] No circuit records found in --input files.", file=sys.stderr)
        return 1

    pin_parts = dict(getattr(spec.interface.library, "pin_parts", None) or {})
    for item in args.pin:
        if "=" not in item:
            raise ValueError(f"Invalid --pin format '{item}'; expected TARGET=PART_ID.")
        k, v = item.split("=", 1)
        pin_parts[k.strip()] = v.strip()

    exclude_parts = list(getattr(spec.interface.library, "exclude_parts", None) or []) + list(args.exclude or [])
    pairing_req = args.pairing_mode or str(getattr(spec.interface.library, "pairing_mode", None) or "prefer")

    matcher = PartMatcher(
        parts_lib,
        pairing_mode=pairing_req,
        pin_parts=pin_parts,
        exclude_parts=exclude_parts,
    )

    act_gain = float(
        args.activate_gain if args.activate_gain is not None
        else (meta["activate_gain"] if meta["activate_gain"] is not None else DEFAULT_ACTIVATE_GAIN)
    )
    srna_deg = float(
        args.srna_deg_rate if args.srna_deg_rate is not None
        else (meta["srna_deg_rate"] if meta["srna_deg_rate"] is not None else DEFAULT_SRNA_DEG_RATE)
    )
    use_oracle_target = bool(
        args.use_oracle_target if args.use_oracle_target is not None
        else (meta["use_oracle_target"] or False)
    )
    spec_ctrl_unc = getattr(spec.interface.library, "ctrl_param_uncertainty", None)
    ctrl_unc = float(
        args.ctrl_uncertainty if args.ctrl_uncertainty is not None
        else (spec_ctrl_unc if spec_ctrl_unc is not None else 0.0)
    )
    plant_unc = float(args.plant_uncertainty)

    if meta["t_grid_min"] is not None:
        t_grid_min = np.asarray(meta["t_grid_min"], dtype=np.float64)
    elif corridors_payload and corridors_payload.get("t_grid_min"):
        t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
    elif oracle_payload and oracle_payload.get("t_grid_min"):
        t_grid_min = np.asarray(oracle_payload["t_grid_min"], dtype=np.float64)
    else:
        t_grid_min = np.linspace(0.0, float(spec.objective.t_horizon_min), 144)

    unique_constructs: Dict[str, Dict[str, Any]] = {}
    n_bounds = spec.interface.library.hill_n_bounds
    for entry in raw_entries:
        q_circ_dict, bom, sig = matcher.quantize_circuit_dict(entry["theta_selected"], n_bounds)
        q_circ_norm = normalize_circuit_dict(q_circ_dict)
        if sig not in unique_constructs or entry["pre_quant_loss"] < unique_constructs[sig]["pre_quant_loss"]:
            unique_constructs[sig] = {**entry, "quantized_circuit": q_circ_norm, "bom": bom}

    run_sim = int(args.n_final_cells) > 0
    if run_sim:
        ref_curves = build_reference_trajectories(spec, t_grid_min)
        oracle_targets, oracle_stds, oracle_failure_baseline = load_oracle_context(
            oracle_payload, spec, t_grid_min, use_oracle_target=use_oracle_target
        )
        plant_sim = PlantSimulator(spec)
        cl_sim = ClosedLoopSimulator(spec, plant_sim, activate_gain=act_gain, srna_deg_rate=srna_deg)

    audited_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(unique_constructs.values()):
        q_circ = item["quantized_circuit"]
        n_srna = sum(1 for n in q_circ["nodes"] if n["family"] == "srna")
        n_prot = sum(1 for n in q_circ["nodes"] if n["family"] == "protein")

        if run_sim:
            audit_seed = int(args.seed) + idx * 97
            sim_res = cl_sim.simulate_trssa_ensemble(
                q_circ, t_grid_min, n_cells=int(args.n_final_cells),
                seed=audit_seed, plant_uncertainty=plant_unc,
                ctrl_uncertainty=ctrl_unc, use_crn=True,
            )
            plant_sp = sim_res.species[:, :, : plant_sim.n_species]
            scored = score_circuit_ensemble(
                spec=spec, t_grid_min=t_grid_min,
                species=plant_sp,
                phi_tx=sim_res.phi_tx, phi_tl=sim_res.phi_tl, mu_per_h=sim_res.mu_per_h,
                ref_curves=ref_curves, oracle_targets=oracle_targets, oracle_stds=oracle_stds,
                oracle_failure_baseline=oracle_failure_baseline, circuit_dict=q_circ,
            )
            q_bands = compute_quantile_bands(
                spec, t_grid_min, plant_sp,
                sim_res.phi_tx, sim_res.phi_tl, sim_res.mu_per_h,
            )
            final_metrics = extract_final_metrics(scored)
            ext_block = {
                **scored,
                "quantile_bands": q_bands,
                "ctrl_quantile_bands": _compute_ctrl_quantile_bands(
                    q_circ, getattr(sim_res, "ctrl_species", None)
                ),
                "bound_violations": int(sim_res.metadata.get("bound_violations", 0)),
                "audit_params": {
                    "n_cells": int(args.n_final_cells),
                    "seed": int(audit_seed),
                    "plant_uncertainty": plant_unc,
                    "ctrl_uncertainty": ctrl_unc,
                    "use_crn": True,
                },
            }
        else:
            comp = compute_complexity(q_circ)
            drift = float(item["bom"]["mean_quantization_drift"])
            final_metrics = {
                "tracking_mse_norm": drift,
                "tracking_rel_err": drift,
                "excess_noise_vs_oracle": None,
                "total_noise_norm": 0.0,
                "noise_axis": 0.0,
                "burden_mean": 0.0,
                "mean_phi_tl": 1.0,
                "min_phi_tl_5th": 1.0,
                "safety_loss": 0.0,
                "safety_viol_fraction": 0.0,
                "ribosome_viol_fraction": 0.0,
                "cvar_cell_integral_err": 0.0,
                "complexity": float(comp["total"]),
                "complexity_breakdown": comp,
                "cell_failure_mode": str(spec.objective.cell_failure_mode),
                "cell_failure_accepted": True,
                "cell_failure_penalty": 0.0,
                "cell_failure_tags": ["bom_only_no_sim"],
                "rank_score": drift,
                "pareto_vector": {
                    "tracking_mse_norm": drift,
                    "noise": 0.0,
                    "burden_mean": 0.0,
                    "complexity": float(comp["total"]),
                },
            }
            ext_block = {}

        audited_records.append({
            "source_stage": item["source_stage"],
            "portfolio": item["portfolio"],
            "topology_hash": item["topology_hash"],
            "pre_quant_loss": item["pre_quant_loss"],
            "node_composition": {"srna": n_srna, "protein": n_prot},
            "n_edges": len(q_circ["edges"]),
            "n_seq": len(q_circ.get("sequestration", [])),
            "bill_of_materials": item["bom"],
            "quantized_circuit": q_circ,
            "continuous_circuit": item["theta_selected"],
            "theta_nom": item["theta_nom"],
            "theta_denoised": item["theta_denoised"],
            "denoising_accepted": item["denoising_accepted"],
            "denoising_deltas": item["denoising_deltas"],
            "intrinsic_audit_pre": item["intrinsic_audit_pre"],
            "intrinsic_audit_post": item["intrinsic_audit_post"],
            "extrinsic_audit_quantized": ext_block,
            "final_metrics": final_metrics,
        })

    pareto_front = compute_pareto_front(audited_records)
    total_fallbacks = sum(int(r["bill_of_materials"].get("fallback_count", 0)) for r in pareto_front)

    audit_settings = {
        "design_mode": f"requantize({spec.interface.design_mode})",
        "pairing_mode": str(getattr(matcher, "pairing_mode", pairing_req)),
        "cell_failure_mode": str(spec.objective.cell_failure_mode),
        "extra_parts": extra_paths,
        "pin_parts": pin_parts,
        "exclude_parts": exclude_parts,
        "n_final_cells": int(args.n_final_cells),
        "plant_uncertainty": plant_unc,
        "ctrl_uncertainty": ctrl_unc,
        "activate_gain": act_gain,
        "srna_deg_rate": srna_deg,
        "use_oracle_target": use_oracle_target,
        "denoising_active": bool(meta["denoising_active"]),
        "total_raw_candidates": len(raw_entries),
        "unique_part_matched_constructs": len(audited_records),
        "pareto_front_size": len(pareto_front),
        "pareto_fallback_edges": total_fallbacks,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_payload = {
        "stage": "stage5_requantize_bom",
        "system_name": spec.name,
        "t_grid_min": t_grid_min.tolist(),
        "audit_settings": audit_settings,
        "pareto_front": pareto_front,
        "all_audited_constructs": audited_records,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    report_md = render_markdown_report(
        spec=spec, audit_settings=audit_settings, pareto_front=pareto_front, parts_lib=parts_lib
    )
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(report_md, encoding="utf-8")

    mode_lbl = f"tRSSA n={args.n_final_cells}" if run_sim else "BOM-only"
    print(
        f"=== TRISMEGISTUS Re-Quantize Done [{mode_lbl} | pairing={audit_settings['pairing_mode']}] | "
        f"{len(audited_records)} unique -> {len(pareto_front)} Pareto "
        f"(fallbacks={total_fallbacks}, {audit_settings['elapsed_sec']}s) ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
