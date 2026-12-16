#!/usr/bin/env python3
"""
TRISMEGISTUS — Standalone Fast BOM Re-Quantizer

Re-maps previously evolved circuits (pareto_front_circuits.json or island
candidates_*.json) onto an updated/custom parts library, different cognate
pairing mode ('strict'/'prefer'/'free'), or new pin/exclude constraints —
without re-running evolutionary search.

Set --n-final-cells 0 for instant BOM-only re-mapping (<1 s), or >0 to run
full stochastic RSSA re-auditing and Pareto re-ranking.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.parts_lib import PartMatcher, load_parts_library
from lib.sim_kernels import PlantSimulator
from lib.spec import ProblemSpec

# Reuse Pareto & circuit helpers directly from bin/pareto_audit.py
_AUDIT_SPEC = importlib.util.spec_from_file_location(
    "pareto_audit", REPO_ROOT / "bin" / "pareto_audit.py"
)
assert _AUDIT_SPEC is not None and _AUDIT_SPEC.loader is not None
_AUDIT_MOD = importlib.util.module_from_spec(_AUDIT_SPEC)
sys.modules["pareto_audit"] = _AUDIT_MOD
_AUDIT_SPEC.loader.exec_module(_AUDIT_MOD)

BranchLossEvaluator = _AUDIT_MOD.BranchLossEvaluator
ClosedLoopSimulator = _AUDIT_MOD.ClosedLoopSimulator
circuit_from_dict = _AUDIT_MOD.circuit_from_dict
compute_pareto_front = _AUDIT_MOD.compute_pareto_front
render_markdown_report = _AUDIT_MOD.render_markdown_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-quantize evolved TRISMEGISTUS circuits onto new/custom DNA parts."
    )
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--oracle", required=True, help="Path to oracle_profile.json.")
    parser.add_argument("--corridors", required=True, help="Path to calibrated_corridors.json.")
    parser.add_argument("--parts", required=True, help="Path to base igem_parts_library.json.")
    parser.add_argument(
        "--extra-parts",
        nargs="*",
        default=[],
        help="Optional custom parts library overlay files (JSON/YAML).",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more pareto_front_circuits.json or candidates_*.json files.",
    )
    parser.add_argument(
        "--pairing-mode",
        choices=["strict", "prefer", "free"],
        default=None,
        help="Override cognate TF-promoter pairing mode.",
    )
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="TARGET=PART_ID",
        help="Pin a node or edge to a specific part_id (repeatable, e.g. --pin C0=Cello_PhlF_B0032_LVA).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PART_ID",
        help="Exclude a part_id from matching (repeatable).",
    )
    parser.add_argument(
        "--n-final-cells",
        type=int,
        default=64,
        help="RSSA audit cell count (set 0 for instant BOM-only re-quantization).",
    )
    parser.add_argument("--plant-uncertainty", type=float, default=0.20)
    parser.add_argument("--ctrl-uncertainty", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", default="requantized_pareto.json")
    parser.add_argument("--out-report", default="requantized_report.md")
    return parser.parse_args()


def _extract_raw_entries(input_paths: List[str]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for path_str in input_paths:
        payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
        if "candidates" in payload:
            for c in payload["candidates"]:
                entries.append({
                    "source_branch": c.get("branch", "unknown"),
                    "source_island": c.get("island_id", 0),
                    "pre_quant_loss": float(c.get("robust_metrics", {}).get("total_loss", 0.0)),
                    "circuit": c["circuit"],
                })
        elif "all_audited_constructs" in payload or "pareto_front" in payload:
            records = payload.get("all_audited_constructs") or payload.get("pareto_front") or []
            for r in records:
                circ = r.get("continuous_circuit") or r.get("quantized_circuit")
                if circ is not None:
                    entries.append({
                        "source_branch": r.get("source_branch", "unknown"),
                        "source_island": r.get("source_island", 0),
                        "pre_quant_loss": float(r.get("pre_quant_loss", 0.0)),
                        "circuit": circ,
                    })
    return entries


def main() -> int:
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    corridors_payload = json.loads(Path(args.corridors).read_text(encoding="utf-8"))

    extra_paths: List[str] = []
    for p in list(getattr(spec.interface.library, "extra_parts_lib", [])) + list(args.extra_parts):
        if p and str(p) not in extra_paths:
            extra_paths.append(str(p))

    parts_lib = load_parts_library(args.parts, extra_paths=extra_paths)

    pin_parts = dict(getattr(spec.interface.library, "pin_parts", {}))
    for item in args.pin:
        if "=" not in item:
            raise ValueError(f"Invalid --pin format '{item}'; expected TARGET=PART_ID.")
        k, v = item.split("=", 1)
        pin_parts[k.strip()] = v.strip()

    exclude_parts = list(getattr(spec.interface.library, "exclude_parts", [])) + list(args.exclude)
    pairing_mode = args.pairing_mode or str(getattr(spec.interface.library, "pairing_mode", "prefer"))

    matcher = PartMatcher(
        parts_lib,
        pairing_mode=pairing_mode,
        pin_parts=pin_parts,
        exclude_parts=exclude_parts,
    )

    raw_entries = _extract_raw_entries(args.input)
    if not raw_entries:
        print("[ERROR] No circuit records found in --input files.", file=sys.stderr)
        return 1

    unique_constructs: Dict[str, Dict[str, Any]] = {}
    n_bounds = spec.interface.library.hill_n_bounds

    for entry in raw_entries:
        q_circ_dict, bom, sig = matcher.quantize_circuit_dict(entry["circuit"], n_bounds)
        if sig not in unique_constructs:
            unique_constructs[sig] = {
                "source_branch": entry["source_branch"],
                "source_island": entry["source_island"],
                "pre_quant_loss": entry["pre_quant_loss"],
                "raw_circuit": entry["circuit"],
                "circuit": circuit_from_dict(q_circ_dict, bom.get("nodes")),
                "bom": bom,
            }

    audited_records: List[Dict[str, Any]] = []
    run_sim = int(args.n_final_cells) > 0

    if run_sim:
        t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
        plant_sim = PlantSimulator(spec)
        cl_sim = ClosedLoopSimulator(spec, plant_sim)
        unified_eval = BranchLossEvaluator(spec, corridors_payload, "branch_a_low_burden")

    for idx, (_, item) in enumerate(unique_constructs.items()):
        circ = item["circuit"]
        n_srna = sum(1 for n in circ.nodes if n.family == "srna")
        n_prot = sum(1 for n in circ.nodes if n.family == "protein")

        if run_sim:
            sim_res = cl_sim.simulate_rssa_ensemble(
                circ,
                t_grid_min,
                n_cells=int(args.n_final_cells),
                seed=int(args.seed) + idx * 97,
                plant_uncertainty=float(args.plant_uncertainty),
                ctrl_uncertainty=float(args.ctrl_uncertainty),
            )
            metrics = unified_eval.score_ensemble(circ, sim_res)
            metrics["unified_risk_score"] = (
                metrics["corridor_loss"]
                + 12.0 * metrics["safety_loss"]
                + 10.0 * metrics["ribosome_loss"]
                + 0.8 * metrics["tail_excess"]
            )
        else:
            metrics = {
                "unified_risk_score": float(item["bom"]["mean_quantization_drift"]),
                "cvar_25": 0.0,
                "mean_phi_tl": 0.0,
                "safety_viol_fraction": 0.0,
                "resource_burden": 0.0,
                "complexity": float(len(circ.nodes) + 0.5 * len(circ.edges)),
            }

        audited_records.append({
            "source_branch": item["source_branch"],
            "source_island": item["source_island"],
            "pre_quant_loss": item["pre_quant_loss"],
            "node_composition": {"srna": n_srna, "protein": n_prot},
            "n_edges": len(circ.edges),
            "bill_of_materials": item["bom"],
            "quantized_circuit": circ.to_dict(),
            "continuous_circuit": item["raw_circuit"],
            "final_metrics": metrics,
        })

    if run_sim:
        pareto_front = compute_pareto_front(audited_records)
    else:
        pareto_front = sorted(
            audited_records, key=lambda r: r["bill_of_materials"]["mean_quantization_drift"]
        )
        for rank, r in enumerate(pareto_front, start=1):
            r["pareto_rank"] = rank

    out_payload = {
        "system_name": spec.name,
        "requantize_settings": {
            "pairing_mode": pairing_mode,
            "extra_parts": extra_paths,
            "pin_parts": pin_parts,
            "exclude_parts": exclude_parts,
            "n_final_cells": int(args.n_final_cells),
            "input_records": len(raw_entries),
            "unique_constructs": len(audited_records),
        },
        "pareto_front": pareto_front,
        "all_audited_constructs": audited_records,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    report_md = render_markdown_report(
        spec=spec,
        oracle_payload=oracle_payload,
        total_raw=len(raw_entries),
        total_unique=len(audited_records),
        pareto_front=pareto_front,
        parts_lib=parts_lib,
        pairing_mode=pairing_mode,
    )
    Path(args.out_report).write_text(report_md, encoding="utf-8")

    print(
        f"=== TRISMEGISTUS Re-Quantization Done [pairing={pairing_mode}, cells={args.n_final_cells}] | "
        f"{len(raw_entries)} input -> {len(audited_records)} unique -> {len(pareto_front)} ranked ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
