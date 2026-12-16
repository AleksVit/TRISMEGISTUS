#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 4: PARETO_PART_AUDIT

1. Aggregates candidate circuits from all evolution islands across Branch A and Branch B
   (or directly instantiates the user-supplied controller in `evaluate` mode).
2. Maps continuous evolved node/edge parameters onto nearest characterized biological
   parts via lib.parts_lib.PartMatcher (supporting cognate TF-promoter pairing modes
   'strict'/'prefer'/'free', pin_parts, exclude_parts, lock='all', and custom overlays).
3. Re-evaluates every part-matched construct on an extended stochastic RSSA ensemble
   (--n-final-cells) with simultaneous host (±20%) and part (±15%) uncertainty.
4. Extracts the non-dominated 3D Pareto Front across:
     - Objective 1: Tracking & Tail Safety Risk (Corridor + Safety + Ribosome + CVaR_25)
     - Objective 2: Host Metabolic Resource Burden (RNAP + Ribosome load)
     - Objective 3: Genetic Assembly Complexity (Nodes + Edges)
5. Generates pareto_front_circuits.json and pareto_tradeoff_report.md with full
   cognate pairing status and source/license attribution.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.parts_lib import PartMatcher, load_parts_library
from lib.sim_kernels import PlantSimulator
from lib.spec import ProblemSpec

# Dynamically load circuit classes and evaluators from bin/evolve_island.py
_EVOLVE_SPEC = importlib.util.spec_from_file_location(
    "evolve_island", REPO_ROOT / "bin" / "evolve_island.py"
)
assert _EVOLVE_SPEC is not None and _EVOLVE_SPEC.loader is not None
_EVOLVE_MOD = importlib.util.module_from_spec(_EVOLVE_SPEC)
sys.modules["evolve_island"] = _EVOLVE_MOD
_EVOLVE_SPEC.loader.exec_module(_EVOLVE_MOD)

BranchLossEvaluator = _EVOLVE_MOD.BranchLossEvaluator
CircuitMutator = _EVOLVE_MOD.CircuitMutator
ClosedLoopSimulator = _EVOLVE_MOD.ClosedLoopSimulator
ControllerCircuit = _EVOLVE_MOD.ControllerCircuit
ControllerNode = _EVOLVE_MOD.ControllerNode
RegulatoryEdge = _EVOLVE_MOD.RegulatoryEdge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match evolved circuits to characterized DNA parts and extract Pareto front."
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
        "--pairing-mode",
        choices=["strict", "prefer", "free"],
        default=None,
        help="Override cognate TF-promoter pairing mode from spec.",
    )
    parser.add_argument(
        "--candidates",
        nargs="*",
        default=[],
        help="One or more island candidate JSON files (optional in evaluate mode).",
    )
    parser.add_argument("--n-final-cells", type=int, default=200, help="Final RSSA audit cell count.")
    parser.add_argument("--plant-uncertainty", type=float, default=0.20, help="Host/plant parameter spread.")
    parser.add_argument("--ctrl-uncertainty", type=float, default=0.15, help="Controller part parameter spread.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for final audit.")
    parser.add_argument("--out-json", default="pareto_front_circuits.json", help="Output Pareto JSON.")
    parser.add_argument("--out-report", default="pareto_tradeoff_report.md", help="Output Markdown report.")
    return parser.parse_args()


def circuit_from_dict(
    circuit_dict: Dict[str, Any], bom_nodes: Optional[List[Dict[str, Any]]] = None
) -> ControllerCircuit:
    """Reconstructs a ControllerCircuit dataclass from a quantized or raw dict."""
    tf_by_id = {
        str(nb["node_id"]): nb.get("tf_family")
        for nb in (bom_nodes or [])
        if nb.get("tf_family")
    }
    nodes = [
        ControllerNode(
            id=str(nd["id"]),
            family=str(nd["family"]),
            tau_min=float(nd["tau_min"]),
            alpha_0=float(nd["alpha_0"]),
            alpha_max=float(nd["alpha_max"]),
            w_tx=float(nd["w_tx"]),
            w_tl=float(nd["w_tl"]),
            lock=str(nd.get("lock", "none")),
            part_id=nd.get("part_id"),
            tf_family=nd.get("tf_family") or tf_by_id.get(str(nd["id"])),
        )
        for nd in circuit_dict.get("nodes", [])
    ]
    edges = [
        RegulatoryEdge(
            source=str(ed["source"]),
            target=str(ed["target"]),
            mode=str(ed["mode"]),
            k_half=float(ed["k_half"]),
            hill_n=float(ed["hill_n"]),
            lock=str(ed.get("lock", "none")),
            part_id=ed.get("part_id"),
        )
        for ed in circuit_dict.get("edges", [])
    ]
    return ControllerCircuit(nodes=nodes, edges=edges)


# =============================================================================
# 1. MULTI-OBJECTIVE PARETO FRONT EXTRACTION
# =============================================================================

def compute_pareto_front(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extracts non-dominated solutions minimizing:
      f1 = unified_risk_score (tracking + safety + ribosome deficit + CVaR tail)
      f2 = resource_burden    (mean RNAP + ribosome load)
      f3 = complexity         (nodes + 0.5 * edges)
    """
    n = len(records)
    is_dominated = [False] * n
    objs = [
        (
            r["final_metrics"]["unified_risk_score"],
            r["final_metrics"]["resource_burden"],
            r["final_metrics"]["complexity"],
        )
        for r in records
    ]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            no_worse = (
                objs[j][0] <= objs[i][0]
                and objs[j][1] <= objs[i][1]
                and objs[j][2] <= objs[i][2]
            )
            strictly_better = (
                objs[j][0] < objs[i][0]
                or objs[j][1] < objs[i][1]
                or objs[j][2] < objs[i][2]
            )
            if no_worse and strictly_better:
                is_dominated[i] = True
                break

    front = [records[i] for i in range(n) if not is_dominated[i]]
    front.sort(key=lambda r: r["final_metrics"]["unified_risk_score"])
    for rank, item in enumerate(front, start=1):
        item["pareto_rank"] = rank
    return front


# =============================================================================
# 2. REPORT GENERATOR
# =============================================================================

def _format_edge_pairing_badge(status: str) -> str:
    if status == "fallback_non_cognate":
        return " **[FALLBACK: non-cognate]**"
    if status == "cognate":
        return " *(cognate)*"
    if status in ("pinned", "locked_part", "locked_custom"):
        return f" *({status})*"
    return ""


def render_markdown_report(
    spec: ProblemSpec,
    oracle_payload: Dict[str, Any],
    total_raw: int,
    total_unique: int,
    pareto_front: List[Dict[str, Any]],
    parts_lib: Optional[Dict[str, Any]] = None,
    pairing_mode: Optional[str] = None,
) -> str:
    design_mode = str(getattr(spec.interface, "design_mode", "synthesize"))
    eff_pairing = pairing_mode or str(getattr(spec.interface.library, "pairing_mode", "prefer"))
    total_fallbacks = sum(int(item["bill_of_materials"].get("fallback_count", 0)) for item in pareto_front)

    lines: List[str] = []
    lines.append(f"# TRISMEGISTUS Pareto Synthesis Report: `{spec.name}`\n")
    lines.append(
        f"- **Design Mode:** `{design_mode}` | **Pairing Mode:** `{eff_pairing}` "
        f"(non-cognate fallbacks on Pareto front: `{total_fallbacks}`)\n"
        f"- **Horizon:** {spec.objective.t_horizon_min:.0f} min | "
        f"**Allowed Sensors:** `{', '.join(spec.interface.sensors)}` | "
        f"**sRNA Enabled:** `{spec.interface.library.allow_srna}`\n"
        f"- **Oracle Feasibility:** `{'PASS' if oracle_payload['feasible_under_oracle'] else 'TIGHT CONSTRAINTS'}` "
        f"(Ideal Oracle Loss = `{oracle_payload['optimizer']['final_loss']:.4f}`)\n"
        f"- **Candidate Pool:** {total_raw} candidate(s) $\\to$ {total_unique} unique DNA-matched constructs "
        f"$\\to$ **{len(pareto_front)} Pareto-optimal designs**\n"
    )

    lines.append("## 1. Pareto-Optimal Controller Trade-Offs\n")
    lines.append(
        "| Rank | Source Branch | Architecture | Risk Score | CVaR_25 | "
        "Mean $\\Phi_{\\text{TL}}$ | Safety Viol. | Resource Burden | Quant. Drift | Pairing |\n"
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    for item in pareto_front:
        fm = item["final_metrics"]
        comp = item["node_composition"]
        fb = int(item["bill_of_materials"].get("fallback_count", 0))
        pair_cell = "OK" if fb == 0 else f"**{fb} FALLBACK**"
        arch_str = f"{comp['srna']} sRNA + {comp['protein']} protein ({item['n_edges']} edges)"
        lines.append(
            f"| **#{item['pareto_rank']}** | `{item['source_branch']}` | {arch_str} | "
            f"{fm['unified_risk_score']:.3f} | {fm['cvar_25']:.3f} | "
            f"{fm['mean_phi_tl']:.3f} | {100.0 * fm['safety_viol_fraction']:.1f}% | "
            f"{fm['resource_burden']:.3f} | {item['bill_of_materials']['mean_quantization_drift']:.3f} | "
            f"{pair_cell} |\n"
        )

    lines.append("\n## 2. Wet-Lab Bill of Materials (Characterized Bio-Parts)\n")
    for item in pareto_front:
        bom = item["bill_of_materials"]
        lines.append(f"### Design #{item['pareto_rank']} (`{item['source_branch']}`)\n")
        if bom["nodes"]:
            lines.append("**Regulator Nodes:**\n")
            for nb in bom["nodes"]:
                src_tag = f" | *Source:* {nb['source_db']}" if nb.get("source_db") else ""
                tf_tag = f", TF={nb['tf_family']}" if nb.get("tf_family") else ""
                st = nb.get("status", "matched")
                st_tag = f" *[{st}]*" if st != "matched" else ""
                lines.append(
                    f"- `{nb['node_id']}` ({nb['family']}{tf_tag}): **`{nb['part_id']}`**{st_tag} — "
                    f"{nb['part_name']} ($\\tau = {nb['matched_tau_min']}$ min, "
                    f"$\\alpha_{{\\max}} = {nb['matched_alpha_max']}$ mol/h{src_tag})\n"
                )
        else:
            lines.append("**Regulator Nodes:** Direct sensor-to-actuator wiring (0 intermediate genes)\n")

        lines.append("**Regulatory Interfaces:**\n")
        for eb in bom["edges"]:
            itype = eb.get("interface_type", "Regulatory interface")
            src_tag = f" | *Source:* {eb['source_db']}" if eb.get("source_db") else ""
            pair_badge = _format_edge_pairing_badge(str(eb.get("pairing_status", "")))
            lines.append(
                f"- `{eb['edge']}` [{itype}]: **`{eb['part_id']}`**{pair_badge} — {eb['part_name']} "
                f"($K_{{1/2}} = {eb['matched_k_half']}$ mol, $n = {eb['matched_hill_n']}${src_tag})\n"
            )
        lines.append("\n")

    lines.append("## 3. Biological Parts Data Sources & Attribution\n")
    data_sources = (parts_lib or {}).get("data_sources", [])
    if data_sources:
        for ds in data_sources:
            lines.append(
                f"- **{ds['name']}** ({ds.get('license', 'Open access')}): "
                f"{ds.get('citation', '')} — `{ds.get('url', '')}`\n"
            )
    else:
        lines.append(
            "- **Cello 2.0 UCF (`CIDARLAB/Cello-UCF`):** MIT License — Nielsen et al., *Science* 352:aac7341 (2016)\n"
            "- **iGEM Registry of Standard Biological Parts:** CC BY 4.0 — Anderson promoters (`BBa_J231xx`), RBS (`BBa_B003x`), ssrA tags, and standard repressors\n"
            "- **Marionette Sensor Library:** Meyer et al., *Nat. Chem. Biol.* 15:196–204 (2019)\n"
            "- **Synthetic sRNA Scaffolds:** Na et al., *Nat. Biotechnol.* 31:170–174 (2013); Kelly et al., *Nucleic Acids Res.* 46:9875–9889 (2018)\n"
        )

    return "".join(lines)


# =============================================================================
# 3. MAIN AUDIT DRIVER
# =============================================================================

def _collect_extra_parts_paths(spec: ProblemSpec, cli_extra: List[str]) -> List[str]:
    merged: List[str] = []
    for p in list(getattr(spec.interface.library, "extra_parts_lib", [])) + list(cli_extra or []):
        if p and str(p) not in merged:
            merged.append(str(p))
    return merged


def main() -> int:
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    design_mode = str(getattr(spec.interface, "design_mode", "synthesize"))
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    corridors_payload = json.loads(Path(args.corridors).read_text(encoding="utf-8"))

    extra_paths = _collect_extra_parts_paths(spec, args.extra_parts)
    parts_lib = load_parts_library(args.parts, extra_paths=extra_paths)

    pairing_mode = args.pairing_mode or str(getattr(spec.interface.library, "pairing_mode", "prefer"))
    matcher = PartMatcher(
        parts_lib,
        pairing_mode=pairing_mode,
        pin_parts=dict(getattr(spec.interface.library, "pin_parts", {})),
        exclude_parts=list(getattr(spec.interface.library, "exclude_parts", [])),
    )

    t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(spec, plant_sim)
    unified_eval = BranchLossEvaluator(spec, corridors_payload, "branch_a_low_burden")

    # Collect candidates from island files, or instantiate directly in `evaluate` mode
    raw_candidates: List[Dict[str, Any]] = []
    for cand_file in args.candidates:
        payload = json.loads(Path(cand_file).read_text(encoding="utf-8"))
        for entry in payload.get("candidates", []):
            raw_candidates.append(entry)

    if not raw_candidates and design_mode == "evaluate" and spec.interface.controller is not None:
        mutator = CircuitMutator(spec, oracle_payload, np.random.default_rng(int(args.seed)))
        fixed_circuit = mutator.seed_from_spec(jitter=False)
        raw_candidates.append({
            "branch": "user_evaluate",
            "island_id": 0,
            "robust_metrics": {"total_loss": 0.0},
            "circuit": fixed_circuit.to_dict(),
        })

    if not raw_candidates:
        print("[ERROR] No candidates found across island files.", file=sys.stderr)
        return 1

    # Map to DNA parts and deduplicate identical constructs
    unique_constructs: Dict[str, Dict[str, Any]] = {}
    n_bounds = spec.interface.library.hill_n_bounds

    for entry in raw_candidates:
        raw_circ_dict = entry["circuit"]
        q_circ_dict, bom, sig = matcher.quantize_circuit_dict(raw_circ_dict, n_bounds)
        if sig not in unique_constructs:
            unique_constructs[sig] = {
                "source_branch": entry.get("branch", "unknown"),
                "source_island": entry.get("island_id", 0),
                "pre_quant_loss": float(entry.get("robust_metrics", {}).get("total_loss", 0.0)),
                "raw_circuit": raw_circ_dict,
                "circuit": circuit_from_dict(q_circ_dict, bom.get("nodes")),
                "bom": bom,
            }

    # Final high-precision RSSA audit on all unique part-matched circuits
    audited_records: List[Dict[str, Any]] = []
    for idx, (_, item) in enumerate(unique_constructs.items()):
        circ: ControllerCircuit = item["circuit"]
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

        n_srna = sum(1 for n in circ.nodes if n.family == "srna")
        n_prot = sum(1 for n in circ.nodes if n.family == "protein")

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

    pareto_front = compute_pareto_front(audited_records)
    total_fallbacks = sum(int(r["bill_of_materials"].get("fallback_count", 0)) for r in pareto_front)

    out_json_payload = {
        "system_name": spec.name,
        "audit_settings": {
            "design_mode": design_mode,
            "pairing_mode": pairing_mode,
            "extra_parts": extra_paths,
            "n_final_cells": int(args.n_final_cells),
            "plant_uncertainty": float(args.plant_uncertainty),
            "ctrl_uncertainty": float(args.ctrl_uncertainty),
            "total_raw_candidates": len(raw_candidates),
            "unique_part_matched_constructs": len(audited_records),
            "pareto_front_size": len(pareto_front),
            "pareto_fallback_edges": total_fallbacks,
        },
        "pareto_front": pareto_front,
        "all_audited_constructs": audited_records,
    }
    Path(args.out_json).write_text(json.dumps(out_json_payload, indent=2), encoding="utf-8")

    report_md = render_markdown_report(
        spec=spec,
        oracle_payload=oracle_payload,
        total_raw=len(raw_candidates),
        total_unique=len(audited_records),
        pareto_front=pareto_front,
        parts_lib=parts_lib,
        pairing_mode=pairing_mode,
    )
    Path(args.out_report).write_text(report_md, encoding="utf-8")

    print(
        f"=== TRISMEGISTUS Stage 4 Pareto Audit Done [{design_mode} | pairing={pairing_mode}] | "
        f"{len(audited_records)} unique DNA constructs -> {len(pareto_front)} Pareto-optimal "
        f"(fallbacks={total_fallbacks}) ==="
    )
    for item in pareto_front:
        fm = item["final_metrics"]
        comp = item["node_composition"]
        fb = int(item["bill_of_materials"].get("fallback_count", 0))
        fb_note = f", FALLBACK={fb}" if fb else ""
        print(
            f"  Rank #{item['pareto_rank']} [{item['source_branch']}] "
            f"({comp['srna']} sRNA + {comp['protein']} protein, {item['n_edges']} edges) | "
            f"Risk={fm['unified_risk_score']:.3f}, Phi_TL={fm['mean_phi_tl']:.3f}, "
            f"SafetyViol={100.0 * fm['safety_viol_fraction']:.1f}%{fb_note}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
