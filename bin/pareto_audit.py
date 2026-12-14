#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 4: PARETO_PART_AUDIT

1. Aggregates candidate circuits from all evolution islands across Branch A and Branch B.
2. Maps continuous evolved node/edge parameters onto nearest characterized biological
   parts in data/igem_parts_library.json (Part Matching / Parameter Quantization),
   respecting biophysical separation between TF-promoter DNA binding and sRNA-mRNA
   antisense seed hybridization.
3. Re-evaluates every part-matched construct on an extended stochastic RSSA ensemble
   (--n-final-cells) with simultaneous host (±20%) and part (±15%) uncertainty.
4. Extracts the non-dominated 3D Pareto Front across:
     - Objective 1: Tracking & Tail Safety Risk (Corridor + Safety + Ribosome + CVaR_25)
     - Objective 2: Host Metabolic Resource Burden (RNAP + Ribosome load)
     - Objective 3: Genetic Assembly Complexity (Nodes + Edges)
5. Generates pareto_front_circuits.json and a human-readable pareto_tradeoff_report.md
   with full source/license attribution for every matched part.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    parser.add_argument("--parts", required=True, help="Path to igem_parts_library.json.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="One or more island candidate JSON files.",
    )
    parser.add_argument("--n-final-cells", type=int, default=200, help="Final RSSA audit cell count.")
    parser.add_argument("--plant-uncertainty", type=float, default=0.20, help="Host/plant parameter spread.")
    parser.add_argument("--ctrl-uncertainty", type=float, default=0.15, help="Controller part parameter spread.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for final audit.")
    parser.add_argument("--out-json", default="pareto_front_circuits.json", help="Output Pareto JSON.")
    parser.add_argument("--out-report", default="pareto_tradeoff_report.md", help="Output Markdown report.")
    return parser.parse_args()


# =============================================================================
# 1. DNA PART MATCHING (CONTINUOUS -> CHARACTERIZED BIO-PARTS)
# =============================================================================

class PartMatcher:
    """Quantizes continuous controller nodes and regulatory edges to real characterized parts."""

    def __init__(self, parts_lib: Dict[str, Any]):
        self.srna_parts: List[Dict[str, Any]] = parts_lib.get("srna_parts", [])
        self.protein_parts: List[Dict[str, Any]] = parts_lib.get("protein_parts", [])
        fallback_ifaces: List[Dict[str, Any]] = parts_lib.get("regulatory_interfaces", [])
        self.tf_interfaces: List[Dict[str, Any]] = parts_lib.get("tf_promoter_interfaces", fallback_ifaces)
        self.srna_interfaces: List[Dict[str, Any]] = parts_lib.get("srna_target_interfaces", fallback_ifaces)

    def _match_node(self, node_dict: Dict[str, Any]) -> Tuple[ControllerNode, Dict[str, Any], float]:
        family = node_dict["family"]
        pool = self.srna_parts if family == "srna" else self.protein_parts
        if not pool:
            raise ValueError(f"Parts library contains no entries for node family '{family}'.")

        best_part = pool[0]
        best_dist = float("inf")
        for part in pool:
            d_tau = abs(np.log(max(node_dict["tau_min"], 0.1) / max(part["tau_min"], 0.1)))
            d_alpha = abs(np.log(max(node_dict["alpha_max"], 0.1) / max(part["alpha_max"], 0.1)))
            dist = 0.6 * d_tau + 0.4 * d_alpha
            if dist < best_dist:
                best_dist = dist
                best_part = part

        quantized_node = ControllerNode(
            id=node_dict["id"],
            family=family,
            tau_min=float(best_part["tau_min"]),
            alpha_0=float(best_part["alpha_0"]),
            alpha_max=float(best_part["alpha_max"]),
            w_tx=float(best_part["w_tx"]),
            w_tl=float(best_part["w_tl"]),
        )
        bom_entry = {
            "node_id": node_dict["id"],
            "family": family,
            "part_id": best_part["part_id"],
            "part_name": best_part["name"],
            "source_db": best_part.get("source_db", "Curated"),
            "citation": best_part.get("citation", ""),
            "continuous_tau_min": round(float(node_dict["tau_min"]), 2),
            "matched_tau_min": float(best_part["tau_min"]),
            "continuous_alpha_max": round(float(node_dict["alpha_max"]), 1),
            "matched_alpha_max": float(best_part["alpha_max"]),
        }
        return quantized_node, bom_entry, float(best_dist)

    def _match_edge(
        self,
        edge_dict: Dict[str, Any],
        src_family: str,
        n_bounds: Tuple[float, float],
    ) -> Tuple[RegulatoryEdge, Dict[str, Any], float]:
        iface_pool = self.srna_interfaces if src_family == "srna" else self.tf_interfaces
        if not iface_pool:
            raise ValueError(f"Parts library contains no regulatory interfaces for source family '{src_family}'.")

        best_iface = iface_pool[0]
        best_dist = float("inf")
        for iface in iface_pool:
            d_k = abs(np.log(max(edge_dict["k_half"], 0.1) / max(iface["k_half"], 0.1)))
            d_n = abs(float(edge_dict["hill_n"]) - float(iface["hill_n"])) / 2.0
            dist = 0.7 * d_k + 0.3 * d_n
            if dist < best_dist:
                best_dist = dist
                best_iface = iface

        matched_n = float(np.clip(best_iface["hill_n"], n_bounds[0], n_bounds[1]))
        quantized_edge = RegulatoryEdge(
            source=edge_dict["source"],
            target=edge_dict["target"],
            mode=edge_dict["mode"],
            k_half=float(best_iface["k_half"]),
            hill_n=matched_n,
        )
        bom_entry = {
            "edge": f"{edge_dict['source']} --({edge_dict['mode']})--> {edge_dict['target']}",
            "interface_type": "sRNA-mRNA seed" if src_family == "srna" else "TF-promoter/operator",
            "part_id": best_iface["part_id"],
            "part_name": best_iface["name"],
            "source_db": best_iface.get("source_db", "Curated"),
            "citation": best_iface.get("citation", ""),
            "continuous_k_half": round(float(edge_dict["k_half"]), 1),
            "matched_k_half": float(best_iface["k_half"]),
            "continuous_hill_n": round(float(edge_dict["hill_n"]), 2),
            "matched_hill_n": matched_n,
        }
        return quantized_edge, bom_entry, float(best_dist)

    def quantize_circuit(
        self, circuit_dict: Dict[str, Any], n_bounds: Tuple[float, float]
    ) -> Tuple[ControllerCircuit, Dict[str, Any], str]:
        q_nodes: List[ControllerNode] = []
        node_bom: List[Dict[str, Any]] = []
        dists: List[float] = []
        node_family_map: Dict[str, str] = {}

        for nd in circuit_dict["nodes"]:
            node_family_map[nd["id"]] = nd["family"]
            qn, bom, d = self._match_node(nd)
            q_nodes.append(qn)
            node_bom.append(bom)
            dists.append(d)

        q_edges: List[RegulatoryEdge] = []
        edge_bom: List[Dict[str, Any]] = []
        for ed in circuit_dict["edges"]:
            src_family = node_family_map.get(ed["source"], "sensor")
            qe, bom, d = self._match_edge(ed, src_family, n_bounds)
            q_edges.append(qe)
            edge_bom.append(bom)
            dists.append(d)

        # Canonical signature for deduplicating identical DNA constructs
        sig_nodes = tuple((b["node_id"], b["part_id"]) for b in node_bom)
        sig_edges = tuple((b["edge"], b["part_id"]) for b in edge_bom)
        signature = json.dumps({"nodes": sig_nodes, "edges": sig_edges}, sort_keys=True)

        bom_summary = {
            "nodes": node_bom,
            "edges": edge_bom,
            "mean_quantization_drift": round(float(np.mean(dists)) if dists else 0.0, 4),
        }
        return ControllerCircuit(nodes=q_nodes, edges=q_edges), bom_summary, signature


# =============================================================================
# 2. MULTI-OBJECTIVE PARETO FRONT EXTRACTION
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
# 3. REPORT GENERATOR
# =============================================================================

def render_markdown_report(
    spec: ProblemSpec,
    oracle_payload: Dict[str, Any],
    total_raw: int,
    total_unique: int,
    pareto_front: List[Dict[str, Any]],
    parts_lib: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = []
    lines.append(f"# TRISMEGISTUS Pareto Synthesis Report: `{spec.name}`\n")
    lines.append(
        f"- **Horizon:** {spec.objective.t_horizon_min:.0f} min | "
        f"**Allowed Sensors:** `{', '.join(spec.interface.sensors)}` | "
        f"**sRNA Enabled:** `{spec.interface.library.allow_srna}`\n"
        f"- **Oracle Feasibility:** `{'PASS' if oracle_payload['feasible_under_oracle'] else 'TIGHT CONSTRAINTS'}` "
        f"(Ideal Oracle Loss = `{oracle_payload['optimizer']['final_loss']:.4f}`)\n"
        f"- **Candidate Pool:** {total_raw} island elites $\\to$ {total_unique} unique DNA-matched constructs "
        f"$\\to$ **{len(pareto_front)} Pareto-optimal designs**\n"
    )

    lines.append("## 1. Pareto-Optimal Controller Trade-Offs\n")
    lines.append(
        "| Rank | Source Branch | Architecture | Risk Score | CVaR_25 | "
        "Mean $\\Phi_{\\text{TL}}$ | Safety Viol. | Resource Burden | Quant. Drift |\n"
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    for item in pareto_front:
        fm = item["final_metrics"]
        comp = item["node_composition"]
        arch_str = f"{comp['srna']} sRNA + {comp['protein']} protein ({item['n_edges']} edges)"
        lines.append(
            f"| **#{item['pareto_rank']}** | `{item['source_branch']}` | {arch_str} | "
            f"{fm['unified_risk_score']:.3f} | {fm['cvar_25']:.3f} | "
            f"{fm['mean_phi_tl']:.3f} | {100.0 * fm['safety_viol_fraction']:.1f}% | "
            f"{fm['resource_burden']:.3f} | {item['bill_of_materials']['mean_quantization_drift']:.3f} |\n"
        )

    lines.append("\n## 2. Wet-Lab Bill of Materials (Characterized Bio-Parts)\n")
    for item in pareto_front:
        bom = item["bill_of_materials"]
        lines.append(f"### Design #{item['pareto_rank']} (`{item['source_branch']}`)\n")
        if bom["nodes"]:
            lines.append("**Regulator Nodes:**\n")
            for nb in bom["nodes"]:
                src_tag = f" | *Source:* {nb['source_db']}" if nb.get("source_db") else ""
                lines.append(
                    f"- `{nb['node_id']}` ({nb['family']}): **`{nb['part_id']}`** — {nb['part_name']} "
                    f"($\\tau = {nb['matched_tau_min']}$ min, $\\alpha_{{\\max}} = {nb['matched_alpha_max']}$ mol/h{src_tag})\n"
                )
        else:
            lines.append("**Regulator Nodes:** Direct sensor-to-actuator wiring (0 intermediate genes)\n")

        lines.append("**Regulatory Interfaces:**\n")
        for eb in bom["edges"]:
            itype = eb.get("interface_type", "Regulatory interface")
            src_tag = f" | *Source:* {eb['source_db']}" if eb.get("source_db") else ""
            lines.append(
                f"- `{eb['edge']}` [{itype}]: **`{eb['part_id']}`** — {eb['part_name']} "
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
# 4. MAIN AUDIT DRIVER
# =============================================================================

def main() -> int:
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    corridors_payload = json.loads(Path(args.corridors).read_text(encoding="utf-8"))
    parts_lib = json.loads(Path(args.parts).read_text(encoding="utf-8"))

    t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(spec, plant_sim)
    matcher = PartMatcher(parts_lib)

    # Use Branch A evaluator as the unified reference scale so Branch A and B designs
    # are compared on an identical, apples-to-apples risk metric
    unified_eval = BranchLossEvaluator(spec, corridors_payload, "branch_a_low_burden")

    # Collect all island candidates
    raw_candidates: List[Dict[str, Any]] = []
    for cand_file in args.candidates:
        payload = json.loads(Path(cand_file).read_text(encoding="utf-8"))
        for entry in payload.get("candidates", []):
            raw_candidates.append(entry)

    if not raw_candidates:
        print("[ERROR] No candidates found across island files.", file=sys.stderr)
        return 1

    # Map to DNA parts and deduplicate identical constructs
    unique_constructs: Dict[str, Dict[str, Any]] = {}
    n_bounds = spec.interface.library.hill_n_bounds

    for entry in raw_candidates:
        q_circuit, bom, sig = matcher.quantize_circuit(entry["circuit"], n_bounds)
        if sig not in unique_constructs:
            unique_constructs[sig] = {
                "source_branch": entry["branch"],
                "source_island": entry["island_id"],
                "pre_quant_loss": entry["robust_metrics"]["total_loss"],
                "circuit": q_circuit,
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
            "final_metrics": metrics,
        })

    pareto_front = compute_pareto_front(audited_records)

    out_json_payload = {
        "system_name": spec.name,
        "audit_settings": {
            "n_final_cells": int(args.n_final_cells),
            "plant_uncertainty": float(args.plant_uncertainty),
            "ctrl_uncertainty": float(args.ctrl_uncertainty),
            "total_raw_candidates": len(raw_candidates),
            "unique_part_matched_constructs": len(audited_records),
            "pareto_front_size": len(pareto_front),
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
    )
    Path(args.out_report).write_text(report_md, encoding="utf-8")

    print(
        f"=== TRISMEGISTUS Stage 4 Pareto Audit Done | "
        f"{len(audited_records)} unique DNA constructs -> {len(pareto_front)} Pareto-optimal ==="
    )
    for item in pareto_front:
        fm = item["final_metrics"]
        comp = item["node_composition"]
        print(
            f"  Rank #{item['pareto_rank']} [{item['source_branch']}] "
            f"({comp['srna']} sRNA + {comp['protein']} protein, {item['n_edges']} edges) | "
            f"Risk={fm['unified_risk_score']:.3f}, Phi_TL={fm['mean_phi_tl']:.3f}, "
            f"SafetyViol={100.0 * fm['safety_viol_fraction']:.1f}%"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
