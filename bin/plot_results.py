#!/usr/bin/env python3
"""
TRISMEGISTUS — Publication-Grade Visualization Suite.

Generates 3 high-resolution (300 DPI) figures from pipeline outputs:
  1. fig1_closed_loop_dynamics.png : Open-loop vs. Oracle vs. DNA-matched closed-loop RSSA ensembles.
  2. fig2_pareto_tradeoffs.png      : Multi-objective Pareto front (Risk & CVaR vs. Host Burden).
  3. fig3_circuit_architecture.png  : Annotated genetic circuit schematic with matched BioBrick IDs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.sim_kernels import PlantSimulator
from lib.spec import ProblemSpec, SafeFormula

_EVOLVE_SPEC = importlib.util.spec_from_file_location(
    "evolve_island", REPO_ROOT / "bin" / "evolve_island.py"
)
assert _EVOLVE_SPEC is not None and _EVOLVE_SPEC.loader is not None
_EVOLVE_MOD = importlib.util.module_from_spec(_EVOLVE_SPEC)
sys.modules["evolve_island"] = _EVOLVE_MOD
_EVOLVE_SPEC.loader.exec_module(_EVOLVE_MOD)

ClosedLoopSimulator = _EVOLVE_MOD.ClosedLoopSimulator
ControllerCircuit = _EVOLVE_MOD.ControllerCircuit
ControllerNode = _EVOLVE_MOD.ControllerNode
RegulatoryEdge = _EVOLVE_MOD.RegulatoryEdge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render TRISMEGISTUS summary figures.")
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--baseline", required=True, help="Path to openloop_baseline.json.")
    parser.add_argument("--oracle", required=True, help="Path to oracle_profile.json.")
    parser.add_argument("--corridors", required=True, help="Path to calibrated_corridors.json.")
    parser.add_argument("--pareto", required=True, help="Path to pareto_front_circuits.json.")
    parser.add_argument("--n-cells", type=int, default=64, help="RSSA ensemble size for trajectory plot.")
    parser.add_argument("--outdir", default="results/04_pareto_results/figures", help="Output directory.")
    return parser.parse_args()


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)


def plot_dynamics(
    spec: ProblemSpec,
    baseline: Dict[str, Any],
    oracle: Dict[str, Any],
    corridors: Dict[str, Any],
    winner: Dict[str, Any],
    n_cells: int,
    out_path: Path,
) -> None:
    t_min = np.asarray(corridors["t_grid_min"], dtype=np.float64)
    t_h = t_min / 60.0

    # Reconstruct winning quantized circuit and simulate RSSA ensemble
    q_dict = winner["quantized_circuit"]
    circuit = ControllerCircuit(
        nodes=[ControllerNode(**n) for n in q_dict["nodes"]],
        edges=[RegulatoryEdge(**e) for e in q_dict["edges"]],
    )
    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(spec, plant_sim)
    cl_res = cl_sim.simulate_rssa_ensemble(
        circuit,
        t_min,
        n_cells=n_cells,
        seed=2026,
        plant_uncertainty=0.20,
        ctrl_uncertainty=spec.interface.library.ctrl_param_uncertainty,
    )

    sp_idx = spec.species_index()
    ol_root = baseline.get("openloop_rssa", baseline)
    or_root = oracle["oracle_rssa"]

    # Primary tracking target
    tgt0 = spec.objective.targets[0]
    allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}
    env: Dict[str, Any] = dict(spec.parameters)
    for name, idx in sp_idx.items():
        env[name] = cl_res["species"][:, :, idx]
    env["t"] = np.broadcast_to(t_min[None, :], (n_cells, len(t_min)))
    env["phi_tx"] = cl_res["phi_tx"]
    env["phi_tl"] = cl_res["phi_tl"]
    env["mu"] = spec.host.mu_max * cl_res["phi_tl"]

    f_obs = SafeFormula(tgt0.observable, allowed, context_label=tgt0.name)
    cl_obs = np.asarray(f_obs.evaluate(env), dtype=np.float64)
    if cl_obs.ndim == 0:
        cl_obs = np.full((n_cells, len(t_min)), float(cl_obs))
    cl_obs_mean = np.mean(cl_obs, axis=0)
    cl_obs_std = np.std(cl_obs, axis=0)

    corr_a = corridors["branches"]["branch_a_low_burden"]["targets"][tgt0.name]
    ref_traj = np.asarray(corr_a["center_traj"])
    lo_traj = np.asarray(corr_a["lower_traj"])
    hi_traj = np.asarray(corr_a["upper_traj"])

    ol_tgt = ol_root["targets"][tgt0.name]
    or_tgt = or_root["targets"][tgt0.name]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Primary Target Tracking
    ax = axes[0, 0]
    _style_ax(ax)
    ax.fill_between(t_h, lo_traj, hi_traj, color="#cbd5e1", alpha=0.45, label="Calibrated Corridor (Branch A)")
    ax.plot(t_h, ref_traj, "k--", linewidth=1.4, label="Target Reference")
    ax.plot(t_h, ol_tgt["obs_mean_traj"], color="#64748b", linewidth=1.6, label="Open-Loop (No Control)")
    ax.plot(t_h, or_tgt["obs_mean_traj"], color="#0d9488", linewidth=1.6, linestyle="-.", label="Ideal Oracle u*(t)")
    ax.plot(t_h, cl_obs_mean, color="#2563eb", linewidth=2.2, label=f"Rank #1 Controller (n={n_cells})")
    ax.fill_between(t_h, np.maximum(0.0, cl_obs_mean - cl_obs_std), cl_obs_mean + cl_obs_std, color="#2563eb", alpha=0.18)
    ax.set_title(f"A. Target Tracking: {tgt0.name}", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Molecules / cell")
    ax.legend(frameon=False, fontsize=8.5, loc="best")

    # Panel B: Safety Ceiling (first safety species, e.g., GFP_ib)
    ax = axes[0, 1]
    _style_ax(ax)
    if spec.objective.safety_ceilings:
        ceil_sp, ceil_val = next(iter(spec.objective.safety_ceilings.items()))
        c_i = sp_idx[ceil_sp]
        cl_sp_mean = np.mean(cl_res["species"][:, :, c_i], axis=0)
        cl_sp_std = np.std(cl_res["species"][:, :, c_i], axis=0)
        ol_sp = ol_root["species"][ceil_sp]
        or_sp = or_root["species"][ceil_sp]

        ax.axhline(ceil_val, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Safety Ceiling ({ceil_val:.0f})")
        ax.plot(t_h, ol_sp["mean_traj"], color="#64748b", linewidth=1.6, label="Open-Loop")
        ax.plot(t_h, or_sp["mean_traj"], color="#0d9488", linewidth=1.6, linestyle="-.", label="Ideal Oracle")
        ax.plot(t_h, cl_sp_mean, color="#2563eb", linewidth=2.2, label="Rank #1 Controller")
        ax.fill_between(t_h, np.maximum(0.0, cl_sp_mean - cl_sp_std), cl_sp_mean + cl_sp_std, color="#2563eb", alpha=0.18)
        ax.set_title(f"B. Toxicity / Aggregate Suppression: {ceil_sp}", fontweight="bold", loc="left")
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Molecules / cell")
        ax.legend(frameon=False, fontsize=8.5, loc="best")

    # Panel C: Host Ribosome Pool Phi_TL
    ax = axes[1, 0]
    _style_ax(ax)
    rib_floor = spec.objective.min_free_ribosomes
    cl_phi_mean = np.mean(cl_res["phi_tl"], axis=0)
    cl_phi_std = np.std(cl_res["phi_tl"], axis=0)
    ax.axhline(rib_floor, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Viability Floor ({rib_floor:.2f})")
    ax.plot(t_h, ol_root["host_bus"]["phi_tl_mean_traj"], color="#64748b", linewidth=1.6, label="Open-Loop")
    ax.plot(t_h, or_root["host_bus"]["phi_tl_mean_traj"], color="#0d9488", linewidth=1.6, linestyle="-.", label="Ideal Oracle")
    ax.plot(t_h, cl_phi_mean, color="#16a34a", linewidth=2.2, label="Rank #1 Controller")
    ax.fill_between(t_h, np.clip(cl_phi_mean - cl_phi_std, 0.0, 1.0), np.clip(cl_phi_mean + cl_phi_std, 0.0, 1.0), color="#16a34a", alpha=0.18)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("C. Host Free Ribosome Pool ($\\Phi_{\\mathrm{TL}}$)", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Free Ribosome Fraction")
    ax.legend(frameon=False, fontsize=8.5, loc="best")

    # Panel D: Controller Internal Regulator Dynamics
    ax = axes[1, 1]
    _style_ax(ax)
    n_plant = plant_sim.n_species
    palette = ["#7c3aed", "#ea580c", "#0284c7", "#db2777"]
    if circuit.nodes:
        for idx, node in enumerate(circuit.nodes):
            col = palette[idx % len(palette)]
            vals = cl_res["species"][:, :, n_plant + idx]
            m_traj = np.mean(vals, axis=0)
            s_traj = np.std(vals, axis=0)
            bom_node = winner["bill_of_materials"]["nodes"][idx]
            lbl = f"{node.id} [{node.family.upper()}]: {bom_node['part_id']}"
            ax.plot(t_h, m_traj, color=col, linewidth=2.0, label=lbl)
            ax.fill_between(t_h, np.maximum(0.0, m_traj - s_traj), m_traj + s_traj, color=col, alpha=0.16)
    else:
        ax.text(0.5, 0.5, "Direct Sensor-to-Actuator Wiring\n(0 Intermediate Nodes)", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("D. Controller Regulator Molecules (Stochastic RSSA)", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Molecules / cell")
    if circuit.nodes:
        ax.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle(f"TRISMEGISTUS Closed-Loop Verification — {spec.name}", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pareto(
    spec: ProblemSpec,
    pareto_payload: Dict[str, Any],
    out_path: Path,
) -> None:
    all_items = pareto_payload["all_audited_constructs"]
    front = pareto_payload["pareto_front"]
    front_ranks = {id(item): item["pareto_rank"] for item in front}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Risk Score vs. Host Resource Burden
    ax = axes[0]
    _style_ax(ax)
    for item in all_items:
        fm = item["final_metrics"]
        comp = item["node_composition"]
        is_front = "pareto_rank" in item
        marker = "o" if comp["protein"] == 0 else "s"
        color = "#2563eb" if is_front else "#94a3b8"
        alpha = 0.95 if is_front else 0.55
        size = 110 if is_front else 55
        ax.scatter(
            fm["resource_burden"],
            fm["unified_risk_score"],
            s=size,
            c=color,
            marker=marker,
            alpha=alpha,
            edgecolors="black" if is_front else "none",
            linewidths=0.9,
            zorder=4 if is_front else 2,
        )
        if is_front:
            ax.annotate(
                f"#{item['pareto_rank']} ({comp['srna']}R/{comp['protein']}P)",
                (fm["resource_burden"], fm["unified_risk_score"]),
                textcoords="offset points",
                xytext=(7, 5),
                fontsize=8.5,
                fontweight="bold",
                color="#1e3a8a",
            )

    if len(front) > 1:
        f_sorted = sorted(front, key=lambda x: x["final_metrics"]["resource_burden"])
        ax.plot(
            [x["final_metrics"]["resource_burden"] for x in f_sorted],
            [x["final_metrics"]["unified_risk_score"] for x in f_sorted],
            color="#2563eb",
            linestyle="--",
            linewidth=1.3,
            zorder=3,
        )

    ax.scatter([], [], c="#2563eb", marker="o", s=80, edgecolors="black", label="Pareto: sRNA-only")
    ax.scatter([], [], c="#2563eb", marker="s", s=80, edgecolors="black", label="Pareto: Hybrid sRNA+Protein")
    ax.scatter([], [], c="#94a3b8", marker="o", s=55, alpha=0.6, label="Dominated Constructs")
    ax.set_title("A. Pareto Front: Control Risk vs. Host Burden", fontweight="bold", loc="left")
    ax.set_xlabel("Mean Metabolic Burden $(1 - \\Phi_{\\mathrm{TX}}) + (1 - \\Phi_{\\mathrm{TL}})$")
    ax.set_ylabel("Unified Risk Score (Lower is Better)")
    ax.legend(frameon=False, fontsize=8.5, loc="best")

    # Panel B: CVaR_25 Tail Risk vs. Mean Free Ribosomes Phi_TL
    ax = axes[1]
    _style_ax(ax)
    ax.axvline(spec.objective.min_free_ribosomes, color="#dc2626", linestyle="--", linewidth=1.4, label="Ribosome Floor")
    for item in all_items:
        fm = item["final_metrics"]
        is_front = "pareto_rank" in item
        ax.scatter(
            fm["mean_phi_tl"],
            fm["cvar_25"],
            s=110 if is_front else 55,
            c="#16a34a" if is_front else "#94a3b8",
            alpha=0.95 if is_front else 0.55,
            edgecolors="black" if is_front else "none",
            zorder=4 if is_front else 2,
        )
        if is_front:
            ax.annotate(
                f"#{item['pareto_rank']}",
                (fm["mean_phi_tl"], fm["cvar_25"]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8.5,
                fontweight="bold",
                color="#14532d",
            )

    ax.set_title("B. Worst-Quartile Tail Risk ($\\mathrm{CVaR}_{0.25}$) vs. Free Ribosomes", fontweight="bold", loc="left")
    ax.set_xlabel("Mean Free Ribosome Fraction $\\Phi_{\\mathrm{TL}}$ (Higher is Better)")
    ax.set_ylabel("Tail Risk $\\mathrm{CVaR}_{0.25}$ (Lower is Better)")
    ax.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle(f"TRISMEGISTUS Multi-Objective Design Space — {spec.name}", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_circuit_diagram(
    spec: ProblemSpec,
    winner: Dict[str, Any],
    out_path: Path,
) -> None:
    bom = winner["bill_of_materials"]
    q_circ = winner["quantized_circuit"]
    active_acts = spec.active_actuators()
    act_labels = [f"{a.mode}\n({a.reaction or a.target_species})" for a in active_acts]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.0)
    ax.axis("off")

    coords: Dict[str, tuple[float, float]] = {}

    # Column 1: Allowed Sensors
    sensors = spec.interface.sensors
    for i, s_name in enumerate(sensors):
        y = 3.0 + (i - (len(sensors) - 1) / 2.0) * 1.9
        coords[s_name] = (1.5, y)
        box = FancyBboxPatch((0.4, y - 0.42), 2.2, 0.84, boxstyle="round,pad=0.12", fc="#e0f2fe", ec="#0284c7", lw=1.8)
        ax.add_patch(box)
        ax.text(1.5, y, f"SENSOR\n{s_name}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0c4a6e")

    # Column 2: Controller Regulator Nodes
    nodes = q_circ["nodes"]
    for i, nd in enumerate(nodes):
        y = 3.0 + (i - (len(nodes) - 1) / 2.0) * 2.1
        coords[nd["id"]] = (5.0, y)
        bom_n = bom["nodes"][i]
        is_srna = nd["family"] == "srna"
        fc = "#f3e8ff" if is_srna else "#fef3c7"
        ec = "#7c3aed" if is_srna else "#d97706"
        tc = "#4c1d95" if is_srna else "#78350f"
        box = FancyBboxPatch((3.65, y - 0.58), 2.7, 1.16, boxstyle="round,pad=0.12", fc=fc, ec=ec, lw=2.0)
        ax.add_patch(box)
        ax.text(
            5.0,
            y,
            f"{nd['id']} ({nd['family'].upper()})\n{bom_n['part_id']}\n$\\tau={nd['tau_min']}$m, $\\alpha_{{max}}={nd['alpha_max']:.0f}$",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=tc,
        )

    # Column 3: Active Actuators
    for a_i, lbl in enumerate(act_labels):
        y = 3.0 + (a_i - (len(act_labels) - 1) / 2.0) * 1.9
        coords[f"act:{a_i}"] = (8.5, y)
        box = FancyBboxPatch((7.35, y - 0.48), 2.3, 0.96, boxstyle="round,pad=0.12", fc="#dcfce7", ec="#16a34a", lw=1.8)
        ax.add_patch(box)
        ax.text(8.5, y, f"ACTUATOR\n{lbl}", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#14532d")

    # Draw Regulatory Edges
    for idx, ed in enumerate(q_circ["edges"]):
        if ed["source"] not in coords or ed["target"] not in coords:
            continue
        x1, y1 = coords[ed["source"]]
        x2, y2 = coords[ed["target"]]
        is_act = ed["mode"] == "activate"
        color = "#15803d" if is_act else "#dc2626"
        style = "-|>" if is_act else "-["
        rad = 0.14 if ed["source"] == ed["target"] else (0.06 * ((idx % 3) - 1))

        arrow = FancyArrowPatch(
            (x1 + 1.15, y1),
            (x2 - 1.25, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=style,
            mutation_scale=14,
            linewidth=2.0,
            color=color,
        )
        ax.add_patch(arrow)

        xm = 0.5 * (x1 + x2)
        ym = 0.5 * (y1 + y2) + (0.28 if idx % 2 == 0 else -0.32)
        bom_e = bom["edges"][idx]
        ax.text(
            xm,
            ym,
            f"{bom_e['part_id']}\n$K_{{1/2}}={ed['k_half']:.0f}$, $n={ed['hill_n']:.1f}$",
            ha="center",
            va="center",
            fontsize=7.8,
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.9, lw=0.8),
        )

    fm = winner["final_metrics"]
    ax.set_title(
        f"Rank #{winner['pareto_rank']} Genetic Controller Blueprint ({winner['source_branch']}) | "
        f"Mean $\\Phi_{{TL}}={fm['mean_phi_tl']:.3f}$, Safety Viol.={100.0 * fm['safety_viol_fraction']:.1f}%",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    spec = ProblemSpec.from_json(args.spec)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    corridors = json.loads(Path(args.corridors).read_text(encoding="utf-8"))
    pareto = json.loads(Path(args.pareto).read_text(encoding="utf-8"))

    winner = pareto["pareto_front"][0]

    p1 = outdir / "fig1_closed_loop_dynamics.png"
    p2 = outdir / "fig2_pareto_tradeoffs.png"
    p3 = outdir / "fig3_circuit_architecture.png"

    plot_dynamics(spec, baseline, oracle, corridors, winner, int(args.n_cells), p1)
    plot_pareto(spec, pareto, p2)
    plot_circuit_diagram(spec, winner, p3)

    print(f"Saved publication figures to {outdir}:")
    print(f"  - {p1.name}")
    print(f"  - {p2.name}")
    print(f"  - {p3.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
