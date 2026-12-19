#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 5 Publication-Grade Visualization Suite (300 DPI).

Generates 4 figures directly from pipeline outputs (zero dependency on legacy island simulator):
  1. fig1_closed_loop_dynamics.png : Open-loop vs. Oracle vs. DNA-matched tRSSA ensemble (intrinsic + extrinsic).
  2. fig2_denoising_ablation.png   : Stage 4 Before vs. After Intrinsic Denoising (theta_nom vs theta_denoised)
                                     and nested intrinsic (0% unc.) vs. extrinsic noise decomposition.
  3. fig3_pareto_tradeoffs.png     : 4D Multi-Objective Pareto Front (Tracking vs Noise & Risk vs Burden).
  4. fig4_circuit_architecture.png : Annotated Genetic Circuit Blueprint (Nodes, Promoters, Sequestration).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.closed_loop import ClosedLoopSimulator, normalize_circuit_dict
from lib.metrics import evaluate_observables
from lib.sim_kernels import PlantSimulator, build_reference_trajectories
from lib.spec import ProblemSpec
from lib.supergraph import DEFAULT_ACTIVATE_GAIN, DEFAULT_SRNA_DEG_RATE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render TRISMEGISTUS Stage 5 publication figures.")
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--baseline", required=True, help="Path to openloop_baseline.json.")
    parser.add_argument("--oracle", default=None, help="Optional path to oracle_profile.json.")
    parser.add_argument("--corridors", default=None, help="Optional path to calibrated_corridors.json.")
    parser.add_argument("--pareto", required=True, help="Path to pareto_front_circuits.json.")
    parser.add_argument("--n-cells", type=int, default=48, help="Extrinsic tRSSA cells for Panels B/C and fallback.")
    parser.add_argument("--outdir", default="figures", help="Output directory.")
    return parser.parse_args()


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)


def _fmt_num(val: Any, fmt: str, default: str = "?") -> str:
    if val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(num):
        return default
    return format(num, fmt)


def _interp_to_grid(
    vals: Optional[Sequence[float]],
    t_src: Optional[Sequence[float]],
    t_dst: np.ndarray,
) -> Optional[np.ndarray]:
    if vals is None:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or t_dst.size == 0:
        return None
    if arr.size == t_dst.size:
        return arr
    if t_src is not None and len(t_src) == arr.size and len(t_src) > 1:
        return np.interp(t_dst, np.asarray(t_src, dtype=np.float64), arr)
    if arr.size == 1:
        return np.full(t_dst.shape, float(arr[0]), dtype=np.float64)
    return np.interp(
        np.linspace(0.0, 1.0, t_dst.size),
        np.linspace(0.0, 1.0, arr.size),
        arr,
    )


def _pick_t_grid(
    spec: ProblemSpec,
    pareto_payload: Dict[str, Any],
    corridors: Optional[Dict[str, Any]] = None,
    oracle: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    for candidate in (
        pareto_payload.get("t_grid_min"),
        corridors.get("t_grid_min") if corridors else None,
        oracle.get("t_grid_min") if oracle else None,
    ):
        if candidate is not None and len(candidate) > 0:
            return np.asarray(candidate, dtype=np.float64)
    return np.linspace(0.0, float(spec.objective.t_horizon_min), 144, dtype=np.float64)


def _extract_corridor_band(
    corridors: Optional[Dict[str, Any]],
    tgt_name: str,
    t_dst: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extracts a diagnostic lower/upper envelope regardless of legacy/new schema keys."""
    if not isinstance(corridors, dict):
        return None
    c_t = corridors.get("t_grid_min")

    for group_key in ("diagnostic_envelopes", "envelopes", "branches"):
        group = corridors.get(group_key)
        if not isinstance(group, dict) or not group:
            continue
        first_entry = next(iter(group.values()))
        if not isinstance(first_entry, dict):
            continue
        targets = first_entry.get("targets") if isinstance(first_entry.get("targets"), dict) else first_entry
        tc = targets.get(tgt_name) if isinstance(targets, dict) else None
        if isinstance(tc, dict) and tc.get("lower_traj") is not None and tc.get("upper_traj") is not None:
            lo = _interp_to_grid(tc["lower_traj"], c_t, t_dst)
            hi = _interp_to_grid(tc["upper_traj"], c_t, t_dst)
            if lo is not None and hi is not None:
                return lo, hi
    return None


def plot_dynamics(
    spec: ProblemSpec,
    baseline: Dict[str, Any],
    oracle: Optional[Dict[str, Any]],
    corridors: Optional[Dict[str, Any]],
    pareto_payload: Dict[str, Any],
    winner: Dict[str, Any],
    n_cells: int,
    out_path: Path,
) -> None:
    settings = pareto_payload.get("audit_settings") or {}
    t_min = _pick_t_grid(spec, pareto_payload, corridors, oracle)
    t_h = t_min / 60.0
    ref_curves = build_reference_trajectories(spec, t_min)

    act_gain = float(settings.get("activate_gain", DEFAULT_ACTIVATE_GAIN))
    srna_deg = float(settings.get("srna_deg_rate", DEFAULT_SRNA_DEG_RATE))
    ext_audit = winner.get("extrinsic_audit_quantized") or {}
    int_audit = winner.get("intrinsic_audit_quantized") or {}
    ext_params = ext_audit.get("audit_params") or {}

    plant_unc = float(ext_params.get("plant_uncertainty", settings.get("plant_uncertainty", 0.20)))
    default_ctrl_unc = spec.interface.library.ctrl_param_uncertainty
    ctrl_unc = float(ext_params.get("ctrl_uncertainty", settings.get("ctrl_uncertainty", default_ctrl_unc if default_ctrl_unc is not None else 0.0)))
    audit_seed = int(ext_params.get("seed", winner.get("audit_seed", settings.get("audit_seed", settings.get("seed", 2026)))))
    sim_use_crn = bool(ext_params.get("use_crn", True))
    sim_n_cells = int(ext_params.get("n_cells", n_cells)) if n_cells > 0 else 0

    raw_q_circ = winner.get("quantized_circuit") or winner.get("continuous_circuit")
    if raw_q_circ is None:
        raise ValueError("Winner record is missing both 'quantized_circuit' and 'continuous_circuit'.")
    q_circ = normalize_circuit_dict(raw_q_circ)

    plant_sim = PlantSimulator(spec)
    cl_res = None
    obs_map: Dict[str, np.ndarray] = {}
    if sim_n_cells > 0:
        cl_sim = ClosedLoopSimulator(spec, plant_sim, activate_gain=act_gain, srna_deg_rate=srna_deg)
        cl_res = cl_sim.simulate_trssa_ensemble(
            q_circ,
            t_min,
            n_cells=sim_n_cells,
            seed=audit_seed,
            plant_uncertainty=plant_unc,
            ctrl_uncertainty=ctrl_unc,
            use_crn=sim_use_crn,
        )
        obs_map = evaluate_observables(
            spec, t_min, cl_res.species[:, :, : plant_sim.n_species],
            cl_res.phi_tx, cl_res.phi_tl, cl_res.mu_per_h,
        )

    sp_idx = spec.species_index()
    ol_root = baseline.get("openloop_rssa") or baseline
    ol_t = baseline.get("t_grid_min")
    or_root = oracle.get("oracle_rssa") if oracle else None
    or_t = oracle.get("t_grid_min") if oracle else None

    tgt0 = spec.objective.targets[0]
    ext_t = ext_audit.get("t_grid_min") or pareto_payload.get("t_grid_min")
    int_t = int_audit.get("t_grid_min") or pareto_payload.get("t_grid_min")

    ext_bands = (ext_audit.get("quantile_bands") or {}).get(tgt0.name)
    int_bands = (int_audit.get("quantile_bands") or {}).get(tgt0.name)

    cl_obs_med = cl_obs_p05 = cl_obs_p95 = cl_obs_mean = None
    if isinstance(ext_bands, dict) and all(ext_bands.get(k) is not None for k in ("p05", "p50", "p95", "mean")):
        cl_obs_med = _interp_to_grid(ext_bands["p50"], ext_t, t_min)
        cl_obs_p05 = _interp_to_grid(ext_bands["p05"], ext_t, t_min)
        cl_obs_p95 = _interp_to_grid(ext_bands["p95"], ext_t, t_min)
        cl_obs_mean = _interp_to_grid(ext_bands["mean"], ext_t, t_min)
    elif tgt0.name in obs_map:
        arr0 = obs_map[tgt0.name]
        cl_obs_med = np.percentile(arr0, 50, axis=0)
        cl_obs_p05 = np.percentile(arr0, 5, axis=0)
        cl_obs_p95 = np.percentile(arr0, 95, axis=0)
        cl_obs_mean = np.mean(arr0, axis=0)

    int_p05 = int_p95 = None
    if isinstance(int_bands, dict) and int_bands.get("p05") is not None and int_bands.get("p95") is not None:
        int_p05 = _interp_to_grid(int_bands["p05"], int_t, t_min)
        int_p95 = _interp_to_grid(int_bands["p95"], int_t, t_min)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Primary Target Tracking (with nested Intrinsic 0% vs Extrinsic bands)
    ax = axes[0, 0]
    _style_ax(ax)
    env_band = _extract_corridor_band(corridors, tgt0.name, t_min)
    if env_band is not None:
        ax.fill_between(t_h, env_band[0], env_band[1], color="#cbd5e1", alpha=0.38, label="Oracle Diagnostic Envelope", zorder=1)

    ax.plot(t_h, ref_curves[tgt0.name]["smoothed"], "k--", linewidth=1.4, label="Target Reference", zorder=5)
    ol_tgt = (ol_root.get("targets") or {}).get(tgt0.name)
    if isinstance(ol_tgt, dict):
        ol_traj = _interp_to_grid(ol_tgt.get("obs_mean_traj"), ol_t, t_min)
        if ol_traj is not None:
            ax.plot(t_h, ol_traj, color="#64748b", linewidth=1.6, label="Open-Loop", zorder=4)
    or_tgt = ((or_root or {}).get("targets") or {}).get(tgt0.name)
    if isinstance(or_tgt, dict):
        or_traj = _interp_to_grid(or_tgt.get("obs_mean_traj"), or_t, t_min)
        if or_traj is not None:
            ax.plot(t_h, or_traj, color="#0d9488", linewidth=1.6, linestyle="-.", label="Ideal Oracle u*(t)", zorder=4)

    if cl_obs_p05 is not None and cl_obs_p95 is not None:
        ax.fill_between(t_h, cl_obs_p05, cl_obs_p95, color="#2563eb", alpha=0.16, label="Rank #1 p05–p95 (Extrinsic)", zorder=2)
    if int_p05 is not None and int_p95 is not None:
        ax.fill_between(t_h, int_p05, int_p95, color="#0ea5e9", alpha=0.28, label="Rank #1 p05–p95 (Intrinsic, 0% unc.)", zorder=3)
    if cl_obs_med is not None:
        ax.plot(t_h, cl_obs_med, color="#2563eb", linewidth=2.2, label="Rank #1 Median (Extrinsic)", zorder=6)
    if cl_obs_mean is not None:
        ax.plot(t_h, cl_obs_mean, color="#1d4ed8", linewidth=1.1, linestyle=":", label="Rank #1 Mean (Extrinsic)", zorder=6)

    ax.set_title(f"A. Target Tracking: {tgt0.name}", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Molecules / cell")
    ax.legend(frameon=False, fontsize=7.6, loc="best")

    # Panel B: Safety Ceiling OR Secondary Target / Sensor
    ax = axes[0, 1]
    _style_ax(ax)
    has_legend_b = False
    if spec.objective.safety_ceilings:
        ceil_sp, ceil_val = next(iter(spec.objective.safety_ceilings.items()))
        c_i = sp_idx[ceil_sp]
        if ceil_val is not None:
            ax.axhline(float(ceil_val), color="#dc2626", linestyle="--", linewidth=1.5, label=f"Safety Ceiling ({float(ceil_val):.0f})")
            has_legend_b = True
        ol_sp = (ol_root.get("species") or {}).get(ceil_sp)
        if isinstance(ol_sp, dict):
            ol_sp_traj = _interp_to_grid(ol_sp.get("mean_traj"), ol_t, t_min)
            if ol_sp_traj is not None:
                ax.plot(t_h, ol_sp_traj, color="#64748b", lw=1.6, label="Open-Loop")
                has_legend_b = True
        or_sp = ((or_root or {}).get("species") or {}).get(ceil_sp)
        if isinstance(or_sp, dict):
            or_sp_traj = _interp_to_grid(or_sp.get("mean_traj"), or_t, t_min)
            if or_sp_traj is not None:
                ax.plot(t_h, or_sp_traj, color="#0d9488", lw=1.6, ls="-.", label="Oracle")
                has_legend_b = True
        if cl_res is not None:
            vals = cl_res.species[:, :, c_i]
            ax.fill_between(t_h, np.percentile(vals, 5, axis=0), np.percentile(vals, 95, axis=0), color="#2563eb", alpha=0.18)
            ax.plot(t_h, np.mean(vals, axis=0), color="#2563eb", lw=2.2, label="Rank #1 Mean")
            has_legend_b = True
        ax.set_title(f"B. Safety Ceiling Monitor: {ceil_sp}", fontweight="bold", loc="left")
        ax.set_ylabel("Molecules / cell")
    elif len(spec.objective.targets) > 1:
        tgt1 = spec.objective.targets[1]
        ax.plot(t_h, ref_curves[tgt1.name]["smoothed"], "k--", lw=1.4, label="Reference")
        has_legend_b = True
        if tgt1.name in obs_map:
            vals = obs_map[tgt1.name]
            ax.fill_between(t_h, np.percentile(vals, 5, axis=0), np.percentile(vals, 95, axis=0), color="#2563eb", alpha=0.18)
            ax.plot(t_h, np.mean(vals, axis=0), color="#2563eb", lw=2.2, label="Rank #1 Mean")
        ax.set_title(f"B. Secondary Target: {tgt1.name}", fontweight="bold", loc="left")
        ax.set_ylabel("Molecules / cell")
    elif spec.interface.sensors:
        sens0 = spec.interface.sensors[0]
        s_i = sp_idx[sens0]
        if cl_res is not None:
            vals = cl_res.species[:, :, s_i]
            ax.fill_between(t_h, np.percentile(vals, 5, axis=0), np.percentile(vals, 95, axis=0), color="#0284c7", alpha=0.18)
            ax.plot(t_h, np.mean(vals, axis=0), color="#0284c7", lw=2.2, label=f"Sensor {sens0}")
            has_legend_b = True
        ax.set_title(f"B. Plant Sensor Dynamics: {sens0}", fontweight="bold", loc="left")
        ax.set_ylabel("Molecules / cell")
    else:
        ax.text(0.5, 0.5, "No secondary monitor available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("B. Auxiliary Monitor", fontweight="bold", loc="left")
    if has_legend_b:
        ax.legend(frameon=False, fontsize=8.0, loc="best")
    ax.set_xlabel("Time (hours)")

    # Panel C: Host Ribosome Pool Phi_TL
    ax = axes[1, 0]
    _style_ax(ax)
    has_legend_c = False
    rib_floor_raw = spec.objective.min_free_ribosomes
    rib_floor = float(rib_floor_raw) if rib_floor_raw is not None else None
    if rib_floor is not None and rib_floor > 0.0:
        ax.axhline(rib_floor, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Viability Floor ({rib_floor:.2f})")
        has_legend_c = True
    ol_phi = _interp_to_grid((ol_root.get("host_bus") or {}).get("phi_tl_mean_traj"), ol_t, t_min)
    if ol_phi is not None:
        ax.plot(t_h, ol_phi, color="#64748b", lw=1.6, label="Open-Loop")
        has_legend_c = True
    or_phi = _interp_to_grid(((or_root or {}).get("host_bus") or {}).get("phi_tl_mean_traj"), or_t, t_min)
    if or_phi is not None:
        ax.plot(t_h, or_phi, color="#0d9488", lw=1.6, ls="-.", label="Oracle")
        has_legend_c = True
    if cl_res is not None:
        cl_phi_mean = np.mean(cl_res.phi_tl, axis=0)
        cl_phi_p05 = np.percentile(cl_res.phi_tl, 5, axis=0)
        cl_phi_p95 = np.percentile(cl_res.phi_tl, 95, axis=0)
        ax.fill_between(t_h, np.clip(cl_phi_p05, 0.0, 1.0), np.clip(cl_phi_p95, 0.0, 1.0), color="#16a34a", alpha=0.18, label="Rank #1 p05–p95")
        ax.plot(t_h, cl_phi_mean, color="#16a34a", lw=2.2, label="Rank #1 Mean")
        has_legend_c = True
    ax.set_ylim(0.0, 1.05)
    ax.set_title("C. Host Free Ribosome Pool ($\\Phi_{\\mathrm{TL}}$)", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Free Ribosome Fraction")
    if has_legend_c:
        ax.legend(frameon=False, fontsize=8.0, loc="best")

    # Panel D: Controller Internal Regulator Dynamics (ctrl_quantile_bands or cl_res.ctrl_species)
    ax = axes[1, 1]
    _style_ax(ax)
    palette = ["#7c3aed", "#ea580c", "#0284c7", "#db2777", "#059669"]
    nodes = q_circ.get("nodes") or []
    bom_nodes = (winner.get("bill_of_materials") or {}).get("nodes") or []
    ext_ctrl_bands = ext_audit.get("ctrl_quantile_bands") or {}
    has_legend_d = False

    if nodes:
        for idx, node in enumerate(nodes):
            col = palette[idx % len(palette)]
            nid = str(node.get("id", f"C{idx}"))
            fam = str(node.get("family", "node")).upper()
            part_id = (
                bom_nodes[idx].get("part_id", node.get("part_id", "unmatched"))
                if idx < len(bom_nodes) and isinstance(bom_nodes[idx], dict)
                else node.get("part_id", "unmatched")
            )
            lbl = f"{nid} [{fam}]: {part_id}"

            cb = ext_ctrl_bands.get(nid)
            if isinstance(cb, dict) and cb.get("p05") is not None and cb.get("p95") is not None:
                c_p05 = _interp_to_grid(cb["p05"], ext_t, t_min)
                c_p95 = _interp_to_grid(cb["p95"], ext_t, t_min)
                c_mid = _interp_to_grid(cb.get("mean") if cb.get("mean") is not None else cb.get("p50"), ext_t, t_min)
                if c_p05 is not None and c_p95 is not None:
                    ax.fill_between(t_h, c_p05, c_p95, color=col, alpha=0.15)
                if c_mid is not None:
                    ax.plot(t_h, c_mid, color=col, lw=2.0, label=lbl)
                    has_legend_d = True
            elif cl_res is not None and getattr(cl_res, "ctrl_species", None) is not None and idx < cl_res.ctrl_species.shape[2]:
                vals = cl_res.ctrl_species[:, :, idx]
                ax.fill_between(t_h, np.percentile(vals, 5, axis=0), np.percentile(vals, 95, axis=0), color=col, alpha=0.15)
                ax.plot(t_h, np.mean(vals, axis=0), color=col, lw=2.0, label=lbl)
                has_legend_d = True

        if not has_legend_d:
            ax.text(0.5, 0.5, "Controller trajectories unavailable\n(set --n-cells > 0)", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "Direct Sensor-to-Actuator Wiring\n(0 Intermediate Nodes)", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("D. Controller Regulator Molecules (Extrinsic tRSSA)", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Molecules / cell")
    if has_legend_d:
        ax.legend(frameon=False, fontsize=8.0, loc="best")

    nested_note = " | Intrinsic vs. Extrinsic" if (int_p05 is not None and int_p95 is not None) else ""
    fig.suptitle(
        f"TRISMEGISTUS Stage 5 Verification — {spec.name} "
        f"(±{100.0 * plant_unc:.0f}% plant, ±{100.0 * ctrl_unc:.0f}% ctrl{nested_note})",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_denoising_ablation(
    spec: ProblemSpec,
    oracle: Optional[Dict[str, Any]],
    pareto_payload: Dict[str, Any],
    winner: Dict[str, Any],
    out_path: Path,
) -> None:
    """
    Plots Stage 4 Before vs. After Intrinsic Denoising (theta_nom vs theta_denoised)
    and nested quantized intrinsic (0% unc.) vs. extrinsic (full unc.) bands and std(t).
    """
    t_min = _pick_t_grid(spec, pareto_payload, None, oracle)
    t_h = t_min / 60.0
    tgt0 = spec.objective.targets[0].name

    pre = winner.get("intrinsic_audit_pre") or {}
    post = winner.get("intrinsic_audit_post") or {}
    int_q = winner.get("intrinsic_audit_quantized") or {}
    ext = winner.get("extrinsic_audit_quantized") or {}

    t_pre = pre.get("t_grid_min") or pareto_payload.get("t_grid_min")
    t_post = post.get("t_grid_min") or pareto_payload.get("t_grid_min")
    t_int_q = int_q.get("t_grid_min") or pareto_payload.get("t_grid_min")
    t_ext = ext.get("t_grid_min") or pareto_payload.get("t_grid_min")

    b_pre = (pre.get("quantile_bands") or {}).get(tgt0)
    b_post = (post.get("quantile_bands") or {}).get(tgt0)
    b_int_q = (int_q.get("quantile_bands") or {}).get(tgt0)
    b_ext = (ext.get("quantile_bands") or {}).get(tgt0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: p05..p95 quantile envelopes
    ax = axes[0]
    _style_ax(ax)
    has_legend_a = False
    if isinstance(b_pre, dict) and isinstance(b_post, dict) and all(
        b_pre.get(k) is not None and b_post.get(k) is not None for k in ("p05", "p50", "p95")
    ):
        pre_lo = _interp_to_grid(b_pre["p05"], t_pre, t_min)
        pre_hi = _interp_to_grid(b_pre["p95"], t_pre, t_min)
        pre_md = _interp_to_grid(b_pre["p50"], t_pre, t_min)
        post_lo = _interp_to_grid(b_post["p05"], t_post, t_min)
        post_hi = _interp_to_grid(b_post["p95"], t_post, t_min)
        post_md = _interp_to_grid(b_post["p50"], t_post, t_min)
        if pre_lo is not None and pre_hi is not None:
            ax.fill_between(t_h, pre_lo, pre_hi, color="#f97316", alpha=0.22, label=r"$\theta_{\mathrm{nom}}$ p05–p95 (Pre-Denoise, 0% unc.)")
        if pre_md is not None:
            ax.plot(t_h, pre_md, color="#ea580c", lw=1.8, ls="--", label=r"$\theta_{\mathrm{nom}}$ Median")
            has_legend_a = True
        if post_lo is not None and post_hi is not None:
            ax.fill_between(t_h, post_lo, post_hi, color="#2563eb", alpha=0.26, label=r"$\theta_{\mathrm{denoised}}$ p05–p95 (Post-Denoise, 0% unc.)")
        if post_md is not None:
            ax.plot(t_h, post_md, color="#1d4ed8", lw=2.2, label=r"$\theta_{\mathrm{denoised}}$ Median")
            has_legend_a = True
        ax.set_title(f"A. Stage 4 Intrinsic Envelopes: {tgt0}", fontweight="bold", loc="left")
    elif isinstance(b_ext, dict) and isinstance(b_int_q, dict):
        ext_lo = _interp_to_grid(b_ext.get("p05"), t_ext, t_min)
        ext_hi = _interp_to_grid(b_ext.get("p95"), t_ext, t_min)
        int_lo = _interp_to_grid(b_int_q.get("p05"), t_int_q, t_min)
        int_hi = _interp_to_grid(b_int_q.get("p95"), t_int_q, t_min)
        ext_md = _interp_to_grid(b_ext.get("p50"), t_ext, t_min)
        if ext_lo is not None and ext_hi is not None:
            ax.fill_between(t_h, ext_lo, ext_hi, color="#7c3aed", alpha=0.18, label="Quantized Extrinsic p05–p95 (Full Unc.)")
            has_legend_a = True
        if int_lo is not None and int_hi is not None:
            ax.fill_between(t_h, int_lo, int_hi, color="#0ea5e9", alpha=0.30, label="Quantized Intrinsic p05–p95 (0% Unc.)")
            has_legend_a = True
        if ext_md is not None:
            ax.plot(t_h, ext_md, color="#1d4ed8", lw=2.2, label="Quantized Median (Extrinsic)")
            has_legend_a = True
        ax.set_title(f"A. Intrinsic vs. Extrinsic Envelopes: {tgt0}", fontweight="bold", loc="left")
    elif isinstance(b_ext, dict):
        ext_lo = _interp_to_grid(b_ext.get("p05"), t_ext, t_min)
        ext_hi = _interp_to_grid(b_ext.get("p95"), t_ext, t_min)
        ext_md = _interp_to_grid(b_ext.get("p50"), t_ext, t_min)
        if ext_lo is not None and ext_hi is not None:
            ax.fill_between(t_h, ext_lo, ext_hi, color="#2563eb", alpha=0.24, label="Quantized Extrinsic p05–p95")
            has_legend_a = True
        if ext_md is not None:
            ax.plot(t_h, ext_md, color="#1d4ed8", lw=2.2, label="Quantized Median")
            has_legend_a = True
        ax.set_title(f"A. Ensemble Quantile Envelope: {tgt0}", fontweight="bold", loc="left")
    elif isinstance(b_int_q, dict):
        int_lo = _interp_to_grid(b_int_q.get("p05"), t_int_q, t_min)
        int_hi = _interp_to_grid(b_int_q.get("p95"), t_int_q, t_min)
        int_md = _interp_to_grid(b_int_q.get("p50"), t_int_q, t_min)
        if int_lo is not None and int_hi is not None:
            ax.fill_between(t_h, int_lo, int_hi, color="#0ea5e9", alpha=0.28, label="Quantized Intrinsic p05–p95 (0% Unc.)")
            has_legend_a = True
        if int_md is not None:
            ax.plot(t_h, int_md, color="#0284c7", lw=2.2, label="Quantized Intrinsic Median")
            has_legend_a = True
        ax.set_title(f"A. Intrinsic Quantile Envelope (0% Unc.): {tgt0}", fontweight="bold", loc="left")
    else:
        ax.text(0.5, 0.5, "No quantile bands available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"A. Quantile Envelopes: {tgt0}", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Molecules / cell")
    if has_legend_a:
        ax.legend(frameon=False, fontsize=8.0, loc="best")

    # Panel B: Standard Deviation Profile sigma(t) vs Oracle Plant Floor sigma_plant(t)
    ax = axes[1]
    _style_ax(ax)
    has_legend_b = False
    or_tgt = ((oracle or {}).get("oracle_rssa") or {}).get("targets", {}).get(tgt0)
    if isinstance(or_tgt, dict) and or_tgt.get("obs_std_traj") is not None:
        or_std = _interp_to_grid(or_tgt["obs_std_traj"], oracle.get("t_grid_min") if oracle else None, t_min)
        if or_std is not None:
            ax.fill_between(t_h, 0.0, or_std, color="#0d9488", alpha=0.14)
            ax.plot(t_h, or_std, color="#0d9488", lw=1.8, ls="-.", label=r"Oracle Plant Floor $\sigma_{\mathrm{plant}}(t \mid u^*)$")
            has_legend_b = True

    if isinstance(b_pre, dict) and b_pre.get("std") is not None:
        s_pre = _interp_to_grid(b_pre["std"], t_pre, t_min)
        if s_pre is not None:
            ax.plot(t_h, s_pre, color="#ea580c", lw=2.0, ls="--", label=r"$\sigma_{\mathrm{nom}}(t)$ (Pre-Denoise, 0% unc.)")
            has_legend_b = True
    if isinstance(b_post, dict) and b_post.get("std") is not None:
        s_post = _interp_to_grid(b_post["std"], t_post, t_min)
        if s_post is not None:
            ax.plot(t_h, s_post, color="#2563eb", lw=2.2, label=r"$\sigma_{\mathrm{denoised}}(t)$ (Post-Denoise, 0% unc.)")
            has_legend_b = True
    if isinstance(b_int_q, dict) and b_int_q.get("std") is not None:
        s_int_q = _interp_to_grid(b_int_q["std"], t_int_q, t_min)
        if s_int_q is not None:
            ax.plot(t_h, s_int_q, color="#059669", lw=1.9, ls=(0, (3, 1, 1, 1)), label=r"$\sigma_{\mathrm{quant,int}}(t)$ (DNA, 0% unc.)")
            has_legend_b = True
    if isinstance(b_ext, dict) and b_ext.get("std") is not None:
        s_ext = _interp_to_grid(b_ext["std"], t_ext, t_min)
        if s_ext is not None:
            ax.plot(t_h, s_ext, color="#7c3aed", lw=1.9, ls=":", label=r"$\sigma_{\mathrm{quant+ext}}(t)$ (DNA + Extrinsic Unc.)")
            has_legend_b = True

    if not has_legend_b:
        ax.text(0.5, 0.5, "No noise std profiles available", ha="center", va="center", transform=ax.transAxes)

    dd = winner.get("denoising_deltas") or {}
    delta_txt = ""
    if dd.get("excess_noise_reduction_pct") is not None:
        delta_txt = f" | Excess Noise Δ = {float(dd['excess_noise_reduction_pct']):+.1f}%"
    ax.set_title(f"B. Noise Decomposition vs. Oracle Floor{delta_txt}", fontweight="bold", loc="left")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel(r"Population Std $\sigma(t)$ (molecules / cell)")
    if has_legend_b:
        ax.legend(frameon=False, fontsize=7.9, loc="best")

    rank_lbl = f"Rank #{winner['pareto_rank']}" if winner.get("pareto_rank") is not None else "Unranked"
    nom_note = " | nominal kept" if (dd and winner.get("denoising_accepted") is False) else ""
    fig.suptitle(
        f"TRISMEGISTUS Stage 4 Denoising & Noise Decomposition — {spec.name} ({rank_lbl}{nom_note})",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pareto(
    spec: ProblemSpec,
    oracle: Optional[Dict[str, Any]],
    pareto_payload: Dict[str, Any],
    out_path: Path,
) -> None:
    all_items = pareto_payload.get("all_audited_constructs") or []
    front = pareto_payload.get("pareto_front") or []
    has_oracle_floor = bool(oracle and ((oracle.get("oracle_rssa") or {}).get("targets")))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Tracking MSE vs Noise (colored by Host Burden)
    ax = axes[0]
    _style_ax(ax)
    burdens = [
        float((it.get("final_metrics") or {}).get("burden_mean", (it.get("final_metrics") or {}).get("resource_burden", 0.0)))
        for it in all_items
    ]
    vmin = min(burdens) if burdens else 0.0
    vmax = max(burdens) if burdens and max(burdens) > vmin + 1e-6 else vmin + 0.1

    sc = None
    for item in all_items:
        fm = item.get("final_metrics") or {}
        comp = item.get("node_composition") or {}
        n_p = int(comp.get("protein", 0))
        n_r = int(comp.get("srna", 0))
        is_front = item.get("pareto_rank") is not None
        marker = "^" if (n_p == 0 and n_r == 0) else ("o" if n_p == 0 else ("s" if n_r == 0 else "D"))
        burden = float(fm.get("burden_mean", fm.get("resource_burden", 0.0)))
        track_val = float(fm.get("tracking_mse_norm", 0.0))
        noise_val = float(fm.get("noise_axis", 0.0))
        sc = ax.scatter(
            track_val,
            noise_val,
            s=120 if is_front else 55,
            c=[burden],
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
            marker=marker,
            alpha=0.95 if is_front else 0.45,
            edgecolors="black" if is_front else "none",
            linewidths=1.0,
            zorder=4 if is_front else 2,
        )
        if is_front:
            ax.annotate(
                f"#{item['pareto_rank']} ({n_p}P/{n_r}R)",
                (track_val, noise_val),
                textcoords="offset points", xytext=(7, 5),
                fontsize=8.2, fontweight="bold", color="#1e293b",
            )
    if sc is not None:
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(r"Host Burden $1 - \Phi_{\mathrm{TL}}$", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No audited constructs available", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("A. 4D Pareto Projection: Tracking MSE vs. Noise", fontweight="bold", loc="left")
    ax.set_xlabel("Normalized Tracking MSE (Lower is Better)")
    ax.set_ylabel(
        "Excess Noise vs. Oracle Floor (Lower is Better)"
        if has_oracle_floor
        else "Normalized Output Noise Std (Lower is Better)"
    )

    # Panel B: Unified Risk Score vs Host Burden
    ax = axes[1]
    _style_ax(ax)
    has_rejected = False
    has_direct = False
    for item in all_items:
        fm = item.get("final_metrics") or {}
        comp = item.get("node_composition") or {}
        n_p = int(comp.get("protein", 0))
        n_r = int(comp.get("srna", 0))
        is_front = item.get("pareto_rank") is not None
        accepted = bool(fm.get("cell_failure_accepted", True)) and bool(fm.get("functional_accepted", True))
        if not accepted:
            has_rejected = True
        if n_p == 0 and n_r == 0:
            has_direct = True
        marker = "^" if (n_p == 0 and n_r == 0) else ("o" if n_p == 0 else ("s" if n_r == 0 else "D"))
        color = "#2563eb" if (is_front and accepted) else ("#dc2626" if not accepted else "#94a3b8")
        burden = float(fm.get("burden_mean", fm.get("resource_burden", 0.0)))
        risk_val = float(fm.get("rank_score", fm.get("unified_risk_score", 0.0)))
        ax.scatter(
            burden,
            risk_val,
            s=115 if is_front else 55,
            c=color,
            marker=marker,
            alpha=0.95 if is_front else 0.55,
            edgecolors="black" if is_front else "none",
            linewidths=0.9,
            zorder=4 if is_front else 2,
        )
        if is_front:
            c_val = _fmt_num(fm.get("complexity"), ".1f", default="?")
            ax.annotate(
                f"#{item['pareto_rank']} (C={c_val})",
                (burden, risk_val),
                textcoords="offset points", xytext=(7, 5),
                fontsize=8.2, fontweight="bold", color="#1e3a8a",
            )

    if len(front) > 1:
        f_sorted = sorted(
            front,
            key=lambda x: float((x.get("final_metrics") or {}).get("burden_mean", (x.get("final_metrics") or {}).get("resource_burden", 0.0))),
        )
        ax.plot(
            [float((x.get("final_metrics") or {}).get("burden_mean", (x.get("final_metrics") or {}).get("resource_burden", 0.0))) for x in f_sorted],
            [float((x.get("final_metrics") or {}).get("rank_score", (x.get("final_metrics") or {}).get("unified_risk_score", 0.0))) for x in f_sorted],
            color="#2563eb", linestyle="--", linewidth=1.2, zorder=3,
        )

    ax.scatter([], [], c="#2563eb", marker="o", s=75, edgecolors="black", label="Pareto: sRNA-only")
    ax.scatter([], [], c="#2563eb", marker="s", s=75, edgecolors="black", label="Pareto: Protein-only")
    ax.scatter([], [], c="#2563eb", marker="D", s=75, edgecolors="black", label="Pareto: Hybrid (P+R)")
    ax.scatter([], [], c="#94a3b8", marker="o", s=55, alpha=0.6, label="Dominated")
    if has_direct:
        ax.scatter([], [], c="#2563eb", marker="^", s=75, edgecolors="black", label="Pareto: Direct (0P/0R)")
    if has_rejected:
        ax.scatter([], [], c="#dc2626", marker="o", s=65, alpha=0.85, label="Rejected (Safety Policy)")
    ax.set_title("B. Composite Rank Score vs. Host Ribosome Burden", fontweight="bold", loc="left")
    ax.set_xlabel(r"Mean Host Burden $1 - \Phi_{\mathrm{TL}}$ (Lower is Better)")
    ax.set_ylabel("Rank Score (Lower is Better)")
    ax.legend(frameon=False, fontsize=8.0, loc="best")

    fig.suptitle(f"TRISMEGISTUS Multi-Objective Design Space — {spec.name}", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_circuit_diagram(
    spec: ProblemSpec,
    winner: Dict[str, Any],
    out_path: Path,
) -> None:
    bom = winner.get("bill_of_materials") or {}
    bom_nodes = bom.get("nodes") or []
    bom_edges = bom.get("edges") or []
    q_circ = winner.get("quantized_circuit") or winner.get("continuous_circuit") or {}
    active_acts = spec.active_actuators()
    act_labels = [f"{a.mode}\n({a.reaction or a.target_species})" for a in active_acts]

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.2)
    ax.axis("off")

    coords: Dict[str, Tuple[float, float]] = {}

    # Column 1: Sensors
    sensors = spec.interface.sensors or []
    for i, s_name in enumerate(sensors):
        y = 3.1 + (i - (len(sensors) - 1) / 2.0) * 1.9
        coords[s_name] = (1.45, y)
        box = FancyBboxPatch((0.35, y - 0.42), 2.2, 0.84, boxstyle="round,pad=0.12", fc="#e0f2fe", ec="#0284c7", lw=1.8)
        ax.add_patch(box)
        ax.text(1.45, y, f"SENSOR\n{s_name}", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0c4a6e")

    # Column 2: Controller Regulator Nodes
    nodes = q_circ.get("nodes") or []
    if nodes:
        for i, nd in enumerate(nodes):
            y = 3.1 + (i - (len(nodes) - 1) / 2.0) * 2.1
            nid = str(nd.get("id", f"C{i}"))
            coords[nid] = (5.0, y)
            bom_n = bom_nodes[i] if i < len(bom_nodes) and isinstance(bom_nodes[i], dict) else {}
            fam = str(nd.get("family", "protein")).lower()
            is_srna = fam == "srna"
            fc = "#f3e8ff" if is_srna else "#fef3c7"
            ec = "#7c3aed" if is_srna else "#d97706"
            tc = "#4c1d95" if is_srna else "#78350f"
            box = FancyBboxPatch((3.65, y - 0.58), 2.7, 1.16, boxstyle="round,pad=0.12", fc=fc, ec=ec, lw=2.0)
            ax.add_patch(box)
            part_id = bom_n.get("part_id", nd.get("part_id", "unmatched"))
            tau_s = _fmt_num(nd.get("tau_min"), ".1f")
            amax_s = _fmt_num(nd.get("alpha_max"), ".0f")
            ax.text(
                5.0, y,
                f"{nid} ({fam.upper()})\n{part_id}\n"
                f"$\\tau={tau_s}$m, $\\alpha_{{max}}={amax_s}$",
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc,
            )
    else:
        ax.text(
            5.0, 3.1, "Direct Sensor Wiring\n(0 Intermediate Nodes)",
            ha="center", va="center", fontsize=8.8, color="#475569",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=1.2, ls="--"),
        )

    # Column 3: Actuators
    for a_i, lbl in enumerate(act_labels):
        y = 3.1 + (a_i - (len(act_labels) - 1) / 2.0) * 1.9
        coords[f"act:{a_i}"] = (8.55, y)
        box = FancyBboxPatch((7.4, y - 0.48), 2.3, 0.96, boxstyle="round,pad=0.12", fc="#dcfce7", ec="#16a34a", lw=1.8)
        ax.add_patch(box)
        ax.text(8.55, y, f"ACTUATOR {a_i}\n{lbl}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#14532d")

    # Draw Regulatory Edges
    for idx, ed in enumerate(q_circ.get("edges") or []):
        src = ed.get("source")
        dst = ed.get("target")
        if src not in coords or dst not in coords:
            continue
        x1, y1 = coords[src]
        x2, y2 = coords[dst]
        is_act = ed.get("mode") == "activate"
        color = "#15803d" if is_act else "#dc2626"
        style = "-|>" if is_act else "-["

        if src == dst:
            arrow = FancyArrowPatch(
                (x1 - 0.6, y1 + 0.62), (x1 + 0.6, y1 + 0.62),
                connectionstyle="arc3,rad=-0.75", arrowstyle=style, mutation_scale=13, lw=1.9, color=color,
            )
            xm, ym = x1, y1 + 1.12
        elif abs(x1 - x2) < 0.5:
            side = 1.42 if (idx % 2 == 0) else -1.42
            arrow = FancyArrowPatch(
                (x1 + side * 0.95, y1), (x2 + side * 0.95, y2),
                connectionstyle=f"arc3,rad={0.35 if side > 0 else -0.35}",
                arrowstyle=style, mutation_scale=13, lw=1.9, color=color,
            )
            xm, ym = x1 + side * 1.35, 0.5 * (y1 + y2)
        else:
            dx_sign = 1.0 if x2 > x1 else -1.0
            rad = 0.08 * ((idx % 3) - 1)
            arrow = FancyArrowPatch(
                (x1 + dx_sign * 1.25, y1), (x2 - dx_sign * 1.25, y2),
                connectionstyle=f"arc3,rad={rad}", arrowstyle=style, mutation_scale=14, lw=2.0, color=color,
            )
            xm = 0.5 * (x1 + x2)
            ym = 0.5 * (y1 + y2) + (0.28 if idx % 2 == 0 else -0.30)

        ax.add_patch(arrow)
        bom_e = bom_edges[idx] if idx < len(bom_edges) and isinstance(bom_edges[idx], dict) else {}
        fb_tag = " [FB]" if "fallback" in str(bom_e.get("pairing_status", "")) else ""
        part_e = bom_e.get("part_id", ed.get("part_id", "unmatched"))
        kh_s = _fmt_num(ed.get("k_half"), ".1f")
        hn_s = _fmt_num(ed.get("hill_n"), ".1f")
        ax.text(
            xm, ym,
            f"{part_e}{fb_tag}\n$K_{{1/2}}={kh_s}$, $n={hn_s}$",
            ha="center", va="center", fontsize=7.5, color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.92, lw=0.8),
            zorder=5,
        )

    # Draw Stoichiometric Sequestration Interactions (supports species_a/b and node_a/b)
    for sq in q_circ.get("sequestration") or []:
        sa = sq.get("species_a") or sq.get("node_a")
        sb = sq.get("species_b") or sq.get("node_b")
        if not sa or not sb or sa not in coords or sb not in coords:
            continue
        x1, y1 = coords[sa]
        x2, y2 = coords[sb]
        arrow = FancyArrowPatch(
            (x1 - 1.35, y1), (x2 - 1.35, y2),
            connectionstyle="arc3,rad=-0.45",
            arrowstyle="<->", mutation_scale=13, lw=2.1, linestyle="--", color="#7e22ce",
            zorder=5,
        )
        ax.add_patch(arrow)
        k_seq_s = _fmt_num(sq.get("k_seq"), ".3g")
        ax.text(
            min(x1, x2) - 1.85, 0.5 * (y1 + y2),
            f"SEQUESTRATION\n$k_{{seq}}={k_seq_s}$ molec$^{{-1}}$h$^{{-1}}$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6b21a8",
            bbox=dict(boxstyle="round,pad=0.22", fc="#faf5ff", ec="#7e22ce", alpha=0.95, lw=0.9),
            zorder=6,
        )

    fm = winner.get("final_metrics") or {}
    rank_lbl = f"Rank #{winner['pareto_rank']}" if winner.get("pareto_rank") is not None else "Unranked"
    src_br = winner.get("portfolio") or winner.get("source_branch") or winner.get("source_stage") or "unknown"
    mse_s = _fmt_num(fm.get("tracking_mse_norm"), ".4f")
    phi_s = _fmt_num(fm.get("mean_phi_tl"), ".3f")
    sv_raw = fm.get("safety_viol_fraction")
    sv_s = _fmt_num(100.0 * float(sv_raw) if sv_raw is not None else None, ".1f")
    ax.set_title(
        f"{rank_lbl} Genetic Controller Blueprint ({src_br}) | "
        f"TrackMSE={mse_s}, $\\Phi_{{TL}}={phi_s}$, SafetyViol={sv_s}%",
        fontsize=11.0, fontweight="bold", pad=10,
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
    oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None
    corridors = json.loads(Path(args.corridors).read_text(encoding="utf-8")) if args.corridors else None
    pareto = json.loads(Path(args.pareto).read_text(encoding="utf-8"))

    front = pareto.get("pareto_front") or []
    all_items = pareto.get("all_audited_constructs") or []
    if front:
        winner = front[0]
    elif all_items:
        winner = all_items[0]
    else:
        print("[ERROR] No Pareto-front or audited construct records found in pareto JSON.", file=sys.stderr)
        return 1

    if not spec.objective.targets:
        print("[ERROR] Spec defines no objective targets to plot.", file=sys.stderr)
        return 1

    p1 = outdir / "fig1_closed_loop_dynamics.png"
    p2 = outdir / "fig2_denoising_ablation.png"
    p3 = outdir / "fig3_pareto_tradeoffs.png"
    p4 = outdir / "fig4_circuit_architecture.png"

    plot_dynamics(spec, baseline, oracle, corridors, pareto, winner, int(args.n_cells), p1)
    plot_denoising_ablation(spec, oracle, pareto, winner, p2)
    plot_pareto(spec, oracle, pareto, p3)
    plot_circuit_diagram(spec, winner, p4)

    print(f"Saved publication figures to {outdir}:")
    for p in (p1, p2, p3, p4):
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
