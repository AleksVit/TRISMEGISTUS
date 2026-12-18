#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 5: Part-Quantized Extrinsic Audit & 4D Pareto Analysis.

Consumes candidates from Stage 4 (denoise_controller.py) or Stage 3
(train_supergraph.py), quantizes unlocked parameters onto DNA parts via
PartMatcher, verifies each unique construct under extrinsic tRSSA uncertainty,
extracts the 4D Pareto front:
    (tracking_mse_norm, noise_axis, burden_mean, complexity)
and runs paired Pareto-front audits (intrinsic 0% vs extrinsic pre/post/quant)
so plot_results.py renders directly from JSON without re-simulating.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.closed_loop import ClosedLoopSimulator, normalize_circuit_dict
from lib.metrics import compute_quantile_bands, score_circuit_ensemble
from lib.parts_lib import PartMatcher, PartsCatalog, load_parts_library
from lib.sim_kernels import PlantSimulator, build_reference_trajectories
from lib.spec import ProblemSpec
from lib.supergraph import DEFAULT_ACTIVATE_GAIN, DEFAULT_SRNA_DEG_RATE


# =============================================================================
# 1. ORACLE, METRICS & AUDIT RUNNER
# =============================================================================

def load_oracle_context(
    oracle_payload: Optional[Dict[str, Any]],
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
    use_oracle_target: bool = False,
) -> Tuple[
    Optional[Dict[str, np.ndarray]],
    Optional[Dict[str, np.ndarray]],
    Optional[Dict[str, Any]],
]:
    """Extracts oracle target trajectories y*(t), noise floor sigma_plant(t), and failure baseline."""
    if not oracle_payload:
        return None, None, None

    t_or = np.asarray(oracle_payload.get("t_grid_min", []), dtype=np.float64)
    or_rssa = oracle_payload.get("oracle_rssa") or {}
    or_ode = oracle_payload.get("oracle_ode") or {}
    rssa_t = or_rssa.get("targets") or {}
    ode_t = or_ode.get("targets") or {}

    def _align(arr: List[float]) -> np.ndarray:
        vals = np.asarray(arr, dtype=np.float64)
        if t_or.size == vals.size and t_or.size > 1:
            if t_or.size == t_grid_min.size and np.allclose(t_or, t_grid_min, atol=1e-6):
                return vals
            return np.interp(t_grid_min, t_or, vals)
        if vals.size == t_grid_min.size:
            return vals
        return np.interp(
            np.linspace(0.0, 1.0, len(t_grid_min)),
            np.linspace(0.0, 1.0, max(vals.size, 1)),
            vals,
        )

    oracle_targets: Dict[str, np.ndarray] = {}
    oracle_stds: Dict[str, np.ndarray] = {}
    for tgt in spec.objective.targets:
        name = tgt.name
        if use_oracle_target:
            src = ode_t.get(name) or rssa_t.get(name) or {}
            if "obs_mean_traj" in src:
                oracle_targets[name] = _align(src["obs_mean_traj"])
        if name in rssa_t and "obs_std_traj" in rssa_t[name]:
            oracle_stds[name] = np.maximum(_align(rssa_t[name]["obs_std_traj"]), 0.0)

    n_t = len(spec.objective.targets)
    return (
        oracle_targets if (use_oracle_target and len(oracle_targets) == n_t) else None,
        oracle_stds if len(oracle_stds) == n_t else None,
        or_rssa.get("cell_failure"),
    )


def _compute_ctrl_quantile_bands(
    circuit_dict: Dict[str, Any],
    ctrl_species: Optional[np.ndarray],
) -> Dict[str, Dict[str, List[float]]]:
    nodes = circuit_dict.get("nodes") or []
    if ctrl_species is None or ctrl_species.ndim != 3 or ctrl_species.shape[2] != len(nodes):
        return {}
    bands: Dict[str, Dict[str, List[float]]] = {}
    for i, nd in enumerate(nodes):
        arr = ctrl_species[:, :, i]
        bands[str(nd["id"])] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "p05": np.percentile(arr, 5, axis=0).tolist(),
            "p25": np.percentile(arr, 25, axis=0).tolist(),
            "p50": np.percentile(arr, 50, axis=0).tolist(),
            "p75": np.percentile(arr, 75, axis=0).tolist(),
            "p95": np.percentile(arr, 95, axis=0).tolist(),
        }
    return bands


def _run_audit_bundle(
    cl_sim: ClosedLoopSimulator,
    spec: ProblemSpec,
    n_plant: int,
    circuit_dict: Dict[str, Any],
    t_grid_min: np.ndarray,
    n_cells: int,
    seed: int,
    plant_uncertainty: float,
    ctrl_uncertainty: float,
    use_crn: bool,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    oracle_targets: Optional[Dict[str, np.ndarray]],
    oracle_stds: Optional[Dict[str, np.ndarray]],
    oracle_failure_baseline: Optional[Dict[str, Any]],
    include_ctrl_bands: bool = False,
) -> Dict[str, Any]:
    sim_res = cl_sim.simulate_trssa_ensemble(
        circuit_dict,
        t_grid_min,
        n_cells=n_cells,
        seed=seed,
        plant_uncertainty=plant_uncertainty,
        ctrl_uncertainty=ctrl_uncertainty,
        use_crn=use_crn,
        warmstart_x0=True,
    )
    plant_sp = sim_res.species[:, :, :n_plant]
    scored = score_circuit_ensemble(
        spec=spec,
        t_grid_min=t_grid_min,
        species=plant_sp,
        phi_tx=sim_res.phi_tx,
        phi_tl=sim_res.phi_tl,
        mu_per_h=sim_res.mu_per_h,
        ref_curves=ref_curves,
        oracle_targets=oracle_targets,
        oracle_stds=oracle_stds,
        oracle_failure_baseline=oracle_failure_baseline,
        circuit_dict=circuit_dict,
    )
    q_bands = compute_quantile_bands(
        spec, t_grid_min, plant_sp, sim_res.phi_tx, sim_res.phi_tl, sim_res.mu_per_h
    )
    bundle: Dict[str, Any] = {
        **scored,
        "quantile_bands": q_bands,
        "bound_violations": int(sim_res.metadata.get("bound_violations", 0)),
        "audit_params": {
            "n_cells": int(n_cells),
            "seed": int(seed),
            "plant_uncertainty": float(plant_uncertainty),
            "ctrl_uncertainty": float(ctrl_uncertainty),
            "use_crn": bool(use_crn),
        },
    }
    if include_ctrl_bands:
        bundle["ctrl_quantile_bands"] = _compute_ctrl_quantile_bands(
            circuit_dict, getattr(sim_res, "ctrl_species", None)
        )
    return bundle


def _circuits_equal(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> bool:
    if a is None or b is None:
        return False
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def extract_final_metrics(scored: Dict[str, Any]) -> Dict[str, Any]:
    """Flattens canonical scalar metrics from score_circuit_ensemble()."""
    pv = scored["pareto_vector"]
    cf = scored["cell_failure"]
    rib = scored["ribosome_pool"]
    excess_noise = scored.get("excess_noise_vs_oracle")
    noise_axis = float(pv["noise"])
    tracking_mse = float(scored["tracking_mse_norm"])
    safety_loss = float(scored["safety_loss"])
    failure_penalty = float(cf.get("failure_penalty", 0.0))

    rank_score = (
        tracking_mse
        + 0.35 * noise_axis
        + 10.0 * safety_loss
        + (0.5 * failure_penalty if cf.get("mode") == "cvar" else 0.0)
    )
    return {
        "tracking_mse_norm": tracking_mse,
        "tracking_rel_err": float(scored["tracking_rel_err"]),
        "excess_noise_vs_oracle": float(excess_noise) if excess_noise is not None else None,
        "total_noise_norm": float(scored["total_noise_norm"]),
        "noise_axis": noise_axis,
        "burden_mean": float(scored["burden_mean"]),
        "mean_phi_tl": float(rib["mean_phi_tl"]),
        "min_phi_tl_5th": float(rib["min_phi_tl_5th"]),
        "safety_loss": safety_loss,
        "safety_viol_fraction": float(cf.get("safety_cell_frac", 0.0)),
        "ribosome_viol_fraction": float(cf.get("ribosome_cell_frac", 0.0)),
        "cvar_cell_integral_err": float(cf.get("cvar_cell_integral_err", 0.0)),
        "complexity": float(scored["complexity"]["total"]),
        "complexity_breakdown": scored["complexity"],
        "cell_failure_mode": str(cf["mode"]),
        "cell_failure_accepted": bool(cf["accepted"]),
        "cell_failure_penalty": failure_penalty,
        "cell_failure_tags": list(cf.get("tags", [])),
        "rank_score": float(rank_score),
        "pareto_vector": dict(pv),
    }


def compute_pareto_front(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """4D non-dominated sorting on (tracking_mse_norm, noise_axis, burden_mean, complexity)."""
    if not records:
        return []
    for r in records:
        r.pop("pareto_rank", None)

    accepted = [i for i, r in enumerate(records) if r["final_metrics"].get("cell_failure_accepted", True)]
    pool = accepted if accepted else list(range(len(records)))
    objs = {
        i: (
            float(records[i]["final_metrics"]["tracking_mse_norm"]),
            float(records[i]["final_metrics"]["noise_axis"]),
            float(records[i]["final_metrics"]["burden_mean"]),
            float(records[i]["final_metrics"]["complexity"]),
        )
        for i in pool
    }

    front: List[Dict[str, Any]] = []
    for i in pool:
        oi = objs[i]
        dominated = any(
            j != i
            and all(objs[j][k] <= oi[k] + 1e-12 for k in range(4))
            and any(objs[j][k] < oi[k] - 1e-12 for k in range(4))
            for j in pool
        )
        if not dominated:
            front.append(records[i])

    front.sort(key=lambda r: (
        0 if r["final_metrics"].get("cell_failure_accepted", True) else 1,
        r["final_metrics"]["rank_score"],
        r["final_metrics"]["tracking_mse_norm"],
    ))
    for rank, item in enumerate(front, start=1):
        item["pareto_rank"] = rank
    return front


# =============================================================================
# 2. CANDIDATE LOADING (STAGE 4 / STAGE 3 / EVALUATE)
# =============================================================================

def _format_portfolio(portfolio: Any) -> str:
    if isinstance(portfolio, dict):
        return f"{int(portfolio.get('protein', 0))}P+{int(portfolio.get('srna', 0))}S"
    return str(portfolio) if portfolio else "supergraph"


def _circuit_from_seed_spec(spec: ProblemSpec, parts_lib: Dict[str, Any]) -> Dict[str, Any]:
    """Resolves spec.interface.controller (evaluate mode) against the parts catalog."""
    seed = spec.interface.controller
    if seed is None:
        raise ValueError("interface.controller is required in evaluate mode.")

    raw = {
        "nodes": [
            {
                "id": str(n.id), "family": n.family, "tau_min": n.tau_min,
                "alpha_0": n.alpha_0, "alpha_max": n.alpha_max, "w_tx": n.w_tx, "w_tl": n.w_tl,
                "lock": str(n.lock or "none"), "part_id": n.part_id,
                "tf_family": getattr(n, "tf_family", None), "layer_id": int(getattr(n, "layer_id", 0) or 0),
            }
            for n in seed.nodes
        ],
        "edges": [
            {
                "source": str(e.source), "target": str(e.target), "mode": str(e.mode),
                "k_half": e.k_half, "hill_n": e.hill_n,
                "lock": str(e.lock or "none"), "part_id": e.part_id,
            }
            for e in seed.edges
        ],
        "sequestration": [
            {
                "node_a": str(sa), "node_b": str(sb),
                "k_seq": float(s.k_seq if s.k_seq is not None else 0.05),
                "lock": str(s.lock or "none"),
            }
            for s in seed.sequestration
            if (sa := getattr(s, "node_a", None) or getattr(s, "species_a", None))
            and (sb := getattr(s, "node_b", None) or getattr(s, "species_b", None))
        ],
    }
    resolved = PartsCatalog(parts_lib).resolve_controller_spec(raw)

    for nd in resolved["nodes"]:
        fam = str(nd.get("family") or "protein")
        nd["family"] = fam
        nd["tau_min"] = float(nd["tau_min"] if nd.get("tau_min") is not None else (3.0 if fam == "srna" else 30.0))
        nd["alpha_0"] = float(nd["alpha_0"] if nd.get("alpha_0") is not None else 0.5)
        nd["alpha_max"] = float(nd["alpha_max"] if nd.get("alpha_max") is not None else (200.0 if fam == "srna" else 80.0))
        nd["w_tx"] = float(nd["w_tx"] if nd.get("w_tx") is not None else (0.002 if fam == "srna" else 0.004))
        nd["w_tl"] = float(nd["w_tl"] if nd.get("w_tl") is not None else (0.0 if fam == "srna" else 0.012))
    for ed in resolved["edges"]:
        ed["k_half"] = float(ed["k_half"] if ed.get("k_half") is not None else 50.0)
        ed["hill_n"] = float(ed["hill_n"] if ed.get("hill_n") is not None else 2.0)

    return normalize_circuit_dict(resolved)


def load_candidates(
    denoised_path: Optional[str],
    candidate_paths: List[str],
    spec: ProblemSpec,
    parts_lib: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Loads Stage 4 (--denoised), Stage 3 (--candidates), or direct spec (evaluate mode)."""
    entries: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "activate_gain": None,
        "srna_deg_rate": None,
        "use_oracle_target": None,
        "t_grid_min": None,
        "denoising_active": False,
    }

    sources = ([(denoised_path, True)] if denoised_path else []) + [(p, False) for p in candidate_paths if p]
    for path_str, is_s4 in sources:
        payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
        cfg = payload.get("config") or payload.get("hyperparams") or {}
        for key in ("activate_gain", "srna_deg_rate"):
            if meta[key] is None:
                val = payload.get(key, cfg.get(key))
                if val is not None:
                    meta[key] = float(val)
        if meta["use_oracle_target"] is None:
            uot = payload.get("use_oracle_target", cfg.get("use_oracle_target"))
            if uot is not None:
                meta["use_oracle_target"] = bool(uot)
        if meta["t_grid_min"] is None and payload.get("t_grid_min"):
            meta["t_grid_min"] = payload["t_grid_min"]
        if payload.get("denoising_active") or cfg.get("denoising_active"):
            meta["denoising_active"] = True

        for c in payload.get("candidates", []):
            nom_raw = c.get("theta_nom") or c.get("circuit")
            den_raw = c.get("theta_denoised") or nom_raw
            if den_raw is None:
                continue

            theta_nom = normalize_circuit_dict(nom_raw) if nom_raw is not None else None
            theta_den = normalize_circuit_dict(den_raw)
            has_s4 = bool(is_s4 or c.get("theta_denoised") is not None)
            accepted = bool(c.get("denoising_accepted", False))
            selected = theta_nom if (has_s4 and not accepted and theta_nom is not None) else theta_den

            dd = c.get("denoising_deltas") or {}
            s3 = c.get("stage3_metrics") or c.get("ode_summary") or c.get("metrics") or {}
            pre_loss = next(
                (float(v) for v in (dd.get("val_loss_post"), s3.get("tracking_mse_norm")) if v is not None),
                0.0,
            )

            entries.append({
                "source_stage": "stage4_denoised" if has_s4 else "stage3_supergraph",
                "portfolio": _format_portfolio(c.get("portfolio")),
                "topology_hash": str(c.get("topology_hash", "")),
                "pre_quant_loss": pre_loss,
                "theta_nom": theta_nom,
                "theta_denoised": theta_den,
                "theta_selected": selected,
                "denoising_accepted": accepted,
                "denoising_deltas": c.get("denoising_deltas"),
                "intrinsic_audit_pre": c.get("intrinsic_audit_pre"),
                "intrinsic_audit_post": c.get("intrinsic_audit_post"),
            })

    if not entries and str(spec.interface.design_mode) == "evaluate" and spec.interface.controller is not None:
        fixed = _circuit_from_seed_spec(spec, parts_lib)
        entries.append({
            "source_stage": "user_evaluate",
            "portfolio": "user_evaluate",
            "topology_hash": "user_seed",
            "pre_quant_loss": 0.0,
            "theta_nom": fixed,
            "theta_denoised": fixed,
            "theta_selected": fixed,
            "denoising_accepted": False,
            "denoising_deltas": None,
            "intrinsic_audit_pre": None,
            "intrinsic_audit_post": None,
        })

    return entries, meta


# =============================================================================
# 3. MARKDOWN REPORT
# =============================================================================

def _fmt(val: Any, spec_str: str = ".3f") -> str:
    return format(float(val), spec_str) if val is not None else "n/a"


def render_markdown_report(
    spec: ProblemSpec,
    audit_settings: Dict[str, Any],
    pareto_front: List[Dict[str, Any]],
    parts_lib: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = [
        f"# TRISMEGISTUS Final Design & Wet-Lab BOM — `{spec.name}`",
        "",
        f"- **Mode:** `{audit_settings['design_mode']}` | **Pairing:** `{audit_settings['pairing_mode']}` | **Failure policy:** `{audit_settings['cell_failure_mode']}` | **Track ref:** `{'oracle' if audit_settings.get('use_oracle_target') else 'reference'}`",
        f"- **Extrinsic tRSSA:** `n_cells={audit_settings['n_final_cells']}`, plant `±{100.0 * audit_settings['plant_uncertainty']:.0f}%`, ctrl `±{100.0 * audit_settings['ctrl_uncertainty']:.0f}%`",
        f"- **Gains:** `activate_gain={audit_settings['activate_gain']}`, `srna_deg_rate={audit_settings['srna_deg_rate']}`",
        f"- **Funnel:** `{audit_settings['total_raw_candidates']}` incoming -> `{audit_settings['unique_part_matched_constructs']}` unique DNA -> **`{audit_settings['pareto_front_size']}` Pareto-optimal** (fallbacks: `{audit_settings['pareto_fallback_edges']}`)",
    ]
    if parts_lib and parts_lib.get("library_version"):
        lines.append(f"- **Parts library:** `{parts_lib['library_version']}`")

    lines += [
        "",
        "## 4D Pareto Front",
        "| Rank | Topology | Track MSE | Noise | Denoise Δ | $\\Phi_{\\mathrm{TL}}$ (Burden) | Safety | Compl. | Drift | Status |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    has_no_oracle_noise = False
    for item in pareto_front:
        fm, comp, bom = item["final_metrics"], item["node_composition"], item["bill_of_materials"]
        topo = f"{comp['protein']}P/{comp['srna']}R/{item['n_edges']}E/{item['n_seq']}S"
        if fm["excess_noise_vs_oracle"] is not None:
            noise = f"{fm['excess_noise_vs_oracle']:.3f}"
        else:
            noise = f"{fm['total_noise_norm']:.3f}*"
            has_no_oracle_noise = True
        dd = item.get("denoising_deltas")
        dn = (
            f"{float(dd['excess_noise_reduction_pct']):+.1f}%" + ("" if item.get("denoising_accepted") else " (nom)")
            if (dd and dd.get("excess_noise_reduction_pct") is not None)
            else "n/a"
        )
        tags = list(fm["cell_failure_tags"]) + ([f"{bom['fallback_count']} FALLBACK"] if bom.get("fallback_count") else [])
        status = ("OK" if fm["cell_failure_accepted"] else "REJECTED") + (f" [{', '.join(tags)}]" if tags else "")
        lines.append(
            f"| **#{item['pareto_rank']}** | {topo} | {fm['tracking_mse_norm']:.4f} | {noise} | {dn} | "
            f"{fm['mean_phi_tl']:.3f} ({fm['burden_mean']:.3f}) | {100.0 * fm['safety_viol_fraction']:.1f}% | "
            f"{int(fm['complexity'])} | {bom.get('mean_quantization_drift', 0.0):.3f} | {status} |"
        )

    if has_no_oracle_noise:
        lines += ["", "*\\* Oracle noise floor unavailable — showing normalized total output noise (`total_noise_norm`).*"]
    lines += ["", "## Wet-Lab Bill of Materials & Diagnostics"]
    for item in pareto_front:
        fm, bom = item["final_metrics"], item["bill_of_materials"]
        lines.append(f"### Design #{item['pareto_rank']} (`{item['portfolio']}` | `{item['topology_hash'] or 'n/a'}`)")
        lines.append(
            f"- **Extrinsic (quantized):** MSE=`{fm['tracking_mse_norm']:.4f}`, Noise=`{fm['noise_axis']:.4f}`, "
            f"Burden=`{fm['burden_mean']:.3f}` ($\\Phi_{{\\mathrm{{TL}}}}={fm['mean_phi_tl']:.3f}$, p05=`{fm['min_phi_tl_5th']:.3f}`), "
            f"CVaR=`{fm['cvar_cell_integral_err']:.4f}`"
        )
        if intr_q := item.get("intrinsic_audit_quantized"):
            lines.append(
                f"- **Nested Band (quantized, 0% unc. vs extrinsic):** "
                f"Noise `{_fmt(intr_q['pareto_vector']['noise'])}` -> `{fm['noise_axis']:.3f}`, "
                f"MSE `{_fmt(intr_q['tracking_mse_norm'], '.4f')}` -> `{fm['tracking_mse_norm']:.4f}`"
            )
        if (pre_ex := item.get("extrinsic_audit_pre_denoise")) and (post_ex := item.get("extrinsic_audit_post_denoise")):
            lines.append(
                f"- **Extrinsic Paired (`pre` -> `post` -> `quant`):** "
                f"MSE `{pre_ex['tracking_mse_norm']:.4f}` -> `{post_ex['tracking_mse_norm']:.4f}` -> `{fm['tracking_mse_norm']:.4f}`, "
                f"Noise `{pre_ex['pareto_vector']['noise']:.3f}` -> `{post_ex['pareto_vector']['noise']:.3f}` -> `{fm['noise_axis']:.3f}`"
            )
        if dd := item.get("denoising_deltas"):
            lines.append(
                f"- **Stage 4 Intrinsic:** excess_noise `{_fmt(dd.get('excess_noise_pre'))}` -> `{_fmt(dd.get('excess_noise_post'))}` "
                f"(`{_fmt(dd.get('excess_noise_reduction_pct'), '+.1f')}%`), anchor_mse=`{_fmt(dd.get('anchor_mse_post'), '.4f')}`, accepted=`{item['denoising_accepted']}`"
            )
        for nb in bom.get("nodes", []):
            lines.append(
                f"- Node `{nb['node_id']}` ({nb['family']}): **{nb['part_id']}** ({nb['part_name']}) — "
                f"$\\tau={nb['matched_tau_min']}$ min, $\\alpha_{{\\max}}={nb['matched_alpha_max']}$ [{nb.get('source_db', 'Curated')}]"
            )
        for eb in bom.get("edges", []):
            st = str(eb.get("pairing_status", ""))
            badge = f" **[{eb.get('pairing_note') or 'FALLBACK'}]**" if "fallback" in st else (f" *({st})*" if st else "")
            lines.append(
                f"- Edge `{eb['edge']}`: **{eb['part_id']}** ({eb['part_name']}){badge} — "
                f"$K_{{1/2}}={eb['matched_k_half']}$, $n={eb['matched_hill_n']}$ [{eb.get('source_db', 'Curated')}]"
            )
        for sb in bom.get("sequestration", []):
            lines.append(f"- Seq `{sb['pair']}`: $k_{{\\mathrm{{seq}}}}={sb['k_seq']}$ molec$^{{-1}}$ h$^{{-1}}$")
        for t_name, td in ((item.get("extrinsic_audit_quantized") or {}).get("targets") or {}).items():
            cf_t = td.get("cell_features") or {}
            jit = f", jitter={float(cf_t['peak_time_jitter_std_min']):.1f}m" if cf_t.get("peak_time_jitter_std_min") is not None else ""
            lines.append(
                f"- Target `{t_name}`: rel_err=`{float(td['mean_rel_error']):.3f}`, "
                f"non_resp=`{100.0 * float(cf_t.get('non_responder_frac', 0.0)):.1f}%`, "
                f"stuck_hi=`{100.0 * float(cf_t.get('stuck_high_frac', 0.0)):.1f}%`, "
                f"bimodal=`{cf_t.get('bimodal_flag', False)}` (BC={float(cf_t.get('bimodality_coeff', 0.0)):.3f}){jit}"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# =============================================================================
# 4. CLI & MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5: Part-quantized extrinsic tRSSA audit & 4D Pareto front.")
    p.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    p.add_argument("--oracle", default=None, help="Path to oracle_profile.json.")
    p.add_argument("--parts", required=True, help="Path to base igem_parts_library.json.")
    p.add_argument("--extra-parts", nargs="*", default=[], help="Optional custom parts overlay JSON/YAML.")
    p.add_argument("--denoised", default=None, help="Stage 4 denoised_candidates.json.")
    p.add_argument("--candidates", nargs="*", default=[], help="Optional Stage 3 candidates JSON(s).")
    p.add_argument("--pairing-mode", choices=["strict", "prefer", "free", "off"], default=None)
    p.add_argument("--n-final-cells", type=int, default=64)
    p.add_argument("--plant-uncertainty", type=float, default=None)
    p.add_argument("--ctrl-uncertainty", type=float, default=None)
    p.add_argument("--activate-gain", type=float, default=None)
    p.add_argument("--srna-deg-rate", type=float, default=None)
    p.add_argument("--use-oracle-target", dest="use_oracle_target", action="store_true", default=None)
    p.add_argument("--no-use-oracle-target", dest="use_oracle_target", action="store_false")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-json", default="pareto_front_circuits.json")
    p.add_argument("--out-report", default="pareto_tradeoff_report.md")
    return p.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None

    extra_paths = list(dict.fromkeys(
        str(p) for p in list(getattr(spec.interface.library, "extra_parts_lib", None) or []) + list(args.extra_parts or []) if p
    ))
    parts_lib = load_parts_library(args.parts, extra_paths=extra_paths)

    raw_entries, meta = load_candidates(args.denoised, list(args.candidates), spec, parts_lib)
    if not raw_entries:
        print("[ERROR] No candidates provided via --denoised or --candidates.", file=sys.stderr)
        return 1

    act_gain = float(args.activate_gain if args.activate_gain is not None else (meta["activate_gain"] if meta["activate_gain"] is not None else DEFAULT_ACTIVATE_GAIN))
    srna_deg = float(args.srna_deg_rate if args.srna_deg_rate is not None else (meta["srna_deg_rate"] if meta["srna_deg_rate"] is not None else DEFAULT_SRNA_DEG_RATE))
    spec_ctrl_unc = getattr(spec.interface.library, "ctrl_param_uncertainty", None)
    ctrl_unc = float(args.ctrl_uncertainty if args.ctrl_uncertainty is not None else (spec_ctrl_unc if spec_ctrl_unc is not None else 0.0))
    spec_plant_unc = getattr(spec, "plant_param_uncertainty", None)
    plant_unc = float(args.plant_uncertainty if args.plant_uncertainty is not None else (spec_plant_unc if spec_plant_unc is not None else 0.20))
    n_final_cells = int(args.n_final_cells)

    if meta["t_grid_min"] is not None:
        t_grid_min = np.asarray(meta["t_grid_min"], dtype=np.float64)
    elif oracle_payload and oracle_payload.get("t_grid_min"):
        t_grid_min = np.asarray(oracle_payload["t_grid_min"], dtype=np.float64)
    else:
        t_grid_min = np.linspace(0.0, float(spec.objective.t_horizon_min), 144)

    ref_curves = build_reference_trajectories(spec, t_grid_min)
    raw_oracle_targets, oracle_stds, oracle_failure_baseline = load_oracle_context(
        oracle_payload, spec, t_grid_min, use_oracle_target=True
    )
    if args.use_oracle_target is not None:
        use_oracle_target = bool(args.use_oracle_target)
    elif meta["use_oracle_target"] is not None:
        use_oracle_target = bool(meta["use_oracle_target"])
    else:
        # Infer from legacy Stage 4 intrinsic_audit_pre.track_ref_traj if available
        inferred = False
        if raw_oracle_targets:
            pre_tgts = ((raw_entries[0].get("intrinsic_audit_pre") or {}).get("targets")) or {}
            for tgt in spec.objective.targets:
                tr = (pre_tgts.get(tgt.name) or {}).get("track_ref_traj")
                if tr is not None and tgt.name in raw_oracle_targets:
                    tr_arr = np.asarray(tr, dtype=np.float64)
                    or_arr = raw_oracle_targets[tgt.name]
                    if len(tr_arr) == len(or_arr) and np.allclose(tr_arr, or_arr, rtol=1e-3, atol=1e-3):
                        inferred = True
                    break
        use_oracle_target = inferred
    oracle_targets = raw_oracle_targets if use_oracle_target else None

    pairing_req = args.pairing_mode or str(getattr(spec.interface.library, "pairing_mode", "prefer"))
    matcher = PartMatcher(
        parts_lib,
        pairing_mode=pairing_req,
        pin_parts=dict(getattr(spec.interface.library, "pin_parts", None) or {}),
        exclude_parts=list(getattr(spec.interface.library, "exclude_parts", None) or []),
    )

    unique_constructs: Dict[str, Dict[str, Any]] = {}
    n_bounds = spec.interface.library.hill_n_bounds
    for entry in raw_entries:
        q_circ, bom, sig = matcher.quantize_circuit_dict(entry["theta_selected"], n_bounds)
        if sig not in unique_constructs or entry["pre_quant_loss"] < unique_constructs[sig]["pre_quant_loss"]:
            unique_constructs[sig] = {**entry, "quantized_circuit": normalize_circuit_dict(q_circ), "bom": bom}

    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(spec, plant_sim, activate_gain=act_gain, srna_deg_rate=srna_deg)

    audited_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(unique_constructs.values()):
        q_circ = item["quantized_circuit"]
        audit_seed = int(args.seed) + idx * 97
        ext_quant = _run_audit_bundle(
            cl_sim, spec, plant_sim.n_species, q_circ, t_grid_min,
            n_cells=n_final_cells, seed=audit_seed,
            plant_uncertainty=plant_unc, ctrl_uncertainty=ctrl_unc, use_crn=True,
            ref_curves=ref_curves, oracle_targets=oracle_targets,
            oracle_stds=oracle_stds, oracle_failure_baseline=oracle_failure_baseline,
            include_ctrl_bands=True,
        )
        audited_records.append({
            "source_stage": item["source_stage"],
            "portfolio": item["portfolio"],
            "topology_hash": item["topology_hash"],
            "pre_quant_loss": item["pre_quant_loss"],
            "node_composition": {
                "srna": sum(1 for n in q_circ["nodes"] if n["family"] == "srna"),
                "protein": sum(1 for n in q_circ["nodes"] if n["family"] == "protein"),
            },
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
            "intrinsic_audit_quantized": None,
            "extrinsic_audit_pre_denoise": None,
            "extrinsic_audit_post_denoise": None,
            "extrinsic_audit_quantized": ext_quant,
            "final_metrics": extract_final_metrics(ext_quant),
        })

    pareto_front = compute_pareto_front(audited_records)

    # Extra paired runs ONLY for Pareto-front constructs (CRN on shared audit_seed)
    for item in pareto_front:
        audit_seed = int(item["extrinsic_audit_quantized"]["audit_params"]["seed"])
        item["intrinsic_audit_quantized"] = _run_audit_bundle(
            cl_sim, spec, plant_sim.n_species, item["quantized_circuit"], t_grid_min,
            n_cells=n_final_cells, seed=audit_seed,
            plant_uncertainty=0.0, ctrl_uncertainty=0.0, use_crn=True,
            ref_curves=ref_curves, oracle_targets=oracle_targets,
            oracle_stds=oracle_stds, oracle_failure_baseline=oracle_failure_baseline,
            include_ctrl_bands=True,
        )

        theta_nom = item["theta_nom"]
        theta_den = item["theta_denoised"]
        pre_bundle: Optional[Dict[str, Any]] = None
        post_bundle: Optional[Dict[str, Any]] = None
        if theta_nom is not None:
            pre_bundle = _run_audit_bundle(
                cl_sim, spec, plant_sim.n_species, theta_nom, t_grid_min,
                n_cells=n_final_cells, seed=audit_seed,
                plant_uncertainty=plant_unc, ctrl_uncertainty=ctrl_unc, use_crn=True,
                ref_curves=ref_curves, oracle_targets=oracle_targets,
                oracle_stds=oracle_stds, oracle_failure_baseline=oracle_failure_baseline,
            )
        if theta_den is not None:
            if pre_bundle is not None and _circuits_equal(theta_nom, theta_den):
                post_bundle = dict(pre_bundle)
            else:
                post_bundle = _run_audit_bundle(
                    cl_sim, spec, plant_sim.n_species, theta_den, t_grid_min,
                    n_cells=n_final_cells, seed=audit_seed,
                    plant_uncertainty=plant_unc, ctrl_uncertainty=ctrl_unc, use_crn=True,
                    ref_curves=ref_curves, oracle_targets=oracle_targets,
                    oracle_stds=oracle_stds, oracle_failure_baseline=oracle_failure_baseline,
                )
        item["extrinsic_audit_pre_denoise"] = pre_bundle
        item["extrinsic_audit_post_denoise"] = post_bundle

    total_fallbacks = sum(int(r["bill_of_materials"].get("fallback_count", 0)) for r in pareto_front)
    audit_settings = {
        "design_mode": str(spec.interface.design_mode),
        "pairing_mode": str(getattr(matcher, "pairing_mode", pairing_req)),
        "cell_failure_mode": str(spec.objective.cell_failure_mode),
        "extra_parts": extra_paths,
        "n_final_cells": n_final_cells,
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
        "stage": "stage5_pareto_audit",
        "system_name": spec.name,
        "t_grid_min": t_grid_min.tolist(),
        "audit_settings": audit_settings,
        "pareto_front": pareto_front,
        "all_audited_constructs": audited_records,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    report_md = render_markdown_report(spec, audit_settings, pareto_front, parts_lib)
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(report_md, encoding="utf-8")

    print(
        f"=== TRISMEGISTUS Stage 5 Done [{audit_settings['design_mode']} | pairing={audit_settings['pairing_mode']}] | "
        f"{len(audited_records)} unique -> {len(pareto_front)} Pareto ({audit_settings['elapsed_sec']}s) ==="
    )
    for item in pareto_front:
        fm, c = item["final_metrics"], item["node_composition"]
        print(
            f"  #{item['pareto_rank']} [{item['portfolio']}] ({c['protein']}P/{c['srna']}R/{item['n_edges']}E/{item['n_seq']}S) | "
            f"MSE={fm['tracking_mse_norm']:.4f}, Noise={fm['noise_axis']:.3f}, "
            f"Phi_TL={fm['mean_phi_tl']:.3f}, Safety={100.0 * fm['safety_viol_fraction']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
