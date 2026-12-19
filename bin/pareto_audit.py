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
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.closed_loop import ClosedLoopSimulator, normalize_circuit_dict
from lib.metrics import compute_quantile_bands, score_circuit_ensemble
from lib.parts_lib import (
    LibraryBounds,
    PartMatcher,
    PartsCatalog,
    derive_library_bounds,
    load_parts_library,
)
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
    targets = scored.get("targets") or {}
    fallback_nr_max = max(
        (
            float((td.get("cell_features") or {}).get("non_responder_frac", 0.0))
            for td in targets.values()
            if (td.get("cell_features") or {}).get("is_dynamic_target", False)
        ),
        default=0.0,
    )
    fallback_sh_max = max(
        (
            float((td.get("cell_features") or {}).get("stuck_high_frac", 0.0))
            for td in targets.values()
            if (td.get("cell_features") or {}).get("is_returning_target", False)
        ),
        default=0.0,
    )
    non_resp_max = float(cf.get("non_responder_max_frac", fallback_nr_max))
    stuck_high_max = float(cf.get("stuck_high_max_frac", fallback_sh_max))
    swing_deficit_mean = float(cf.get("swing_deficit_mean", 0.0))
    flatline_penalty = float(cf.get("flatline_penalty", 0.0))
    functional_accepted = bool(
        cf["functional_accepted"]
        if "functional_accepted" in cf
        else (non_resp_max < 0.50 and stuck_high_max < 0.50)
    )

    rank_score = (
        tracking_mse
        + 0.35 * noise_axis
        + 10.0 * safety_loss
        + (0.5 * failure_penalty if cf.get("mode") == "cvar" else 0.0)
        + (1.0 * flatline_penalty if cf.get("mode") != "cvar" else 0.0)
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
        "safety_any_viol_fraction": float(
            cf.get(
                "safety_any_cell_frac",
                max(float(cf.get("safety_cell_frac", 0.0)), float(cf.get("ribosome_cell_frac", 0.0))),
            )
        ),
        "cvar_cell_integral_err": float(cf.get("cvar_cell_integral_err", 0.0)),
        "complexity": float(scored["complexity"]["total"]),
        "complexity_breakdown": scored["complexity"],
        "cell_failure_mode": str(cf["mode"]),
        "cell_failure_accepted": bool(cf["accepted"]),
        "functional_accepted": functional_accepted,
        "cell_failure_penalty": failure_penalty,
        "flatline_penalty": flatline_penalty,
        "non_responder_max_frac": non_resp_max,
        "stuck_high_max_frac": stuck_high_max,
        "swing_deficit_mean": swing_deficit_mean,
        "cell_failure_tags": list(cf.get("tags", [])),
        "rank_score": float(rank_score),
        "pareto_vector": dict(pv),
    }


def _cell_failure(rec: Dict[str, Any]) -> Dict[str, Any]:
    ext = rec.get("extrinsic_audit_quantized") or {}
    cf = ext.get("cell_failure")
    return cf if isinstance(cf, dict) else {}


def _non_responder_max(rec: Dict[str, Any]) -> float:
    fm = rec.get("final_metrics") or {}
    if "non_responder_max_frac" in fm:
        return float(fm["non_responder_max_frac"])
    cf = _cell_failure(rec)
    if "non_responder_max_frac" in cf:
        return float(cf["non_responder_max_frac"])
    targets = (rec.get("extrinsic_audit_quantized") or {}).get("targets") or {}
    return max(
        (
            float((td.get("cell_features") or {}).get("non_responder_frac", 0.0))
            for td in targets.values()
            if (td.get("cell_features") or {}).get("is_dynamic_target", False)
        ),
        default=0.0,
    )


def _stuck_high_max(rec: Dict[str, Any]) -> float:
    fm = rec.get("final_metrics") or {}
    if "stuck_high_max_frac" in fm:
        return float(fm["stuck_high_max_frac"])
    cf = _cell_failure(rec)
    if "stuck_high_max_frac" in cf:
        return float(cf["stuck_high_max_frac"])
    targets = (rec.get("extrinsic_audit_quantized") or {}).get("targets") or {}
    return max(
        (
            float((td.get("cell_features") or {}).get("stuck_high_frac", 0.0))
            for td in targets.values()
            if (td.get("cell_features") or {}).get("is_returning_target", False)
        ),
        default=0.0,
    )


def _is_functional_pass(rec: Dict[str, Any]) -> bool:
    fm = rec.get("final_metrics") or {}
    tags = fm.get("cell_failure_tags") or _cell_failure(rec).get("tags") or []
    if any(str(t).startswith("flatline:") for t in tags):
        return False
    if "functional_accepted" in fm:
        return bool(fm["functional_accepted"])
    cf = _cell_failure(rec)
    if "functional_accepted" in cf:
        return bool(cf["functional_accepted"])
    return _non_responder_max(rec) < 0.50 and _stuck_high_max(rec) < 0.50


def compute_pareto_front(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """4D non-dominated sorting on (tracking_mse_norm, noise_axis, burden_mean, complexity)."""
    if not records:
        return []
    for r in records:
        r["pareto_rank"] = None
        r["selection_status"] = None

    func_ok = [_is_functional_pass(r) for r in records]
    safe_ok = [bool(r["final_metrics"].get("cell_failure_accepted", True)) for r in records]

    live_and_safe = [i for i in range(len(records)) if func_ok[i] and safe_ok[i]]
    live_only = [i for i in range(len(records)) if func_ok[i]]

    if live_and_safe:
        pool = live_and_safe
    elif live_only:
        pool = live_only
        print(
            "[WARN] No candidates passed both functional responsiveness and safety; "
            "selecting Pareto front from live candidates with safety violations.",
            file=sys.stderr,
        )
    else:
        pool = list(range(len(records)))
        print(
            "[WARN] All candidates failed functional responsiveness (flatline/non-responder)!",
            file=sys.stderr,
        )

    pool_set = set(pool)
    for i, r in enumerate(records):
        if i not in pool_set:
            r["selection_status"] = "rejected_dead" if not func_ok[i] else "rejected_safety"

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
        else:
            records[i]["selection_status"] = "dominated"

    front.sort(key=lambda r: (
        0 if _is_functional_pass(r) else 1,
        0 if r["final_metrics"].get("cell_failure_accepted", True) else 1,
        r["final_metrics"]["rank_score"],
        r["final_metrics"]["tracking_mse_norm"],
    ))
    for rank, item in enumerate(front, start=1):
        item["pareto_rank"] = rank
        item["selection_status"] = "pareto_front"
    return front


# =============================================================================
# 2. LIBRARY DIAGNOSTICS, HILL_N PRESERVATION & CANDIDATE LOADING
# =============================================================================

def _dedup_strs(items: Iterable[Any]) -> List[str]:
    return list(dict.fromkeys(str(x).strip() for x in items if x is not None and str(x).strip()))


def _extract_sensor_names(spec: ProblemSpec) -> List[str]:
    raw_sensors = getattr(spec.interface, "sensors", None) or []
    names: List[str] = []
    for s in raw_sensors:
        if isinstance(s, str):
            val = s
        else:
            val = getattr(s, "species", None) or getattr(s, "name", None) or getattr(s, "id", "")
        if val:
            names.append(str(val))
    return _dedup_strs(names)


def _range_mid(bounds: Optional[Tuple[float, float]], fallback: float, log_scale: bool = False) -> float:
    if not bounds:
        return float(fallback)
    lo, hi = float(bounds[0]), float(bounds[1])
    if log_scale and lo > 0.0 and hi > 0.0:
        return float(math.sqrt(lo * hi))
    return float(0.5 * (lo + hi))


def _build_catalog_hill_n_map(parts_lib: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in (
        "tf_promoter_interfaces",
        "srna_target_interfaces",
        "regulatory_interfaces",
        "sensor_interfaces",
    ):
        for p in parts_lib.get(key) or []:
            pid = p.get("part_id")
            hn = p.get("hill_n")
            if pid is not None and hn is not None:
                out[str(pid)] = float(hn)
    return out


def _preserve_catalog_hill_n_and_flags(
    q_circ: Dict[str, Any],
    bom: Dict[str, Any],
    cont_circ: Dict[str, Any],
    catalog_hill_n: Dict[str, float],
    lib_bounds: LibraryBounds,
    spec_n_bounds: Optional[Tuple[float, float]],
    clip_hill_n: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Prevents silent np.clip overwrite of real DNA part hill_n values (unless
    clip_hill_n=True) and populates out-of-range diagnostics for edges/seq.
    """
    q_nodes = q_circ.get("nodes") or []
    q_edges = q_circ.get("edges") or []
    q_seq = q_circ.get("sequestration") or []
    cont_edges = cont_circ.get("edges") or []
    bom_edges = bom.get("edges") or []
    bom_seq = bom.get("sequestration") or []

    node_fam = {str(n["id"]): str(n.get("family") or "protein") for n in q_nodes}
    node_tf = {str(n["id"]): n.get("tf_family") for n in q_nodes}

    edge_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]] = []
    if len(q_edges) == len(bom_edges):
        for i, (ed, eb) in enumerate(zip(q_edges, bom_edges)):
            ce = cont_edges[i] if i < len(cont_edges) else None
            edge_pairs.append((ed, eb, ce))
    else:
        for ed in q_edges:
            lbl_arrow = f"{ed.get('source')}->{ed.get('target')}"
            lbl_mode = f"{ed.get('source')} --({ed.get('mode')})--> {ed.get('target')}"
            matched_eb = next(
                (eb for eb in bom_edges if str(eb.get("edge", "")) in (lbl_arrow, lbl_mode)),
                None,
            )
            matched_ce = next(
                (
                    ce for ce in cont_edges
                    if ce.get("source") == ed.get("source")
                    and ce.get("target") == ed.get("target")
                    and ce.get("mode") == ed.get("mode")
                ),
                None,
            )
            if matched_eb is not None:
                edge_pairs.append((ed, matched_eb, matched_ce))

    spec_n_lo = float(spec_n_bounds[0]) if spec_n_bounds is not None else None
    spec_n_hi = float(spec_n_bounds[1]) if spec_n_bounds is not None else None

    oor_edges = 0
    for ed, eb, ce in edge_pairs:
        status = str(eb.get("pairing_status", ""))
        is_locked_custom = (status == "locked_custom") or (ed.get("lock") == "all")
        pid = eb.get("part_id") or ed.get("part_id")

        if (
            not clip_hill_n
            and not is_locked_custom
            and pid is not None
            and str(pid) in catalog_hill_n
        ):
            cat_n = catalog_hill_n[str(pid)]
            cur_n = float(ed["hill_n"])
            if abs(cur_n - cat_n) > 1e-12:
                eb["clipped_hill_n"] = cur_n
                eb["catalog_hill_n"] = cat_n
                eb["hill_n_unclipped"] = True
                ed["hill_n"] = cat_n
                eb["matched_hill_n"] = cat_n

        eff_n = float(ed["hill_n"])
        if not is_locked_custom and spec_n_lo is not None and spec_n_hi is not None:
            n_oor = (eff_n < spec_n_lo - 1e-9) or (eff_n > spec_n_hi + 1e-9)
            eb["out_of_range_hill_n"] = bool(n_oor)
        else:
            eb.setdefault("out_of_range_hill_n", False)

        # Populate out_of_range_k_half if PartMatcher did not already set it
        if "out_of_range_k_half" not in eb and not is_locked_custom:
            src = str(ed.get("source", ""))
            src_fam = node_fam.get(src, "sensor")
            src_tf = node_tf.get(src)
            pool_bounds: Optional[Tuple[float, float]] = None
            if src_fam == "sensor":
                pool_bounds = (lib_bounds.sensor_k_bounds_by_name or {}).get(src)
            elif (
                src_fam == "protein"
                and lib_bounds.pairing_mode == "strict"
                and src_tf
                and src_tf in (lib_bounds.tf_k_bounds or {})
            ):
                pool_bounds = lib_bounds.tf_k_bounds[src_tf]
            else:
                pool_bounds = (lib_bounds.interface_k_bounds or {}).get(src_fam)

            cont_k_raw = eb.get("cont_k_half", eb.get("target_k_half"))
            if cont_k_raw is None and ce is not None:
                cont_k_raw = ce.get("k_half")
            if pool_bounds is not None and cont_k_raw is not None:
                cont_k = float(cont_k_raw)
                k_lo, k_hi = float(pool_bounds[0]), float(pool_bounds[1])
                eb.setdefault("k_half_pool_min", k_lo)
                eb.setdefault("k_half_ratio", round(float(ed["k_half"]) / max(cont_k, 1e-6), 2))
                eb["out_of_range_k_half"] = bool(cont_k < k_lo - 1e-9 or cont_k > k_hi + 1e-9)
            else:
                eb["out_of_range_k_half"] = False

        if eb.get("out_of_range_k_half") or eb.get("out_of_range_hill_n"):
            oor_edges += 1

    # Check sequestration bounds
    oor_seq = 0
    k_seq_bounds = lib_bounds.k_seq_bounds
    if k_seq_bounds is not None and len(q_seq) == len(bom_seq):
        sq_lo, sq_hi = float(k_seq_bounds[0]), float(k_seq_bounds[1])
        for sq, sb in zip(q_seq, bom_seq):
            is_locked = sq.get("lock") == "all" or str(sb.get("pairing_status", "")) == "locked_custom"
            ks = float(sq.get("k_seq", sb.get("k_seq", 0.0)))
            sq_oor = (not is_locked) and (ks < sq_lo - 1e-9 or ks > sq_hi + 1e-9)
            sb["out_of_range_k_seq"] = bool(sq_oor)
            if sq_oor:
                oor_seq += 1

    if "fallback_count" not in bom:
        bom["fallback_count"] = sum(
            1 for eb in bom_edges if "fallback" in str(eb.get("pairing_status", ""))
        )
    bom["out_of_range_edge_count"] = int(oor_edges)
    bom["out_of_range_seq_count"] = int(oor_seq)
    return normalize_circuit_dict(q_circ), bom


def _format_portfolio(portfolio: Any) -> str:
    if isinstance(portfolio, dict):
        return f"{int(portfolio.get('protein', 0))}P+{int(portfolio.get('srna', 0))}S"
    return str(portfolio) if portfolio else "supergraph"


def _circuit_from_seed_spec(
    spec: ProblemSpec,
    parts_lib: Dict[str, Any],
    lib_bounds: Optional[LibraryBounds] = None,
) -> Dict[str, Any]:
    """Resolves spec.interface.controller (evaluate mode) against the parts catalog."""
    seed = spec.interface.controller
    if seed is None:
        raise ValueError("interface.controller is required in evaluate mode.")

    default_k_seq = _range_mid(lib_bounds.k_seq_bounds if lib_bounds else None, 0.05, log_scale=True)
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
                "k_seq": float(s.k_seq if s.k_seq is not None else default_k_seq),
                "lock": str(s.lock or "none"),
                **(
                    {"part_id": s.part_id}
                    if getattr(s, "part_id", None) is not None
                    else {}
                ),
            }
            for s in seed.sequestration
            if (sa := getattr(s, "node_a", None) or getattr(s, "species_a", None))
            and (sb := getattr(s, "node_b", None) or getattr(s, "species_b", None))
        ],
    }
    resolved = PartsCatalog(parts_lib).resolve_controller_spec(raw)

    fam_bounds = (lib_bounds.family_bounds if lib_bounds else {}) or {}
    fam_load = (lib_bounds.family_host_load if lib_bounds else {}) or {}
    iface_k = (lib_bounds.interface_k_bounds if lib_bounds else {}) or {}
    iface_n = (lib_bounds.interface_n_bounds if lib_bounds else {}) or {}
    node_fam: Dict[str, str] = {}

    for nd in resolved["nodes"]:
        fam = str(nd.get("family") or "protein")
        nd["family"] = fam
        node_fam[str(nd["id"])] = fam
        fb = fam_bounds.get(fam) or {}
        load_pair = fam_load.get(fam)
        fb_wtx = float(load_pair[0]) if load_pair else (0.002 if fam == "srna" else 0.004)
        fb_wtl = float(load_pair[1]) if load_pair else (0.0 if fam == "srna" else 0.012)
        nd["tau_min"] = float(
            nd["tau_min"] if nd.get("tau_min") is not None else _range_mid(fb.get("tau_min"), 3.0 if fam == "srna" else 30.0, log_scale=True)
        )
        nd["alpha_0"] = float(
            nd["alpha_0"] if nd.get("alpha_0") is not None else _range_mid(fb.get("alpha_0"), 0.5, log_scale=False)
        )
        nd["alpha_max"] = float(
            nd["alpha_max"] if nd.get("alpha_max") is not None else _range_mid(fb.get("alpha_max"), 200.0 if fam == "srna" else 80.0, log_scale=True)
        )
        nd["w_tx"] = float(nd["w_tx"] if nd.get("w_tx") is not None else fb_wtx)
        nd["w_tl"] = float(nd["w_tl"] if nd.get("w_tl") is not None else fb_wtl)

    for ed in resolved["edges"]:
        sfam = node_fam.get(str(ed.get("source", "")), "sensor")
        ed["k_half"] = float(
            ed["k_half"] if ed.get("k_half") is not None else _range_mid(iface_k.get(sfam), 50.0, log_scale=True)
        )
        ed["hill_n"] = float(
            ed["hill_n"] if ed.get("hill_n") is not None else _range_mid(iface_n.get(sfam), 2.0, log_scale=False)
        )

    return normalize_circuit_dict(resolved)


def load_candidates(
    denoised_path: Optional[str],
    candidate_paths: List[str],
    spec: ProblemSpec,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Loads Stage 4 (--denoised) or Stage 3 (--candidates) JSON entries and metadata."""
    entries: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "activate_gain": None,
        "srna_deg_rate": None,
        "use_oracle_target": None,
        "t_grid_min": None,
        "denoising_active": False,
        "library_meta": {},
    }

    sources = ([(denoised_path, True)] if denoised_path else []) + [(p, False) for p in candidate_paths if p]
    for path_str, is_s4 in sources:
        payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
        cfg = payload.get("config") or payload.get("hyperparams") or {}
        hp = payload.get("hyperparams") or {}
        for key in ("activate_gain", "srna_deg_rate"):
            if meta[key] is None:
                val = payload.get(key, cfg.get(key, hp.get(key)))
                if val is not None:
                    meta[key] = float(val)
        if meta["use_oracle_target"] is None:
            uot = payload.get("use_oracle_target", cfg.get("use_oracle_target", hp.get("use_oracle_target")))
            if uot is not None:
                meta["use_oracle_target"] = bool(uot)
        if meta["t_grid_min"] is None and payload.get("t_grid_min"):
            meta["t_grid_min"] = payload["t_grid_min"]
        if payload.get("denoising_active") or cfg.get("denoising_active") or hp.get("denoising_active"):
            meta["denoising_active"] = True

        src_lib = payload.get("library") or cfg.get("library") or hp.get("library")
        if isinstance(src_lib, dict) and not meta["library_meta"]:
            meta["library_meta"] = dict(src_lib)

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
    lib_info = audit_settings.get("library") or {}
    lines: List[str] = [
        f"# TRISMEGISTUS Final Design & Wet-Lab BOM — `{spec.name}`",
        "",
        f"- **Mode:** `{audit_settings['design_mode']}` | **Pairing:** `{audit_settings['pairing_mode']}` | **Failure policy:** `{audit_settings['cell_failure_mode']}` | **Track ref:** `{'oracle' if audit_settings.get('use_oracle_target') else 'reference'}`",
        f"- **Extrinsic tRSSA:** `n_cells={audit_settings['n_final_cells']}`, plant `±{100.0 * audit_settings['plant_uncertainty']:.0f}%`, ctrl `±{100.0 * audit_settings['ctrl_uncertainty']:.0f}%`, `seed={audit_settings['seed']}`",
        f"- **Gains:** `activate_gain={audit_settings['activate_gain']}`, `srna_deg_rate={audit_settings['srna_deg_rate']}`",
        f"- **Funnel:** `{audit_settings['total_raw_candidates']}` incoming -> `{audit_settings['unique_part_matched_constructs']}` unique DNA -> **`{audit_settings['pareto_front_size']}` Pareto-optimal** (fallbacks: `{audit_settings['pareto_fallback_edges']}`, out-of-range edges: `{audit_settings['pareto_out_of_range_edges']}`)",
    ]
    lib_ver = (parts_lib or {}).get("library_version") or lib_info.get("library_version")
    if lib_ver or lib_info:
        avail = ",".join(lib_info.get("available_families") or []) or "n/a"
        excl = ",".join(lib_info.get("exclude_parts") or []) or "none"
        lines.append(
            f"- **Library:** `{lib_ver or 'unknown'}` | **Families:** `{avail}` | **Excluded:** `{excl}`"
        )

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
        nr_max = _non_responder_max(item)
        sh_max = _stuck_high_max(item)
        is_dead = (not _is_functional_pass(item)) or (nr_max >= 0.50) or (sh_max >= 0.50)

        dd = item.get("denoising_deltas")
        if is_dead:
            if sh_max >= 0.50 and nr_max < 0.50:
                dn = f"N/A (stuck_hi: {100.0 * sh_max:.1f}%)"
            else:
                dn = f"N/A (dead: {100.0 * nr_max:.1f}% nr)"
        else:
            dn = (
                f"{float(dd['excess_noise_reduction_pct']):+.1f}%" + ("" if item.get("denoising_accepted") else " (nom)")
                if (dd and dd.get("excess_noise_reduction_pct") is not None)
                else "n/a"
            )
        tags = list(fm["cell_failure_tags"])
        if bom.get("fallback_count"):
            tags.append(f"{bom['fallback_count']} FALLBACK")
        if bom.get("out_of_range_edge_count"):
            tags.append(f"{bom['out_of_range_edge_count']} OOR")
        if bom.get("out_of_range_seq_count"):
            tags.append(f"{bom['out_of_range_seq_count']} SEQ_OOR")
        status = (
            "OK" if (fm["cell_failure_accepted"] and not is_dead) else "REJECTED"
        ) + (f" [{', '.join(tags)}]" if tags else "")
        safe_any = float(fm.get("safety_any_viol_fraction", fm["safety_viol_fraction"]))
        safe_ceil = float(fm["safety_viol_fraction"])
        safe_rib = float(fm["ribosome_viol_fraction"])
        if safe_rib > 0.0 and safe_ceil > 0.0:
            safe_str = f"{100.0 * safe_any:.1f}% (c:{100.0 * safe_ceil:.0f}/r:{100.0 * safe_rib:.0f})"
        elif safe_rib > 0.0:
            safe_str = f"{100.0 * safe_any:.1f}% (rib)"
        else:
            safe_str = f"{100.0 * safe_any:.1f}%"
        lines.append(
            f"| **#{item['pareto_rank']}** | {topo} | {fm['tracking_mse_norm']:.4f} | {noise} | {dn} | "
            f"{fm['mean_phi_tl']:.3f} ({fm['burden_mean']:.3f}) | {safe_str} | "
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
            nr_max = _non_responder_max(item)
            sh_max = _stuck_high_max(item)
            if (not _is_functional_pass(item)) or (nr_max >= 0.50) or (sh_max >= 0.50):
                dead_warn = (
                    f" **[DEAD: {100.0 * sh_max:.1f}% stuck_hi]**"
                    if (sh_max >= 0.50 and nr_max < 0.50)
                    else f" **[DEAD: {100.0 * nr_max:.1f}% non-resp]**"
                )
            else:
                dead_warn = ""
            lines.append(
                f"- **Stage 4 Intrinsic:** excess_noise `{_fmt(dd.get('excess_noise_pre'))}` -> `{_fmt(dd.get('excess_noise_post'))}` "
                f"(`{_fmt(dd.get('excess_noise_reduction_pct'), '+.1f')}%`), anchor_mse=`{_fmt(dd.get('anchor_mse_post'), '.4f')}`, accepted=`{item['denoising_accepted']}`{dead_warn}"
            )
        for nb in bom.get("nodes", []):
            lines.append(
                f"- Node `{nb['node_id']}` ({nb['family']}): **{nb['part_id']}** ({nb['part_name']}) — "
                f"$\\tau={nb['matched_tau_min']}$ min, $\\alpha_{{\\max}}={nb['matched_alpha_max']}$ [{nb.get('source_db', 'Curated')}]"
            )
        for eb in bom.get("edges", []):
            st = str(eb.get("pairing_status", ""))
            badges: List[str] = []
            if "fallback" in st:
                badges.append(f"**[{eb.get('pairing_note') or 'FALLBACK'}]**")
            elif st:
                badges.append(f"*({st})*")
            if eb.get("out_of_range_k_half"):
                ratio_s = f" {eb['k_half_ratio']}x" if eb.get("k_half_ratio") is not None else ""
                pmin_s = f", pool_min={eb['k_half_pool_min']}" if eb.get("k_half_pool_min") is not None else ""
                badges.append(f"**[K1/2 OOR{ratio_s}{pmin_s}]**")
            if eb.get("out_of_range_hill_n"):
                badges.append("**[hill_n OOR]**")
            if eb.get("hill_n_unclipped"):
                badges.append("*(catalog hill_n preserved)*")
            badge_str = (" " + " ".join(badges)) if badges else ""
            lines.append(
                f"- Edge `{eb['edge']}`: **{eb['part_id']}** ({eb['part_name']}){badge_str} — "
                f"$K_{{1/2}}={eb['matched_k_half']}$, $n={eb['matched_hill_n']}$ [{eb.get('source_db', 'Curated')}]"
            )
        for sb in bom.get("sequestration", []):
            part_txt = ""
            if sb.get("part_id"):
                pname = f" ({sb['part_name']})" if sb.get("part_name") else ""
                part_txt = f"**{sb['part_id']}**{pname} — "
            seq_flags: List[str] = []
            if sb.get("pairing_status"):
                seq_flags.append(f"*({sb['pairing_status']})*")
            if sb.get("out_of_range_k_seq"):
                seq_flags.append("**[k_seq OOR]**")
            src_txt = f" [{sb['source_db']}]" if sb.get("source_db") else ""
            flag_txt = (" " + " ".join(seq_flags)) if seq_flags else ""
            lines.append(
                f"- Seq `{sb['pair']}`: {part_txt}$k_{{\\mathrm{{seq}}}}={sb['k_seq']}$ molec$^{{-1}}$ h$^{{-1}}${flag_txt}{src_txt}"
            )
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
    p.add_argument("--parts", default=None, help="Path to base igem_parts_library.json (optional with --replace-base and --extra-parts).")
    p.add_argument("--extra-parts", nargs="*", default=[], help="Optional custom parts overlay JSON/YAML.")
    p.add_argument("--replace-base", dest="replace_base", action="store_true", default=None, help="Use only --extra-parts instead of merging with base --parts.")
    p.add_argument("--no-replace-base", dest="replace_base", action="store_false", help="Force merging --extra-parts on top of base --parts.")
    p.add_argument("--exclude-parts", nargs="*", default=None, help="Additional part_ids to exclude (merged with spec/Stage 3-4 metadata).")
    p.add_argument("--clip-hill-n", action="store_true", default=False, help="Allow clipping matched real DNA part hill_n to spec.interface.library.hill_n_bounds.")
    p.add_argument("--bounds-log-margin", type=float, default=None, help="Optional bounds_log_margin for Stage 3/4 consistency check.")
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

    raw_entries, meta = load_candidates(args.denoised, list(args.candidates), spec)
    lib_meta: Dict[str, Any] = meta.get("library_meta") or {}

    # Resolve library settings: CLI > spec.interface.library > Stage 3/4 metadata > default
    spec_lib = spec.interface.library
    spec_extra = _dedup_strs(getattr(spec_lib, "extra_parts_lib", None) or [])
    cli_extra = _dedup_strs(args.extra_parts or [])
    meta_extra_raw = _dedup_strs(lib_meta.get("extra_parts_lib") or lib_meta.get("extra_parts") or [])
    inherited_extra: List[str] = []
    for p_str in meta_extra_raw:
        if p_str in spec_extra or p_str in cli_extra:
            continue
        if Path(p_str).exists():
            inherited_extra.append(p_str)
        else:
            print(
                f"[WARN] Inherited extra_parts path from Stage 3/4 not found locally, skipping: {p_str}",
                file=sys.stderr,
            )
    extra_paths = _dedup_strs(spec_extra + inherited_extra + cli_extra)

    spec_replace_base = getattr(spec_lib, "replace_base", None)
    if args.replace_base is not None:
        replace_base = bool(args.replace_base)
    elif spec_replace_base is not None:
        replace_base = bool(spec_replace_base)
    elif lib_meta.get("replace_base") is not None:
        replace_base = bool(lib_meta["replace_base"])
    else:
        replace_base = False

    if not args.parts and not extra_paths:
        print("[ERROR] Provide --parts and/or --extra-parts.", file=sys.stderr)
        return 1
    if replace_base and not extra_paths:
        print(
            "[WARN] replace_base=True with no --extra-parts; make sure --parts points directly to the custom library.",
            file=sys.stderr,
        )

    parts_lib = load_parts_library(
        base_path=args.parts,
        extra_paths=extra_paths,
        replace_base=replace_base,
    )

    spec_excl = _dedup_strs(getattr(spec_lib, "exclude_parts", None) or [])
    meta_excl = _dedup_strs(lib_meta.get("exclude_parts") or [])
    cli_excl = _dedup_strs(args.exclude_parts or [])
    exclude_parts = _dedup_strs(spec_excl + meta_excl + cli_excl)

    pin_parts: Dict[str, str] = {}
    if isinstance(lib_meta.get("pin_parts"), dict):
        pin_parts.update({str(k): str(v) for k, v in lib_meta["pin_parts"].items()})
    spec_pins = getattr(spec_lib, "pin_parts", None) or {}
    pin_parts.update({str(k): str(v) for k, v in dict(spec_pins).items()})

    spec_pairing = getattr(spec_lib, "pairing_mode", None)
    pairing_req = str(args.pairing_mode or spec_pairing or lib_meta.get("pairing_mode") or "prefer")
    if lib_meta.get("pairing_mode") and str(lib_meta["pairing_mode"]) != pairing_req:
        print(
            f"[WARN] pairing_mode mismatch: Stage 3/4 used '{lib_meta['pairing_mode']}', Stage 5 using '{pairing_req}'.",
            file=sys.stderr,
        )
    if (
        args.bounds_log_margin is not None
        and lib_meta.get("bounds_log_margin") is not None
        and abs(float(args.bounds_log_margin) - float(lib_meta["bounds_log_margin"])) > 1e-9
    ):
        print(
            f"[WARN] bounds_log_margin mismatch: Stage 3/4 used {lib_meta['bounds_log_margin']}, Stage 5 got {args.bounds_log_margin}.",
            file=sys.stderr,
        )

    spec_n_bounds_raw = getattr(spec_lib, "hill_n_bounds", None)
    spec_n_bounds: Optional[Tuple[float, float]] = (
        (float(spec_n_bounds_raw[0]), float(spec_n_bounds_raw[1]))
        if spec_n_bounds_raw is not None
        else None
    )
    sensor_names = _extract_sensor_names(spec)
    lib_bounds = derive_library_bounds(
        parts_lib,
        pairing_mode=pairing_req,
        pin_parts=pin_parts or None,
        exclude_parts=exclude_parts or None,
        spec_hill_n_bounds=spec_n_bounds,
        sensor_names=sensor_names or None,
        allow_empty_nodes=True,
        intersect_spec_hill_n=bool(args.clip_hill_n),
    )

    loaded_ver = parts_lib.get("library_version") or lib_bounds.library_version
    if lib_meta.get("library_version") and loaded_ver and str(lib_meta["library_version"]) != str(loaded_ver):
        print(
            f"[WARN] library_version mismatch: Stage 3/4 used '{lib_meta['library_version']}', Stage 5 loaded '{loaded_ver}'.",
            file=sys.stderr,
        )

    if not raw_entries and str(spec.interface.design_mode) == "evaluate" and spec.interface.controller is not None:
        fixed = _circuit_from_seed_spec(spec, parts_lib, lib_bounds=lib_bounds)
        raw_entries.append({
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

    if not raw_entries:
        print("[ERROR] No candidates provided via --denoised or --candidates.", file=sys.stderr)
        return 1

    act_gain = float(args.activate_gain if args.activate_gain is not None else (meta["activate_gain"] if meta["activate_gain"] is not None else DEFAULT_ACTIVATE_GAIN))
    srna_deg = float(args.srna_deg_rate if args.srna_deg_rate is not None else (meta["srna_deg_rate"] if meta["srna_deg_rate"] is not None else DEFAULT_SRNA_DEG_RATE))
    spec_ctrl_unc = getattr(spec_lib, "ctrl_param_uncertainty", None)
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
            for ent in raw_entries:
                pre_tgts = ((ent.get("intrinsic_audit_pre") or {}).get("targets")) or {}
                if not pre_tgts:
                    continue
                for tgt in spec.objective.targets:
                    tr = (pre_tgts.get(tgt.name) or {}).get("track_ref_traj")
                    if tr is not None and tgt.name in raw_oracle_targets:
                        tr_arr = np.asarray(tr, dtype=np.float64)
                        or_arr = raw_oracle_targets[tgt.name]
                        if len(tr_arr) == len(or_arr) and np.allclose(tr_arr, or_arr, rtol=1e-3, atol=1e-3):
                            inferred = True
                        break
                break
        use_oracle_target = inferred
    oracle_targets = raw_oracle_targets if use_oracle_target else None

    matcher = PartMatcher(
        parts_lib,
        pairing_mode=pairing_req,
        pin_parts=pin_parts,
        exclude_parts=exclude_parts,
    )
    catalog_hill_n = _build_catalog_hill_n_map(parts_lib)

    unique_constructs: Dict[str, Dict[str, Any]] = {}
    for entry in raw_entries:
        q_circ, bom, sig = matcher.quantize_circuit_dict(entry["theta_selected"], spec_n_bounds)
        q_circ, bom = _preserve_catalog_hill_n_and_flags(
            q_circ=q_circ,
            bom=bom,
            cont_circ=entry["theta_selected"],
            catalog_hill_n=catalog_hill_n,
            lib_bounds=lib_bounds,
            spec_n_bounds=spec_n_bounds,
            clip_hill_n=bool(args.clip_hill_n),
        )
        if sig not in unique_constructs or entry["pre_quant_loss"] < unique_constructs[sig]["pre_quant_loss"]:
            unique_constructs[sig] = {**entry, "quantized_circuit": q_circ, "bom": bom}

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
    total_oor_edges = sum(int(r["bill_of_materials"].get("out_of_range_edge_count", 0)) for r in pareto_front)
    library_summary = {
        "library_version": str(loaded_ver) if loaded_ver else None,
        "base_path": str(args.parts) if args.parts else None,
        "extra_parts_lib": extra_paths,
        "replace_base": replace_base,
        "exclude_parts": exclude_parts,
        "pin_parts": pin_parts,
        "pairing_mode": str(getattr(matcher, "pairing_mode", pairing_req)),
        "available_families": list(lib_bounds.available_families),
        "has_sensor_interfaces": bool(lib_bounds.has_sensor_interfaces),
        "sequestration_allowed": bool(lib_bounds.sequestration_allowed),
        "k_seq_bounds": list(lib_bounds.k_seq_bounds) if lib_bounds.k_seq_bounds is not None else None,
        "family_bounds": {
            fam: {k: list(v) for k, v in fdict.items()}
            for fam, fdict in (lib_bounds.family_bounds or {}).items()
        },
        "interface_k_bounds": {k: list(v) for k, v in (lib_bounds.interface_k_bounds or {}).items()},
        "interface_n_bounds": {k: list(v) for k, v in (lib_bounds.interface_n_bounds or {}).items()},
        "clip_hill_n": bool(args.clip_hill_n),
    }
    audit_settings = {
        "design_mode": str(spec.interface.design_mode),
        "pairing_mode": str(getattr(matcher, "pairing_mode", pairing_req)),
        "cell_failure_mode": str(spec.objective.cell_failure_mode),
        "extra_parts": extra_paths,
        "replace_base": replace_base,
        "exclude_parts": exclude_parts,
        "library": library_summary,
        "seed": int(args.seed),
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
        "pareto_out_of_range_edges": total_oor_edges,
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
        f"{len(audited_records)} unique -> {len(pareto_front)} Pareto "
        f"(fb={total_fallbacks}, oor={total_oor_edges}, {audit_settings['elapsed_sec']}s) ==="
    )
    for item in pareto_front:
        fm, c = item["final_metrics"], item["node_composition"]
        safe_any = float(fm.get("safety_any_viol_fraction", fm["safety_viol_fraction"]))
        print(
            f"  #{item['pareto_rank']} [{item['portfolio']}] ({c['protein']}P/{c['srna']}R/{item['n_edges']}E/{item['n_seq']}S) | "
            f"MSE={fm['tracking_mse_norm']:.4f}, Noise={fm['noise_axis']:.3f}, "
            f"Phi_TL={fm['mean_phi_tl']:.3f}, Safety={100.0 * safe_any:.1f}% "
            f"(ceil={100.0 * fm['safety_viol_fraction']:.1f}%, rib={100.0 * fm['ribosome_viol_fraction']:.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
