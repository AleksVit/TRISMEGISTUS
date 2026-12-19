"""
TRISMEGISTUS — Unified Metrics & Cell-Failure Policy Module.

Single source of truth for tracking error, excess stochastic noise above the
oracle plant floor, host burden, circuit complexity, per-cell dynamical features,
and switchable cell failure handling ('tag' | 'safety_only' | 'cvar') across
all pipeline stages (open-loop, oracle, pre_denoise, post_denoise, quantized).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lib.spec import ProblemSpec, SafeFormula


# =============================================================================
# 1. OBSERVABLES, QUANTILE BANDS & COMPLEXITY HELPERS
# =============================================================================

def evaluate_observables(
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
    species: np.ndarray,
    phi_tx: np.ndarray,
    phi_tl: np.ndarray,
    mu_per_h: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Evaluates all target observables across an ensemble.

    Shapes:
      species : (n_cells, n_grid, n_species)
      phi_tx, phi_tl, mu_per_h : (n_cells, n_grid)
    Returns:
      dict mapping target_name -> ndarray of shape (n_cells, n_grid)
    """
    t_arr = np.asarray(t_grid_min, dtype=np.float64)
    n_cells, n_grid, _ = species.shape
    sp_idx = spec.species_index()
    allowed = (
        set(spec.species_names)
        | set(spec.parameters.keys())
        | {"t", "phi_tx", "phi_tl", "mu"}
    )

    env: Dict[str, Any] = dict(spec.parameters)
    for name, idx in sp_idx.items():
        env[name] = species[:, :, idx]
    env["t"] = np.broadcast_to(t_arr[None, :], (n_cells, n_grid))
    env["phi_tx"] = phi_tx
    env["phi_tl"] = phi_tl
    env["mu"] = mu_per_h

    observables: Dict[str, np.ndarray] = {}
    for tgt in spec.objective.targets:
        obs_formula = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        val = np.asarray(obs_formula.evaluate(env), dtype=np.float64)
        if val.ndim == 0:
            val = np.full((n_cells, n_grid), float(val), dtype=np.float64)
        elif val.shape != (n_cells, n_grid):
            val = np.broadcast_to(val, (n_cells, n_grid)).astype(np.float64, copy=True)
        observables[tgt.name] = val
    return observables


def compute_quantile_bands(
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
    species: np.ndarray,
    phi_tx: np.ndarray,
    phi_tl: np.ndarray,
    mu_per_h: np.ndarray,
) -> Dict[str, Dict[str, List[float]]]:
    """Computes p05/p25/p50/p75/p95 + mean/std quantile bands for all targets."""
    obs_map = evaluate_observables(spec, t_grid_min, species, phi_tx, phi_tl, mu_per_h)
    bands: Dict[str, Dict[str, List[float]]] = {}
    for name, arr in obs_map.items():
        bands[name] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "p05": np.percentile(arr, 5, axis=0).tolist(),
            "p25": np.percentile(arr, 25, axis=0).tolist(),
            "p50": np.percentile(arr, 50, axis=0).tolist(),
            "p75": np.percentile(arr, 75, axis=0).tolist(),
            "p95": np.percentile(arr, 95, axis=0).tolist(),
        }
    return bands


def compute_complexity(circuit_dict: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Counts nodes, edges, and active sequestration reactions for a controller dict."""
    if not circuit_dict:
        return {"n_nodes": 0, "n_edges": 0, "n_seq": 0, "total": 0}
    n_nodes = len(circuit_dict.get("nodes") or [])
    n_edges = len(circuit_dict.get("edges") or [])
    n_seq = sum(
        1
        for s in (circuit_dict.get("sequestration") or [])
        if float(s.get("k_seq") if s.get("k_seq") is not None else 1.0) > 0.0
    )
    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "n_seq": int(n_seq),
        "total": int(n_nodes + n_edges + n_seq),
    }


def _normalized_target_weights(spec: ProblemSpec) -> Dict[str, float]:
    total_w = sum(max(float(t.weight), 0.0) for t in spec.objective.targets)
    if total_w <= 1e-12:
        uniform = 1.0 / max(len(spec.objective.targets), 1)
        return {t.name: uniform for t in spec.objective.targets}
    return {t.name: float(t.weight) / total_w for t in spec.objective.targets}


# =============================================================================
# 2. EXCESS NOISE & DENOISING LOSS (STAGE 4 & STAGE 5)
# =============================================================================

def compute_excess_noise_curve(
    ctrl_std: np.ndarray,
    plant_std: np.ndarray,
    ref_scale: float,
    eps_rel: float = 0.02,
) -> np.ndarray:
    """
    Computes normalized excess standard deviation strictly above the oracle
    plant noise floor:
        max(0, sigma_ctrl(t) - sigma_plant(t)) / (sigma_plant(t) + eps)
    """
    eps = max(float(eps_rel) * max(float(ref_scale), 0.0), 1e-6)
    excess = np.maximum(
        0.0,
        np.asarray(ctrl_std, dtype=np.float64) - np.asarray(plant_std, dtype=np.float64),
    )
    return excess / (np.asarray(plant_std, dtype=np.float64) + eps)


def compute_denoising_loss(
    ctrl_means: Dict[str, np.ndarray],
    ctrl_stds: Dict[str, np.ndarray],
    nom_means: Dict[str, np.ndarray],
    plant_stds: Dict[str, np.ndarray],
    burden_mean: float,
    spec: ProblemSpec,
    track_anchor_weight: Optional[float] = None,
    burden_weight: float = 0.2,
    eps_rel: float = 0.02,
) -> Dict[str, float]:
    """
    Unified Stage 4 denoising objective:
        L_noise = excess_noise_vs_oracle
                + lambda_track * MSE_norm(y_ctrl_mean, y_nom_mean)
                + lambda_burden * mean(1 - Phi_TL)

    Anchoring to y_nom_mean from Stage 3 prevents collapsing dynamic responses
    (e.g. pulses) to a flat quiet trajectory.
    """
    if track_anchor_weight is None:
        track_anchor_weight = float(spec.interface.supergraph.denoising.track_anchor_weight)

    weights = _normalized_target_weights(spec)
    excess_total = 0.0
    anchor_mse_total = 0.0

    for tgt in spec.objective.targets:
        name = tgt.name
        w = weights[name]
        y_nom = np.asarray(nom_means[name], dtype=np.float64)
        y_ctrl = np.asarray(ctrl_means[name], dtype=np.float64)
        s_ctrl = np.asarray(ctrl_stds[name], dtype=np.float64)
        s_plant = np.asarray(plant_stds[name], dtype=np.float64)

        ref_scale = max(float(np.max(np.abs(y_nom))), 1.0)
        ex_curve = compute_excess_noise_curve(s_ctrl, s_plant, ref_scale, eps_rel=eps_rel)
        mse_anchor = float(np.mean(((y_ctrl - y_nom) / ref_scale) ** 2))

        excess_total += w * float(np.mean(ex_curve))
        anchor_mse_total += w * mse_anchor

    burden_val = float(burden_mean)
    total = (
        excess_total
        + float(track_anchor_weight) * anchor_mse_total
        + float(burden_weight) * burden_val
    )
    return {
        "total": float(total),
        "excess_noise_vs_oracle": float(excess_total),
        "anchor_mse_norm": float(anchor_mse_total),
        "burden_mean": burden_val,
    }


# =============================================================================
# 3. PER-CELL DYNAMICAL FEATURES (JITTER VS. FUNCTIONAL FAILURE)
# =============================================================================

def compute_sarle_bimodality(values: np.ndarray) -> Tuple[float, bool]:
    """
    Computes Sarle's bimodality coefficient BC = (skew^2 + 1) / (kurt_excess + 3*(n-1)^2/((n-2)(n-3))).
    Normal distribution -> ~0.333; Uniform -> ~0.555; Bimodal -> > 0.555.
    Safely guards small ensembles (n < 4) and near-zero variance.
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    n = vals.size
    if n < 4:
        return 0.0, False

    std = float(np.std(vals))
    if std <= 1e-12:
        return 0.0, False

    z = (vals - float(np.mean(vals))) / std
    skew = float(np.mean(z ** 3))
    kurt_excess = float(np.mean(z ** 4)) - 3.0
    denom = kurt_excess + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    if denom <= 1e-12:
        return 0.0, False

    bc = float((skew ** 2 + 1.0) / denom)
    return bc, bool(bc > 0.555)


def compute_cell_features(
    obs: np.ndarray,
    y_ref: np.ndarray,
    t_grid_min: np.ndarray,
    ref_scale: float,
    include_arrays: bool = False,
) -> Dict[str, Any]:
    """
    Extracts per-cell dynamical features to distinguish stochastic phase jitter
    from genuine functional failure (non-responders, stuck-high, bimodality).
    """
    t_arr = np.asarray(t_grid_min, dtype=np.float64)
    n_cells, _ = obs.shape
    ref_arr = np.asarray(y_ref, dtype=np.float64)
    ref_min = float(np.min(ref_arr))
    ref_max = float(np.max(ref_arr))
    ref_swing = ref_max - ref_min
    is_dynamic = ref_swing > 0.15 * ref_scale
    is_returning = (
        is_dynamic
        and (float(ref_arr[-1]) < ref_min + 0.35 * ref_swing)
        and (int(np.argmax(ref_arr)) < len(ref_arr) - 1)
    )

    if n_cells == 0:
        out_empty: Dict[str, Any] = {
            "is_dynamic_target": bool(is_dynamic),
            "is_returning_target": bool(is_returning),
            "ref_swing": float(ref_swing),
            "cell_swing_mean": 0.0,
            "cell_swing_std": 0.0,
            "cell_peak_amp_mean": 0.0,
            "cell_integral_rel_err_mean": 0.0,
            "cell_integral_rel_err_p95": 0.0,
            "non_responder_frac": 0.0,
            "stuck_high_frac": 0.0,
            "peak_time_mean_min": None,
            "peak_time_jitter_std_min": None,
            "bimodality_coeff": 0.0,
            "bimodality_time_min": float(t_arr[0]) if t_arr.size else 0.0,
            "bimodal_flag": False,
        }
        if include_arrays:
            out_empty["_cell_integral_rel_err"] = np.zeros(0, dtype=np.float64)
            out_empty["_cell_mse_norm"] = np.zeros(0, dtype=np.float64)
        return out_empty

    cell_abs_rel_err = np.mean(np.abs(obs - ref_arr[None, :]) / ref_scale, axis=1)
    cell_mse_norm = np.mean(((obs - ref_arr[None, :]) / ref_scale) ** 2, axis=1)
    cell_swing = np.max(obs, axis=1) - np.min(obs, axis=1)
    cell_peak_amp = np.max(obs, axis=1) - obs[:, 0]

    if is_dynamic:
        non_responder_frac = float(np.mean(cell_swing < 0.35 * ref_swing))
    else:
        non_responder_frac = 0.0

    if is_returning:
        stuck_high_frac = float(np.mean(obs[:, -1] > ref_min + 0.55 * ref_swing))
        peak_times = t_arr[np.argmax(obs, axis=1)]
        peak_time_jitter_std_min: Optional[float] = float(np.std(peak_times))
        peak_time_mean_min: Optional[float] = float(np.mean(peak_times))
    else:
        stuck_high_frac = 0.0
        peak_time_jitter_std_min = None
        peak_time_mean_min = None

    pop_std = np.std(obs, axis=0)
    t_var_max = int(np.argmax(pop_std))
    if n_cells >= 8 and float(pop_std[t_var_max]) > 0.05 * ref_scale:
        bc, is_bimodal = compute_sarle_bimodality(obs[:, t_var_max])
    else:
        bc, is_bimodal = 0.0, False

    out: Dict[str, Any] = {
        "is_dynamic_target": bool(is_dynamic),
        "is_returning_target": bool(is_returning),
        "ref_swing": float(ref_swing),
        "cell_swing_mean": float(np.mean(cell_swing)),
        "cell_swing_std": float(np.std(cell_swing)),
        "cell_peak_amp_mean": float(np.mean(cell_peak_amp)),
        "cell_integral_rel_err_mean": float(np.mean(cell_abs_rel_err)),
        "cell_integral_rel_err_p95": float(np.percentile(cell_abs_rel_err, 95)),
        "non_responder_frac": non_responder_frac,
        "stuck_high_frac": stuck_high_frac,
        "peak_time_mean_min": peak_time_mean_min,
        "peak_time_jitter_std_min": peak_time_jitter_std_min,
        "bimodality_coeff": bc,
        "bimodality_time_min": float(t_arr[t_var_max]),
        "bimodal_flag": is_bimodal,
    }
    if include_arrays:
        out["_cell_integral_rel_err"] = cell_abs_rel_err
        out["_cell_mse_norm"] = cell_mse_norm
    return out


def compute_cvar(values: np.ndarray, alpha: float = 0.25) -> float:
    """Upper-tail Conditional Value-at-Risk on the worst alpha fraction of cells."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    if vals.size == 0:
        return 0.0
    a = float(np.clip(alpha, 1e-6, 1.0))
    k = max(1, int(math.ceil(a * vals.size)))
    worst = np.sort(vals)[::-1][:k]
    return float(np.mean(worst))


# =============================================================================
# 4. SWITCHABLE CELL FAILURE POLICY
# =============================================================================

def evaluate_cell_failure_policy(
    spec: ProblemSpec,
    cell_integral_rel_errs: np.ndarray,
    cell_safety_violated: np.ndarray,
    cell_rib_violated: np.ndarray,
    per_target_features: Dict[str, Dict[str, Any]],
    oracle_failure_baseline: Optional[Dict[str, Any]] = None,
    non_responder_max_frac: Optional[float] = None,
    stuck_high_max_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Applies objective.cell_failure_mode:
      * 'tag'         : annotate only; never hard-reject inside this function.
      * 'safety_only' : reject if excess safety/ribosome violations exceed
                        safety_violation_max_frac OR if dynamic targets collapse
                        (excess non_responder / stuck_high above threshold).
      * 'cvar'        : upper-tail CVaR penalty on cell-level integral error
                        plus flatline penalty; rejects collapsed dynamic targets.

    In ALL modes, functional_accepted and flatline_penalty are populated so
    Stage 5 Pareto selection can exclude dead bricks without breaking Stage 1
    Open-Loop diagnostics.
    """
    mode = str(spec.objective.cell_failure_mode)
    alpha = float(spec.objective.cvar_alpha)
    max_safety_frac = float(spec.objective.safety_violation_max_frac)
    max_non_resp = float(
        non_responder_max_frac
        if non_responder_max_frac is not None
        else getattr(spec.objective, "non_responder_max_frac", 0.50)
    )
    max_stuck_high = float(
        stuck_high_max_frac
        if stuck_high_max_frac is not None
        else getattr(spec.objective, "stuck_high_max_frac", 0.50)
    )

    safety_any_violated = np.logical_or(cell_safety_violated, cell_rib_violated)
    raw_safety_frac = float(np.mean(cell_safety_violated)) if cell_safety_violated.size else 0.0
    raw_rib_frac = float(np.mean(cell_rib_violated)) if cell_rib_violated.size else 0.0
    raw_any_safety_frac = float(np.mean(safety_any_violated)) if safety_any_violated.size else 0.0

    cvar_err = compute_cvar(cell_integral_rel_errs, alpha=alpha)

    oracle_safety_frac = 0.0
    oracle_cvar_err = 0.0
    oracle_non_resp_max = 0.0
    oracle_stuck_high_max = 0.0
    if oracle_failure_baseline:
        oracle_safety_frac = float(oracle_failure_baseline.get("safety_any_cell_frac", 0.0))
        oracle_cvar_err = float(oracle_failure_baseline.get("cvar_cell_integral_err", 0.0))
        oracle_non_resp_max = float(oracle_failure_baseline.get("non_responder_max_frac", 0.0))
        oracle_stuck_high_max = float(oracle_failure_baseline.get("stuck_high_max_frac", 0.0))

    excess_safety_frac = max(0.0, raw_any_safety_frac - oracle_safety_frac)
    excess_cvar_err = max(0.0, cvar_err - oracle_cvar_err)

    tags: List[str] = []
    horizon = max(float(spec.objective.t_horizon_min), 1.0)
    raw_non_resp_max = 0.0
    raw_stuck_high_max = 0.0
    swing_deficits: List[float] = []

    for t_name, feat in per_target_features.items():
        nr = float(feat.get("non_responder_frac", 0.0))
        sh = float(feat.get("stuck_high_frac", 0.0))

        # Using per-cell swing (not mean_traj) avoids falsely rejecting dephased oscillators
        if feat.get("is_dynamic_target", False):
            raw_non_resp_max = max(raw_non_resp_max, nr)
            ref_sw = float(feat.get("ref_swing", 0.0))
            if ref_sw > 1e-9:
                sw_mean = float(feat.get("cell_swing_mean", 0.0))
                swing_deficits.append(max(0.0, 1.0 - sw_mean / ref_sw))
        if feat.get("is_returning_target", False):
            raw_stuck_high_max = max(raw_stuck_high_max, sh)

        if nr >= 0.05:
            tags.append(f"non_responders:{t_name}")
        if nr >= max_non_resp:
            tags.append(f"flatline:{t_name}")
        if sh >= 0.05:
            tags.append(f"stuck_high:{t_name}")
        if feat.get("bimodal_flag", False):
            tags.append(f"bimodal:{t_name}")
        jitter = feat.get("peak_time_jitter_std_min")
        if jitter is not None and jitter > 0.05 * horizon:
            tags.append(f"high_phase_jitter:{t_name}")

    if raw_safety_frac > 0.0:
        tags.append("safety_ceiling_exceeded")
    if raw_rib_frac > 0.0:
        tags.append("ribosome_floor_violated")

    excess_non_resp = max(0.0, raw_non_resp_max - oracle_non_resp_max)
    excess_stuck_high = max(0.0, raw_stuck_high_max - oracle_stuck_high_max)
    swing_deficit_mean = float(np.mean(swing_deficits)) if swing_deficits else 0.0

    functional_accepted = (
        excess_non_resp < max_non_resp
        and excess_stuck_high < max_stuck_high
    )
    flatline_penalty = float(excess_non_resp + excess_stuck_high + 0.5 * swing_deficit_mean)

    accepted = True
    failure_penalty = 0.0
    if mode == "tag":
        accepted = True
        failure_penalty = 0.0
    elif mode == "safety_only":
        safety_ok = excess_safety_frac <= max_safety_frac
        accepted = bool(safety_ok and functional_accepted)
        failure_penalty = float(
            max(0.0, excess_safety_frac - max_safety_frac) + flatline_penalty
        )
    elif mode == "cvar":
        accepted = bool(functional_accepted)
        base_cvar = excess_cvar_err if oracle_failure_baseline else cvar_err
        failure_penalty = float(base_cvar + 2.0 * flatline_penalty)
    else:
        raise ValueError(f"Unsupported cell_failure_mode: {mode}")

    return {
        "mode": mode,
        "accepted": bool(accepted),
        "functional_accepted": bool(functional_accepted),
        "failure_penalty": float(failure_penalty),
        "flatline_penalty": float(flatline_penalty),
        "tags": tags,
        "safety_cell_frac": raw_safety_frac,
        "ribosome_cell_frac": raw_rib_frac,
        "safety_any_cell_frac": raw_any_safety_frac,
        "oracle_safety_any_cell_frac": oracle_safety_frac,
        "tail_excess_safety_vs_oracle": float(excess_safety_frac),
        "non_responder_max_frac": float(raw_non_resp_max),
        "oracle_non_responder_max_frac": float(oracle_non_resp_max),
        "tail_excess_non_resp_vs_oracle": float(excess_non_resp),
        "non_responder_max_threshold": float(max_non_resp),
        "stuck_high_max_frac": float(raw_stuck_high_max),
        "oracle_stuck_high_max_frac": float(oracle_stuck_high_max),
        "tail_excess_stuck_high_vs_oracle": float(excess_stuck_high),
        "swing_deficit_mean": float(swing_deficit_mean),
        "cvar_alpha": alpha,
        "cvar_cell_integral_err": float(cvar_err),
        "oracle_cvar_cell_integral_err": oracle_cvar_err,
        "tail_excess_cvar_vs_oracle": float(excess_cvar_err),
        "safety_violation_max_frac": max_safety_frac,
    }


# =============================================================================
# 5. UNIFIED ENSEMBLE SCORER
# =============================================================================

def score_circuit_ensemble(
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
    species: np.ndarray,
    phi_tx: np.ndarray,
    phi_tl: np.ndarray,
    mu_per_h: np.ndarray,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    oracle_targets: Optional[Dict[str, np.ndarray]] = None,
    oracle_stds: Optional[Dict[str, np.ndarray]] = None,
    oracle_failure_baseline: Optional[Dict[str, Any]] = None,
    circuit_dict: Optional[Dict[str, Any]] = None,
    eps_rel: float = 0.02,
) -> Dict[str, Any]:
    """
    Computes the complete, unified metrics report for an ODE or tRSSA ensemble.
    Backward-compatible with all legacy evaluate_ensemble_metrics() keys while
    adding tracking_mse_norm, excess_noise_vs_oracle, burden_mean, cell_features,
    cell_failure, complexity, and pareto_vector.
    """
    t_arr = np.asarray(t_grid_min, dtype=np.float64)
    n_cells, _, _ = species.shape
    sp_idx = spec.species_index()
    weights = _normalized_target_weights(spec)
    observables = evaluate_observables(spec, t_arr, species, phi_tx, phi_tl, mu_per_h)

    target_metrics: Dict[str, Any] = {}
    per_target_features: Dict[str, Dict[str, Any]] = {}
    weighted_cell_rel_err = np.zeros(n_cells, dtype=np.float64)

    tracking_mse_norm_total = 0.0
    tracking_rel_err_total = 0.0
    total_noise_norm_total = 0.0
    excess_noise_total = 0.0
    has_oracle_std = oracle_stds is not None

    for tgt in spec.objective.targets:
        name = tgt.name
        w = weights[name]
        obs_val = observables[name]

        # User smoothed reference stays preserved; tracking reference defaults
        # to oracle achievable curve y*(t) when explicitly supplied.
        user_ref = np.asarray(ref_curves[name]["smoothed"], dtype=np.float64)
        track_ref = (
            np.asarray(oracle_targets[name], dtype=np.float64)
            if (oracle_targets is not None and name in oracle_targets)
            else user_ref
        )
        ref_scale = max(float(np.max(np.abs(track_ref))), 1.0)
        rel_err = np.abs(obs_val - track_ref[None, :]) / ref_scale
        mse_norm = float(np.mean(((obs_val - track_ref[None, :]) / ref_scale) ** 2))

        obs_mean = np.mean(obs_val, axis=0)
        obs_std = np.std(obs_val, axis=0)
        noise_norm = float(np.mean(obs_std / ref_scale))

        cell_feat = compute_cell_features(
            obs_val, track_ref, t_arr, ref_scale, include_arrays=True
        )
        weighted_cell_rel_err += w * cell_feat.pop("_cell_integral_rel_err")
        cell_feat.pop("_cell_mse_norm")
        per_target_features[name] = cell_feat

        excess_noise_tgt: Optional[float] = None
        if oracle_stds is not None and name in oracle_stds:
            p_std = np.asarray(oracle_stds[name], dtype=np.float64)
            ex_curve = compute_excess_noise_curve(obs_std, p_std, ref_scale, eps_rel=eps_rel)
            excess_noise_tgt = float(np.mean(ex_curve))
            excess_noise_total += w * excess_noise_tgt
        else:
            has_oracle_std = False

        tracking_mse_norm_total += w * mse_norm
        tracking_rel_err_total += w * float(np.mean(rel_err))
        total_noise_norm_total += w * noise_norm

        target_metrics[name] = {
            "weight": tgt.weight,
            "eff_tau_min": tgt.eff_tau_min,
            "mean_rel_error": float(np.mean(rel_err)),
            "max_rel_error": float(np.max(rel_err)),
            "mse_norm": mse_norm,
            "noise_norm": noise_norm,
            "excess_noise_vs_oracle": excess_noise_tgt,
            "obs_mean_traj": obs_mean.tolist(),
            "obs_std_traj": obs_std.tolist(),
            "ref_smoothed_traj": user_ref.tolist(),
            "track_ref_traj": track_ref.tolist(),
            "cell_features": cell_feat,
        }

    # Safety ceilings (both population aggregates and per-cell flags)
    ceiling_metrics: Dict[str, Any] = {}
    cell_safety_violated = np.zeros(n_cells, dtype=bool)
    safety_loss = 0.0
    for sp_name, ceil_val in spec.objective.safety_ceilings.items():
        idx = sp_idx[sp_name]
        vals = species[:, :, idx]
        ceil_f = float(ceil_val)
        viol_mask = vals > ceil_f
        excess = np.maximum(0.0, (vals - ceil_f) / max(abs(ceil_f), 1e-6))
        mse_exc = float(np.mean(excess ** 2))
        safety_loss += mse_exc
        cell_safety_violated = np.logical_or(cell_safety_violated, np.any(viol_mask, axis=1))
        ceiling_metrics[sp_name] = {
            "ceiling": ceil_f,
            "peak_95th": float(np.percentile(vals, 95)),
            "peak_max": float(np.max(vals)),
            "time_fraction_violated": float(np.mean(viol_mask)),
            "cell_fraction_violated": float(np.mean(np.any(viol_mask, axis=1))),
            "mean_squared_excess": mse_exc,
        }

    # Ribosome pool & host burden
    rib_floor = float(spec.objective.min_free_ribosomes)
    rib_viol_mask = phi_tl < rib_floor
    cell_rib_violated = (np.mean(phi_tl < rib_floor, axis=1) >= 0.05)
    if rib_floor > 0.0:
        rib_exc = np.maximum(0.0, (rib_floor - phi_tl) / rib_floor)
        safety_loss += float(np.mean(rib_exc ** 2))

    burden_mean = float(np.mean(1.0 - phi_tl))
    ribosome_metrics = {
        "min_free_ribosomes_floor": rib_floor,
        "mean_phi_tl": float(np.mean(phi_tl)),
        "mean_burden": burden_mean,
        "min_phi_tl_5th": float(np.percentile(phi_tl, 5)),
        "time_fraction_violated": float(np.mean(rib_viol_mask)),
        "cell_fraction_violated": float(np.mean(cell_rib_violated)),
    }

    # Per-species statistics (preserving legacy keys)
    species_stats: Dict[str, Any] = {}
    for name, idx in sp_idx.items():
        vals = species[:, :, idx]
        p95 = float(np.percentile(vals, 95))
        scale = max(float(spec.species[idx].x0), p95, 1.0)
        species_stats[name] = {
            "scale": scale,
            "final_mean": float(np.mean(vals[:, -1])),
            "final_std": float(np.std(vals[:, -1])),
            "peak_mean": float(np.max(np.mean(vals, axis=0))),
            "mean_traj": np.mean(vals, axis=0).tolist(),
            "std_traj": np.std(vals, axis=0).tolist(),
        }

    complexity = compute_complexity(circuit_dict)
    cell_failure = evaluate_cell_failure_policy(
        spec=spec,
        cell_integral_rel_errs=weighted_cell_rel_err,
        cell_safety_violated=cell_safety_violated,
        cell_rib_violated=cell_rib_violated,
        per_target_features=per_target_features,
        oracle_failure_baseline=oracle_failure_baseline,
    )

    excess_noise_val: Optional[float] = float(excess_noise_total) if has_oracle_std else None
    noise_axis = excess_noise_val if excess_noise_val is not None else float(total_noise_norm_total)

    return {
        "tracking_mse_norm": float(tracking_mse_norm_total),
        "tracking_rel_err": float(tracking_rel_err_total),
        "excess_noise_vs_oracle": excess_noise_val,
        "total_noise_norm": float(total_noise_norm_total),
        "burden_mean": burden_mean,
        "safety_loss": float(safety_loss),
        "complexity": complexity,
        "cell_failure": cell_failure,
        "pareto_vector": {
            "tracking_mse_norm": float(tracking_mse_norm_total),
            "noise": float(noise_axis),
            "burden_mean": burden_mean,
            "complexity": float(complexity["total"]),
        },
        "targets": target_metrics,
        "safety_ceilings": ceiling_metrics,
        "ribosome_pool": ribosome_metrics,
        "species": species_stats,
        "host_bus": {
            "phi_tx_mean_traj": np.mean(phi_tx, axis=0).tolist(),
            "phi_tl_mean_traj": np.mean(phi_tl, axis=0).tolist(),
            "mu_mean_traj": np.mean(mu_per_h, axis=0).tolist(),
        },
    }
