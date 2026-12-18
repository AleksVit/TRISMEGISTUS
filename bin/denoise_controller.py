#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 4: Intrinsic Noise Minimization (LNA Warmstart -> CRN-tRSSA).

Takes pruned ODE candidates from Stage 3 (fixed discrete topology, 0% parameter
uncertainty) and tunes unlocked kinetic parameters to minimize excess intrinsic
stochastic noise above the oracle plant noise floor sigma_plant(t | u*) while
anchoring the mean response tightly to y_nom(t) from Stage 3.

Exports paired (theta_nom, theta_denoised) + 0%-uncertainty validation quantile
bands (p05..p95) for Stage 5 (pareto_audit.py & plot_results.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lib.closed_loop import ClosedLoopSimulator
from lib.metrics import compute_denoising_loss, evaluate_observables, score_circuit_ensemble
from lib.parts_lib import PartMatcher, load_parts_library
from lib.plant_autodiff import CompiledPlant, compile_plant_jax, compute_dtmax
from lib.sim_kernels import PlantSimulator, build_reference_trajectories
from lib.spec import (
    ControllerEdgeSpec,
    ControllerNodeSpec,
    ControllerSeedSpec,
    ControllerSequestrationSpec,
    ProblemSpec,
    load_and_validate_spec,
)
from lib.supergraph import (
    DEFAULT_ACTIVATE_GAIN,
    DEFAULT_SRNA_DEG_RATE,
    FixedTopologyMasks,
    RawSupergraphParams,
    SupergraphConstraints,
    SupergraphTopology,
    _compute_ctrl_rhs_and_actuators,
    build_seed_supergraph,
    init_params_from_seed,
    simulate_supergraph_ode,
    unpack_params,
)


# =============================================================================
# 1. SPEC & ORACLE LOADING HELPERS
# =============================================================================

def _load_spec(spec_path: Path, parts_lib: Optional[str]) -> ProblemSpec:
    if spec_path.suffix.lower() == ".json":
        return ProblemSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    return load_and_validate_spec(str(spec_path), base_parts_lib=parts_lib)


def _load_oracle_noise_floor(
    oracle_path: Optional[Path],
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
) -> Tuple[
    Dict[str, np.ndarray],
    Optional[Dict[str, np.ndarray]],
    Optional[Dict[str, np.ndarray]],
    Optional[Dict[str, Any]],
]:
    """
    Loads sigma_plant(t | u*) (zero-filled for LNA/denoising loss, None for scoring
    when unavailable), optional oracle_ode targets y*(t), and oracle cell_failure
    baseline from Stage 2 oracle_profile.json, aligning safely onto t_grid_min.
    """
    zeros = {t.name: np.zeros_like(t_grid_min, dtype=np.float64) for t in spec.objective.targets}
    if oracle_path is None or not oracle_path.exists():
        return zeros, None, None, None

    data = json.loads(oracle_path.read_text(encoding="utf-8"))
    t_ora = np.asarray(data.get("t_grid_min", []), dtype=np.float64)

    def _align(raw_arr: Any) -> np.ndarray:
        vals = np.asarray(raw_arr, dtype=np.float64)
        if t_ora.size == vals.size and t_ora.size > 1:
            if t_ora.size == t_grid_min.size and np.allclose(t_ora, t_grid_min, atol=1e-6):
                return vals
            return np.interp(t_grid_min, t_ora, vals)
        if vals.size == t_grid_min.size:
            return vals
        return np.interp(
            np.linspace(0.0, 1.0, len(t_grid_min)),
            np.linspace(0.0, 1.0, max(vals.size, 1)),
            vals,
        )

    plant_stds_loss: Dict[str, np.ndarray] = {}
    real_oracle_stds: Dict[str, np.ndarray] = {}
    oracle_targets: Dict[str, np.ndarray] = {}

    rssa_tgts = (data.get("oracle_rssa") or {}).get("targets") or {}
    ode_tgts = (data.get("oracle_ode") or {}).get("targets") or {}

    for tgt in spec.objective.targets:
        name = tgt.name
        if name in rssa_tgts and "obs_std_traj" in rssa_tgts[name]:
            aligned = np.maximum(_align(rssa_tgts[name]["obs_std_traj"]), 0.0)
            plant_stds_loss[name] = aligned
            real_oracle_stds[name] = aligned
        else:
            plant_stds_loss[name] = np.zeros_like(t_grid_min, dtype=np.float64)

        src_tgt = ode_tgts.get(name) or rssa_tgts.get(name) or {}
        if "obs_mean_traj" in src_tgt:
            oracle_targets[name] = _align(src_tgt["obs_mean_traj"])

    n_t = len(spec.objective.targets)
    oracle_failure = (data.get("oracle_rssa") or {}).get("cell_failure")
    return (
        plant_stds_loss,
        real_oracle_stds if len(real_oracle_stds) == n_t else None,
        oracle_targets if len(oracle_targets) == n_t else None,
        oracle_failure,
    )


def _circuit_dict_to_seed_spec(circuit_dict: Dict[str, Any]) -> ControllerSeedSpec:
    """
    Converts a pruned Stage 3 circuit dict into a ControllerSeedSpec where topology
    is frozen (lock='topology') and any pre-existing lock='all' elements stay locked.
    """
    nodes = [
        ControllerNodeSpec(
            id=str(nd["id"]),
            family=str(nd["family"]),
            tau_min=float(nd["tau_min"]),
            alpha_0=float(nd["alpha_0"]),
            alpha_max=float(nd["alpha_max"]),
            w_tx=float(nd["w_tx"]) if nd.get("w_tx") is not None else None,
            w_tl=float(nd["w_tl"]) if nd.get("w_tl") is not None else None,
            part_id=nd.get("part_id"),
            tf_family=nd.get("tf_family"),
            lock="all" if str(nd.get("lock") or "").lower() == "all" else "topology",
            layer_id=int(nd.get("layer_id", 0)),
        )
        for nd in (circuit_dict.get("nodes") or [])
    ]
    edges = [
        ControllerEdgeSpec(
            source=str(e["source"]),
            target=str(e["target"]),
            mode=str(e.get("mode", "activate")),
            k_half=float(e["k_half"]),
            hill_n=float(e["hill_n"]),
            part_id=e.get("part_id"),
            lock="all" if str(e.get("lock") or "").lower() == "all" else "topology",
        )
        for e in (circuit_dict.get("edges") or [])
    ]
    seqs = [
        ControllerSequestrationSpec(
            species_a=str(s.get("node_a") or s.get("species_a")),
            species_b=str(s.get("node_b") or s.get("species_b")),
            k_seq=float(s["k_seq"]),
            lock="all" if str(s.get("lock") or "").lower() == "all" else "topology",
        )
        for s in (circuit_dict.get("sequestration") or [])
    ]
    return ControllerSeedSpec(nodes=nodes, edges=edges, sequestration=seqs)


def _extract_sensor_scales(spec: ProblemSpec, plant_sim: PlantSimulator, t_grid_min: np.ndarray) -> Dict[str, float]:
    ol = plant_sim.simulate_ode(t_grid_min)
    sp_idx = spec.species_index()
    scales: Dict[str, float] = {}
    for s_name in spec.interface.sensors:
        idx = sp_idx[s_name]
        vals = ol.species[0, :, idx]
        scales[s_name] = max(float(np.percentile(vals, 95)), float(spec.species[idx].x0), 10.0)
    return scales


# =============================================================================
# 2. PHASE 4A: DIFFERENTIABLE LNA (CRANK-NICOLSON SDE COVARIANCE IN JAX)
# =============================================================================

def _build_lna_stoich_and_active_seq(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    fixed_masks: FixedTopologyMasks,
) -> Tuple[jnp.ndarray, Tuple[Tuple[int, int], ...]]:
    """
    Builds the full extended stoichiometry matrix S_full (D, R_total) matching
    exact discrete reactions in ClosedLoopSimulator:
      [plant_rxns | srna_degrade_acts | ctrl_syn | ctrl_deg | active_seq]
    """
    n_sp = plant.n_species
    n_n = topo.n_nodes
    D = n_sp + n_n

    cols: List[np.ndarray] = []
    # 1. Plant stoichiometry (plant.stoich_t has shape (n_sp, n_rxn))
    s_plant = np.asarray(plant.stoich_t, dtype=np.float64)
    for r in range(plant.n_reactions):
        col = np.zeros(D, dtype=np.float64)
        col[:n_sp] = s_plant[:, r]
        cols.append(col)

    # 2. sRNA degradation actuators
    for act in topo.actuators:
        if act["mode"] == "srna_degrade":
            col = np.zeros(D, dtype=np.float64)
            col[act["sp_idx"]] = -1.0
            cols.append(col)

    # 3. Controller synthesis (+1) and degradation (-1)
    for i in range(n_n):
        col = np.zeros(D, dtype=np.float64)
        col[n_sp + i] = 1.0
        cols.append(col)
    for i in range(n_n):
        col = np.zeros(D, dtype=np.float64)
        col[n_sp + i] = -1.0
        cols.append(col)

    # 4. Active sequestration pairs
    ks_mask = np.asarray(fixed_masks.k_seq_mask)
    active_seq: List[Tuple[int, int]] = []
    for i in range(n_n):
        for j in range(i + 1, n_n):
            if ks_mask[i, j] > 0.5:
                active_seq.append((i, j))
                col = np.zeros(D, dtype=np.float64)
                col[n_sp + i] = -1.0
                col[n_sp + j] = -1.0
                cols.append(col)

    S_full = np.stack(cols, axis=1) if cols else np.zeros((D, 0), dtype=np.float64)
    return jnp.asarray(S_full, dtype=jnp.float64), tuple(active_seq)


def _eval_full_propensities_per_min_jax(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    p: Dict[str, jnp.ndarray],
    t_min: jnp.ndarray,
    y_ext: jnp.ndarray,
    active_seq: Tuple[Tuple[int, int], ...],
) -> jnp.ndarray:
    """Differentiable reaction propensity vector a(t, y) in 1/min."""
    n_sp = plant.n_species
    n_n = topo.n_nodes
    n_rxn = plant.n_reactions

    y_pos = jnp.maximum(y_ext, 0.0)
    x_p = y_pos[:n_sp]
    c_n = y_pos[n_sp:]

    w_tx_eff = topo.w_tx_ctrl * p["node_alive"]
    w_tl_eff = topo.w_tl_ctrl * p["node_alive"]
    phi_tx, phi_tl, mu_h = plant.compute_host_bus(x_p, c_n, w_tx_eff, w_tl_eff)

    # Compute actuator signals and node drives via exact supergraph helper
    _, u_act = _compute_ctrl_rhs_and_actuators(plant, topo, p, x_p, c_n, phi_tx, phi_tl, mu_h)

    # 1. Plant reactions
    rates_h = plant.eval_rxn_rates_per_h(t_min, x_p, phi_tx, phi_tl, mu_h)
    act_mult = jnp.ones((n_rxn,), dtype=jnp.float64)
    rep_mult = jnp.ones((n_rxn,), dtype=jnp.float64)
    srna_act_props: List[jnp.ndarray] = []
    for ai, act in enumerate(topo.actuators):
        if act["mode"] == "activate":
            act_mult = act_mult.at[act["rxn_idx"]].add(topo.activate_gain * u_act[ai])
        elif act["mode"] == "repress":
            rep_mult = rep_mult.at[act["rxn_idx"]].multiply(jnp.clip(1.0 - u_act[ai], 0.0, 1.0))
        elif act["mode"] == "srna_degrade":
            srna_act_props.append((topo.srna_deg_rate / 60.0) * u_act[ai] * x_p[act["sp_idx"]])

    a_plant = jnp.maximum(rates_h, 0.0) * act_mult * rep_mult / 60.0
    parts: List[jnp.ndarray] = [a_plant]
    if srna_act_props:
        parts.append(jnp.stack(srna_act_props, axis=0))

    # 2. Controller synthesis & degradation
    if n_n > 0:
        src_vals = jnp.concatenate([x_p[topo.sensor_species_idx], c_n], axis=0)
        log_src = jnp.log(jnp.maximum(src_vals, 0.0) + 1e-8)[:, None]
        z_plus = jnp.clip(p["n_plus"][:, :n_n] * (log_src - p["log_k_plus"][:, :n_n]), -50.0, 50.0)
        z_minus = jnp.clip(p["n_minus"][:, :n_n] * (log_src - p["log_k_minus"][:, :n_n]), -50.0, 50.0)
        h_plus = jax.nn.sigmoid(z_plus)
        h_minus = jax.nn.sigmoid(-z_minus)
        f_plus = 1.0 - p["w_plus"][:, :n_n] + p["w_plus"][:, :n_n] * h_plus
        f_minus = 1.0 - p["w_minus"][:, :n_n] + p["w_minus"][:, :n_n] * h_minus
        drives = jnp.prod(f_plus, axis=0) * jnp.prod(f_minus, axis=0)

        is_srna = topo.is_srna_mask
        syn_res = phi_tx * (is_srna + (1.0 - is_srna) * phi_tl)
        syn_min = (p["alpha_0"] + p["alpha_max"] * drives) * syn_res * p["node_alive"] / 60.0

        gamma_h = 60.0 * jnp.log(2.0) / p["tau_min"]
        srna_sum = jnp.sum(is_srna * c_n)
        rnase_sat = 1.0 + srna_sum / jnp.maximum(plant.k_rnase_saturation, 1e-6)
        deg_factor = is_srna * (gamma_h / rnase_sat + mu_h) + (1.0 - is_srna) * (gamma_h + mu_h)
        deg_min = jnp.maximum(deg_factor * c_n, 0.0) * p["node_alive"] / 60.0
        parts.append(syn_min)
        parts.append(deg_min)

    # 3. Sequestration
    if active_seq:
        seq_list = [p["k_seq_mat"][i, j] * c_n[i] * c_n[j] / 60.0 for (i, j) in active_seq]
        parts.append(jnp.stack(seq_list, axis=0))

    return jnp.maximum(jnp.concatenate(parts, axis=0), 0.0)


def simulate_lna_jax(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    constraints: SupergraphConstraints,
    t_grid_min: jnp.ndarray,
    dtmax: float,
    S_full: jnp.ndarray,
    active_seq: Tuple[Tuple[int, int], ...],
    substeps: int = 2,
) -> Dict[str, Any]:
    """
    Computes differentiable mean trajectory y(t) and LNA observable std sigma_LNA(t)
    using Kvaerno5 for the mean ODE + strictly PSD Crank-Nicolson SDE covariance
    propagation along the trajectory.
    """
    # Build subdivided time grid for smooth Lyapunov propagation
    t_np = np.asarray(t_grid_min, dtype=np.float64)
    n_grid = len(t_np)
    if substeps > 1:
        t_fine_list = [t_np[0]]
        for k in range(n_grid - 1):
            ta, tb = t_np[k], t_np[k + 1]
            for s in range(1, substeps + 1):
                t_fine_list.append(ta + (tb - ta) * (s / substeps))
        t_fine = jnp.asarray(t_fine_list, dtype=jnp.float64)
    else:
        t_fine = t_grid_min

    sim = simulate_supergraph_ode(
        plant=plant,
        topo=topo,
        raw=raw,
        t_grid_min=t_fine,
        dtmax=dtmax,
        fixed_masks=fixed_masks,
        constraints=constraints,
        rtol=1e-4,
        atol=1e-6,
    )
    p = sim["params"]
    y_fine = jnp.concatenate([sim["x_traj"], sim["c_traj"]], axis=1)  # (N_fine, D)
    D = y_fine.shape[1]
    eye_D = jnp.eye(D, dtype=jnp.float64)

    def prop_fn(t_s: jnp.ndarray, y_s: jnp.ndarray) -> jnp.ndarray:
        return _eval_full_propensities_per_min_jax(plant, topo, p, t_s, y_s, active_seq)

    def drift_fn(t_s: jnp.ndarray, y_s: jnp.ndarray) -> jnp.ndarray:
        return S_full @ prop_fn(t_s, y_s)

    def jac_and_diff(t_s: jnp.ndarray, y_s: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        a_s = prop_fn(t_s, y_s)
        J_s = jax.jacfwd(lambda y_: drift_fn(t_s, y_))(y_s)
        B_s = (S_full * a_s[None, :]) @ S_full.T
        return J_s, B_s

    J_all, B_all = jax.vmap(jac_and_diff)(t_fine, y_fine)
    dt_steps = t_fine[1:] - t_fine[:-1]
    J_mids = 0.5 * (J_all[:-1] + J_all[1:])
    B_mids = 0.5 * (B_all[:-1] + B_all[1:])

    def cn_step(sigma: jnp.ndarray, inputs: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]):
        h, J_m, B_m = inputs
        L = eye_D - 0.5 * h * J_m
        R = eye_D + 0.5 * h * J_m
        # Solve L M = R and L Q_tmp = B_m; stabilize if L is ever ill-conditioned
        M = jnp.linalg.solve(L + 1e-12 * eye_D, R)
        tmp = jnp.linalg.solve(L + 1e-12 * eye_D, B_m)
        Q = jnp.linalg.solve(L + 1e-12 * eye_D, tmp.T).T
        sigma_next = M @ sigma @ M.T + h * Q
        sigma_next = 0.5 * (sigma_next + sigma_next.T)
        sigma_next = jnp.where(jnp.isfinite(sigma_next), jnp.clip(sigma_next, -1e10, 1e10), 0.0)
        return sigma_next, sigma_next

    sigma0 = jnp.zeros((D, D), dtype=jnp.float64)
    _, sigma_rest = jax.lax.scan(cn_step, sigma0, (dt_steps, J_mids, B_mids))
    sigma_fine = jnp.concatenate([sigma0[None, :, :], sigma_rest], axis=0)

    # Subsample back to output t_grid_min
    idx_out = jnp.arange(0, len(t_fine), substeps)
    y_out = y_fine[idx_out]
    x_out = sim["x_traj"][idx_out]
    c_out = sim["c_traj"][idx_out]
    phi_tx_out = sim["phi_tx"][idx_out]
    phi_tl_out = sim["phi_tl"][idx_out]
    mu_out = sim["mu_h"][idx_out]
    sigma_out = sigma_fine[idx_out]

    w_tx_eff = topo.w_tx_ctrl * p["node_alive"]
    w_tl_eff = topo.w_tl_ctrl * p["node_alive"]

    # Evaluate observables and their analytical gradients wrt full state y = [x, c]
    def eval_obs_vec(t_s: jnp.ndarray, y_s: jnp.ndarray) -> jnp.ndarray:
        y_pos = jnp.maximum(y_s, 0.0)
        xp = y_pos[:plant.n_species]
        cn = y_pos[plant.n_species:]
        ptx, ptl, mh = plant.compute_host_bus(xp, cn, w_tx_eff, w_tl_eff)
        obs_d = plant.eval_observables_traj(t_s[None], xp[None, :], ptx[None], ptl[None], mh[None])
        return jnp.stack([obs_d[name][0] for name in plant.target_names], axis=0)

    obs_means = jax.vmap(eval_obs_vec)(t_grid_min, y_out).T  # (n_targets, n_grid)
    obs_jacs = jax.vmap(lambda t_s, y_s: jax.jacrev(lambda y_: eval_obs_vec(t_s, y_))(y_s))(
        t_grid_min, y_out
    )  # (n_grid, n_targets, D)

    # Variance of observable m at grid point k: g_{k,m}^T Sigma_k g_{k,m}
    obs_vars = jnp.einsum("kmi,kij,kmj->mk", obs_jacs, sigma_out, obs_jacs)
    obs_stds = jnp.sqrt(jnp.maximum(obs_vars, 0.0) + 1e-12)

    ok = sim["ok"] & jnp.all(jnp.isfinite(obs_stds)) & jnp.all(jnp.isfinite(obs_means))
    return {
        "ok": ok,
        "params": p,
        "obs_means": obs_means,
        "obs_stds": obs_stds,
        "x_traj": x_out,
        "c_traj": c_out,
        "phi_tx": phi_tx_out,
        "phi_tl": phi_tl_out,
        "mu_h": mu_out,
    }


def run_lna_warmstart(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    raw_init: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    constraints: SupergraphConstraints,
    t_grid_j: jnp.ndarray,
    nom_means_j: jnp.ndarray,
    ref_scales_j: jnp.ndarray,
    plant_stds_j: jnp.ndarray,
    dtmax: float,
    track_anchor_weight: float,
    burden_weight: float,
    n_steps: int = 80,
    lr: float = 0.04,
    part_matcher: Optional[PartMatcher] = None,
    k_bound_weight: float = 0.0,
    k_bound_margin: float = 0.0,
) -> Tuple[RawSupergraphParams, Dict[str, Any]]:
    """Gradient-based LNA denoising warmstart in JAX."""
    t0 = time.perf_counter()
    S_full, active_seq = _build_lna_stoich_and_active_seq(plant, topo, fixed_masks)
    dt_grid = float(np.median(np.diff(np.asarray(t_grid_j)))) if len(t_grid_j) > 1 else 2.5
    substeps = max(1, min(4, int(math.ceil(dt_grid / 1.5))))

    weights_j = jnp.asarray([plant.target_weights[name] for name in plant.target_names], dtype=jnp.float64)
    eps_j = jnp.maximum(0.02 * ref_scales_j, 1e-6)[:, None]

    use_k_bound = (part_matcher is not None) and (float(k_bound_weight) > 0.0)
    if use_k_bound:
        log_k_lo_np, mask_p_np, mask_m_np = part_matcher.build_supergraph_log_k_bounds(
            topo=topo,
            fixed_masks=fixed_masks,
            constraints=constraints,
            log_margin=float(k_bound_margin),
        )
        log_k_lo_j = jnp.asarray(log_k_lo_np, dtype=jnp.float64)
        mask_p_j = jnp.asarray(mask_p_np, dtype=jnp.float64)
        mask_m_j = jnp.asarray(mask_m_np, dtype=jnp.float64)
    else:
        log_k_lo_j = jnp.zeros((topo.n_src, topo.n_dst), dtype=jnp.float64)
        mask_p_j = jnp.zeros((topo.n_src, topo.n_dst), dtype=jnp.float64)
        mask_m_j = jnp.zeros((topo.n_src, topo.n_dst), dtype=jnp.float64)

    def lna_loss_fn(
        r: RawSupergraphParams,
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        res = simulate_lna_jax(
            plant=plant,
            topo=topo,
            raw=r,
            fixed_masks=fixed_masks,
            constraints=constraints,
            t_grid_min=t_grid_j,
            dtmax=dtmax,
            S_full=S_full,
            active_seq=active_seq,
            substeps=substeps,
        )
        # Smooth excess noise above sigma_plant(t)
        diff = res["obs_stds"] - plant_stds_j
        beta = 6.0 / eps_j
        smooth_pos = jax.nn.softplus(beta * diff) / beta
        excess_curve = smooth_pos / (plant_stds_j + eps_j)
        excess_loss = jnp.sum(weights_j * jnp.mean(excess_curve, axis=1))

        # Exact hard-ReLU diagnostic excess for reporting
        hard_excess = jnp.sum(weights_j * jnp.mean(jnp.maximum(diff, 0.0) / (plant_stds_j + eps_j), axis=1))

        # Anchor mean trajectory to Stage 3 nominal y_nom(t)
        anchor_err = (res["obs_means"] - nom_means_j) / ref_scales_j[:, None]
        anchor_mse = jnp.sum(weights_j * jnp.mean(anchor_err ** 2, axis=1))

        burden = jnp.mean(1.0 - res["phi_tl"])

        # Safety ceilings & ribosome floor
        safety = jnp.asarray(0.0, dtype=jnp.float64)
        for sp_i, ceil_val in plant.safety_ceilings:
            exc = jnp.maximum(0.0, (res["x_traj"][:, sp_i] - ceil_val) / max(ceil_val, 1.0))
            safety = safety + jnp.mean(exc ** 2)
        if plant.min_free_ribosomes > 0.0:
            rib_exc = jnp.maximum(0.0, (plant.min_free_ribosomes - res["phi_tl"]) / plant.min_free_ribosomes)
            safety = safety + jnp.mean(rib_exc ** 2)

        loss_k_bound = jnp.asarray(0.0, dtype=jnp.float64)
        if use_k_bound:
            p_cur = res["params"]
            pen_kp = (jnp.maximum(0.0, log_k_lo_j - p_cur["log_k_plus"]) ** 2) * mask_p_j
            pen_km = (jnp.maximum(0.0, log_k_lo_j - p_cur["log_k_minus"]) ** 2) * mask_m_j
            loss_k_bound = float(k_bound_weight) * (jnp.sum(pen_kp) + jnp.sum(pen_km))

        total = (
            excess_loss
            + float(track_anchor_weight) * anchor_mse
            + float(burden_weight) * burden
            + 20.0 * safety
            + loss_k_bound
        )
        total = jnp.where(res["ok"] & jnp.isfinite(total), total, jnp.asarray(1e4, dtype=jnp.float64))
        return total, (res["ok"], hard_excess, anchor_mse, burden, loss_k_bound)

    val_and_grad = jax.jit(jax.value_and_grad(lna_loss_fn, has_aux=True))

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.1)
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))
    opt_state = optimizer.init(raw_init)

    raw_cur = raw_init
    (init_loss, (init_ok, init_ex, init_anc, init_bur, init_kpen)), _ = val_and_grad(raw_cur)
    best_raw = raw_cur
    best_loss = float(init_loss) if bool(init_ok) else 1e9
    best_excess = float(init_ex) if bool(init_ok) else 1e9
    best_anchor = float(init_anc) if bool(init_ok) else 1e9
    best_kpen = float(init_kpen) if bool(init_ok) else 1e9

    for _ in range(n_steps):
        (loss_v, (ok_v, ex_v, anc_v, _, kpen_v)), grads = val_and_grad(raw_cur)
        lv = float(loss_v)
        if bool(ok_v) and math.isfinite(lv) and lv < best_loss:
            best_loss = lv
            best_excess = float(ex_v)
            best_anchor = float(anc_v)
            best_kpen = float(kpen_v)
            best_raw = raw_cur
        # Sanitize any non-finite grads
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
        updates, opt_state = optimizer.update(grads, opt_state, raw_cur)
        raw_cur = optax.apply_updates(raw_cur, updates)

    # Final check on last iterate
    (loss_v, (ok_v, ex_v, anc_v, _, kpen_v)), _ = val_and_grad(raw_cur)
    lv = float(loss_v)
    if bool(ok_v) and math.isfinite(lv) and lv < best_loss:
        best_loss = lv
        best_excess = float(ex_v)
        best_anchor = float(anc_v)
        best_kpen = float(kpen_v)
        best_raw = raw_cur

    summary = {
        "used": True,
        "steps": int(n_steps),
        "substeps": int(substeps),
        "initial_loss": float(init_loss),
        "best_loss": float(best_loss),
        "initial_excess_lna": float(init_ex),
        "best_excess_lna": float(best_excess),
        "best_anchor_mse_lna": float(best_anchor),
        "initial_k_bound_pen": float(init_kpen),
        "best_k_bound_pen": float(best_kpen),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return best_raw, summary


# =============================================================================
# 3. PHASE 4B: ACTIVE PARAMETER VECTOR & CRN-tRSSA REFINEMENT
# =============================================================================

def _extract_free_param_specs(
    topo: SupergraphTopology,
    fixed_masks: FixedTopologyMasks,
    constraints: SupergraphConstraints,
) -> List[Tuple[str, Tuple[int, ...]]]:
    """
    Lists every active, unlocked kinetic coordinate in RawSupergraphParams.
    Topology weights and lock=='all' kinetics are strictly excluded.
    """
    free: List[Tuple[str, Tuple[int, ...]]] = []
    alive = np.asarray(fixed_masks.node_alive)
    wp = np.asarray(fixed_masks.w_plus)
    wm = np.asarray(fixed_masks.w_minus)
    ks = np.asarray(fixed_masks.k_seq_mask)

    def _lock(*names: str, shape: Tuple[int, ...]) -> np.ndarray:
        for nm in names:
            if hasattr(constraints, nm):
                return np.asarray(getattr(constraints, nm), dtype=np.float64)
        return np.zeros(shape, dtype=np.float64)

    l_tau = _lock("lock_tau", "lock_tau_min", shape=(topo.n_nodes,))
    l_a0 = _lock("lock_alpha_0", "lock_a0", shape=(topo.n_nodes,))
    l_am = _lock("lock_alpha_max", "lock_am", shape=(topo.n_nodes,))
    l_kp = _lock("lock_log_k_plus", "lock_k_plus", "lock_kp", "lock_edge_plus", shape=(topo.n_src, topo.n_dst))
    l_km = _lock("lock_log_k_minus", "lock_k_minus", "lock_km", "lock_edge_minus", shape=(topo.n_src, topo.n_dst))
    l_np = _lock("lock_n_plus", "lock_np", "lock_edge_plus", shape=(topo.n_src, topo.n_dst))
    l_nm = _lock("lock_n_minus", "lock_nm", "lock_edge_minus", shape=(topo.n_src, topo.n_dst))
    l_ks = _lock("lock_k_seq", "lock_seq", shape=(topo.n_nodes, topo.n_nodes))

    for i in range(topo.n_nodes):
        if alive[i] <= 0.5:
            continue
        if l_tau[i] <= 0.5:
            free.append(("raw_tau", (i,)))
        if l_a0[i] <= 0.5:
            free.append(("raw_alpha_0", (i,)))
        if l_am[i] <= 0.5:
            free.append(("raw_alpha_max", (i,)))

    for si in range(topo.n_src):
        for di in range(topo.n_dst):
            if wp[si, di] > 0.5:
                if l_kp[si, di] <= 0.5:
                    free.append(("raw_log_k_plus", (si, di)))
                if l_np[si, di] <= 0.5:
                    free.append(("raw_n_plus", (si, di)))
            if wm[si, di] > 0.5:
                if l_km[si, di] <= 0.5:
                    free.append(("raw_log_k_minus", (si, di)))
                if l_nm[si, di] <= 0.5:
                    free.append(("raw_n_minus", (si, di)))

    for i in range(topo.n_nodes):
        for j in range(i + 1, topo.n_nodes):
            if ks[i, j] > 0.5 and l_ks[i, j] <= 0.5:
                free.append(("raw_k_seq", (i, j)))

    return free


def _raw_to_vec(raw: RawSupergraphParams, free_specs: List[Tuple[str, Tuple[int, ...]]]) -> np.ndarray:
    vals = []
    for field_name, idx in free_specs:
        arr = np.asarray(getattr(raw, field_name), dtype=np.float64)
        vals.append(float(arr[idx]))
    return np.asarray(vals, dtype=np.float64)


def _vec_to_raw(
    base_raw: RawSupergraphParams,
    vec: np.ndarray,
    free_specs: List[Tuple[str, Tuple[int, ...]]],
    clip_logit: float = 8.0,
) -> RawSupergraphParams:
    arrays = {
        name: np.array(getattr(base_raw, name), dtype=np.float64, copy=True)
        for name in (
            "raw_tau",
            "raw_alpha_0",
            "raw_alpha_max",
            "logit_w_plus",
            "logit_w_minus",
            "srna_null_logit",
            "raw_log_k_plus",
            "raw_log_k_minus",
            "raw_n_plus",
            "raw_n_minus",
            "raw_k_seq",
        )
    }
    for val, (field_name, idx) in zip(vec, free_specs):
        v_clipped = float(np.clip(val, -clip_logit, clip_logit))
        arrays[field_name][idx] = v_clipped
        if field_name == "raw_k_seq" and len(idx) == 2:
            arrays[field_name][idx[1], idx[0]] = v_clipped

    return RawSupergraphParams(**{k: jnp.asarray(v, dtype=jnp.float64) for k, v in arrays.items()})


def _raw_to_circuit_dict(
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    constraints: SupergraphConstraints,
    base_circuit: Dict[str, Any],
) -> Dict[str, Any]:
    p = unpack_params(topo, raw, fixed_masks=fixed_masks, constraints=constraints)
    tau = np.asarray(p["tau_min"], dtype=np.float64)
    a0 = np.asarray(p["alpha_0"], dtype=np.float64)
    am = np.asarray(p["alpha_max"], dtype=np.float64)
    kp = np.exp(np.asarray(p["log_k_plus"], dtype=np.float64))
    km = np.exp(np.asarray(p["log_k_minus"], dtype=np.float64))
    np_arr = np.asarray(p["n_plus"], dtype=np.float64)
    nm_arr = np.asarray(p["n_minus"], dtype=np.float64)
    k_seq_mat = np.asarray(p["k_seq_mat"], dtype=np.float64)

    node_idx = {nd.id: i for i, nd in enumerate(topo.nodes)}
    src_idx = {s: i for i, s in enumerate(topo.masks.sources)}
    dst_idx = {d: i for i, d in enumerate(topo.masks.targets)}

    out = copy.deepcopy(base_circuit)
    for nd in out.get("nodes") or []:
        i = node_idx[str(nd["id"])]
        nd["tau_min"] = float(tau[i])
        nd["alpha_0"] = float(a0[i])
        nd["alpha_max"] = float(am[i])

    for e in out.get("edges") or []:
        si = src_idx[str(e["source"])]
        di = dst_idx[str(e["target"])]
        if str(e.get("mode", "activate")).lower() == "activate":
            e["k_half"] = float(kp[si, di])
            e["hill_n"] = float(np_arr[si, di])
        else:
            e["k_half"] = float(km[si, di])
            e["hill_n"] = float(nm_arr[si, di])

    for s in out.get("sequestration") or []:
        na = str(s.get("node_a") or s.get("species_a"))
        nb = str(s.get("node_b") or s.get("species_b"))
        s["k_seq"] = float(k_seq_mat[node_idx[na], node_idx[nb]])

    return out


def _eval_circuit_trssa_denoising(
    spec: ProblemSpec,
    cl_sim: ClosedLoopSimulator,
    circuit_dict: Dict[str, Any],
    t_grid_min: np.ndarray,
    nom_means: Dict[str, np.ndarray],
    plant_stds: Dict[str, np.ndarray],
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    oracle_targets: Optional[Dict[str, np.ndarray]],
    oracle_failure_baseline: Optional[Dict[str, Any]],
    n_cells: int,
    seed: int,
    track_anchor_weight: float,
    burden_weight: float,
    include_quantiles: bool = False,
    oracle_stds_score: Optional[Dict[str, np.ndarray]] = None,
    part_matcher: Optional[PartMatcher] = None,
    k_bound_weight: float = 0.0,
    k_bound_margin: float = 0.0,
) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
    """
    Runs a 0%-parameter-uncertainty windowed CRN-tRSSA ensemble and computes
    unified denoising loss + full score_circuit_ensemble report.
    """
    sim = cl_sim.simulate_trssa_ensemble(
        circuit=circuit_dict,
        t_grid_min=t_grid_min,
        n_cells=n_cells,
        seed=seed,
        plant_uncertainty=0.0,
        ctrl_uncertainty=0.0,
        use_crn=True,
        warmstart_x0=True,
    )
    n_plant = cl_sim.n_plant
    plant_sp = sim.species[:, :, :n_plant]
    obs = evaluate_observables(spec, t_grid_min, plant_sp, sim.phi_tx, sim.phi_tl, sim.mu_per_h)
    ctrl_means = {k: np.mean(v, axis=0) for k, v in obs.items()}
    ctrl_stds = {k: np.std(v, axis=0) for k, v in obs.items()}
    burden_mean = float(np.mean(1.0 - sim.phi_tl))

    d_loss = compute_denoising_loss(
        ctrl_means=ctrl_means,
        ctrl_stds=ctrl_stds,
        nom_means=nom_means,
        plant_stds=plant_stds,
        burden_mean=burden_mean,
        spec=spec,
        track_anchor_weight=track_anchor_weight,
        burden_weight=burden_weight,
    )

    full_metrics = score_circuit_ensemble(
        spec=spec,
        t_grid_min=t_grid_min,
        species=plant_sp,
        phi_tx=sim.phi_tx,
        phi_tl=sim.phi_tl,
        mu_per_h=sim.mu_per_h,
        ref_curves=ref_curves,
        oracle_targets=oracle_targets,
        oracle_stds=oracle_stds_score,
        oracle_failure_baseline=oracle_failure_baseline,
        circuit_dict=circuit_dict,
    )
    k_bound_pen = (
        part_matcher.circuit_k_half_penalty(
            circuit_dict,
            k_low_weight=float(k_bound_weight),
            log_margin=float(k_bound_margin),
        )
        if (part_matcher is not None and float(k_bound_weight) > 0.0)
        else 0.0
    )
    # Include safety & library k_half realizability penalties
    total_obj = float(d_loss["total"]) + 20.0 * float(full_metrics["safety_loss"]) + float(k_bound_pen)
    d_loss["safety_loss"] = float(full_metrics["safety_loss"])
    d_loss["k_half_bound_penalty"] = float(k_bound_pen)
    d_loss["total_with_safety"] = total_obj

    if include_quantiles:
        q_bands: Dict[str, Dict[str, List[float]]] = {}
        for t_name, arr in obs.items():
            q_bands[t_name] = {
                "p05": np.percentile(arr, 5, axis=0).tolist(),
                "p25": np.percentile(arr, 25, axis=0).tolist(),
                "p50": np.percentile(arr, 50, axis=0).tolist(),
                "p75": np.percentile(arr, 75, axis=0).tolist(),
                "p95": np.percentile(arr, 95, axis=0).tolist(),
            }
        full_metrics["quantile_bands"] = q_bands
        full_metrics["sim_metadata"] = sim.metadata

    return total_obj, d_loss, full_metrics


def run_crn_trssa_refinement(
    spec: ProblemSpec,
    cl_sim: ClosedLoopSimulator,
    topo: SupergraphTopology,
    raw_start: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    constraints: SupergraphConstraints,
    base_circuit: Dict[str, Any],
    free_specs: List[Tuple[str, Tuple[int, ...]]],
    t_grid_min: np.ndarray,
    nom_means: Dict[str, np.ndarray],
    plant_stds: Dict[str, np.ndarray],
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    oracle_targets: Optional[Dict[str, np.ndarray]],
    oracle_failure_baseline: Optional[Dict[str, Any]],
    start_loss: float,
    crn_cells: int,
    crn_seed: int,
    max_evals: int,
    track_anchor_weight: float,
    burden_weight: float,
    opt_seed: int = 101,
    oracle_stds_score: Optional[Dict[str, np.ndarray]] = None,
    part_matcher: Optional[PartMatcher] = None,
    k_bound_weight: float = 0.0,
    k_bound_margin: float = 0.0,
) -> Tuple[RawSupergraphParams, float, int]:
    """
    Antithetic Adaptive (1+2)-ES with coordinate probes on free kinetic parameters
    using fixed-seed CRN-tRSSA. Monotonically non-worsening.
    """
    d = len(free_specs)
    if d == 0 or max_evals <= 0:
        return raw_start, start_loss, 0

    rng = np.random.default_rng(opt_seed)
    best_vec = _raw_to_vec(raw_start, free_specs)
    best_raw = raw_start
    best_loss = float(start_loss)
    sigma = 0.30
    n_evals = 0
    step_idx = 0

    while n_evals < max_evals:
        # Alternate single-coordinate probes (high leverage on burstiness/gain) and random directions
        if step_idx % 3 == 0:
            coord = (step_idx // 3) % d
            direction = np.zeros(d, dtype=np.float64)
            direction[coord] = 1.0
        else:
            direction = rng.normal(0.0, 1.0, size=d)
            norm = float(np.linalg.norm(direction))
            if norm > 1e-12:
                direction /= norm

        improved = False
        for sign in (1.0, -1.0):
            if n_evals >= max_evals:
                break
            cand_vec = best_vec + sign * sigma * direction
            cand_raw = _vec_to_raw(best_raw, cand_vec, free_specs)
            cand_circ = _raw_to_circuit_dict(topo, cand_raw, fixed_masks, constraints, base_circuit)
            cand_loss, _, _ = _eval_circuit_trssa_denoising(
                spec=spec,
                cl_sim=cl_sim,
                circuit_dict=cand_circ,
                t_grid_min=t_grid_min,
                nom_means=nom_means,
                plant_stds=plant_stds,
                ref_curves=ref_curves,
                oracle_targets=oracle_targets,
                oracle_failure_baseline=oracle_failure_baseline,
                n_cells=crn_cells,
                seed=crn_seed,
                track_anchor_weight=track_anchor_weight,
                burden_weight=burden_weight,
                include_quantiles=False,
                oracle_stds_score=oracle_stds_score,
                part_matcher=part_matcher,
                k_bound_weight=k_bound_weight,
                k_bound_margin=k_bound_margin,
            )
            n_evals += 1
            if cand_loss + 1e-6 < best_loss:
                best_loss = cand_loss
                best_vec = _raw_to_vec(cand_raw, free_specs)
                best_raw = cand_raw
                improved = True
                break  # Greedy accept immediately saves an evaluation

        if improved:
            sigma = min(0.85, sigma * 1.18)
        else:
            sigma = max(0.035, sigma * 0.80)
        step_idx += 1

    return best_raw, best_loss, n_evals


# =============================================================================
# 4. REPORTING & CLI ENTRYPOINT
# =============================================================================

def _render_report(payload: Dict[str, Any]) -> str:
    lines = [
        f"# TRISMEGISTUS Stage 4 — Intrinsic Denoising Report: {payload['system_name']}",
        "",
        f"- **Design mode:** `{payload['design_mode']}` | **Denoising active:** `{payload['denoising_active']}`",
        f"- **LNA warmstart:** `{payload['config']['warmstart_lna']}` | **CRN cells:** `{payload['config']['crn_cells']}` | **Val cells:** `{payload['config']['val_cells']}`",
        f"- **Anchor weight:** `{payload['config']['track_anchor_weight']}` | **Elapsed:** {payload['elapsed_s']:.1f} s",
        "",
        "| Rank | Portfolio | Excess Noise (Pre → Post) | Δ Noise | Anchor MSE | Track MSE (Pre → Post) | Burden (Pre → Post) | Accepted |",
        "| ---: | :--- | :---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for c in payload["candidates"]:
        d = c["denoising_deltas"]
        p_str = f"{c['portfolio'].get('protein', 0)}P+{c['portfolio'].get('srna', 0)}S"
        ex_pre = d["excess_noise_pre"]
        ex_post = d["excess_noise_post"]
        red = d["excess_noise_reduction_pct"]
        lines.append(
            f"| #{c['rank']} | {p_str} | {ex_pre:.3f} → {ex_post:.3f} | {red:+.1f}% | "
            f"{d['anchor_mse_post']:.4f} | {d['tracking_mse_pre']:.4f} → {d['tracking_mse_post']:.4f} | "
            f"{d['burden_pre']:.3f} → {d['burden_post']:.3f} | {'yes' if c['denoising_accepted'] else 'kept nom'} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRISMEGISTUS Stage 4: Intrinsic Denoising (LNA + CRN-tRSSA)")
    p.add_argument("--spec", required=True, help="Path to YAML or validated JSON ProblemSpec")
    p.add_argument("--candidates", required=True, help="Path to Stage 3 candidates JSON")
    p.add_argument("--oracle", default=None, help="Path to Stage 2 oracle_profile.json")
    p.add_argument("--parts", default=None, help="Optional base parts library JSON")
    p.add_argument("--extra-parts", nargs="*", default=[], help="Optional custom parts overlay JSON/YAML")
    p.add_argument(
        "--k-bound-weight",
        type=float,
        default=None,
        help="Log-barrier weight for k_half below library minimum (default: 1.5 with --parts, else 0.0)",
    )
    p.add_argument(
        "--k-bound-margin",
        type=float,
        default=0.0,
        help="Log-space soft margin below library k_half minimum (default: 0.0)",
    )
    p.add_argument("--out-denoised", required=True, help="Output JSON path for paired (theta_nom, theta_denoised)")
    p.add_argument("--out-report", default=None, help="Optional Markdown report path")
    p.add_argument("--top-k", type=int, default=None, help="Override denoising.top_k_candidates")
    p.add_argument("--crn-cells", type=int, default=None, help="Override denoising.crn_cells")
    p.add_argument("--val-cells", type=int, default=None, help="Held-out 0%%-uncertainty validation cells")
    p.add_argument("--lna-steps", type=int, default=80, help="JAX LNA warmstart Adam steps")
    p.add_argument("--lna-lr", type=float, default=0.04, help="LNA Adam learning rate")
    p.add_argument("--trssa-evals", type=int, default=32, help="Max CRN-tRSSA refinement evaluations per candidate")
    p.add_argument("--track-anchor-weight", type=float, default=None, help="Override denoising.track_anchor_weight")
    p.add_argument("--burden-weight", type=float, default=0.2, help="Host burden weight in denoising loss")
    p.add_argument("--no-lna", action="store_true", help="Disable LNA warmstart")
    p.add_argument(
        "--skip-denoise",
        "--skip-denoising",
        dest="skip_denoise",
        action="store_true",
        help="Pass-through audit without optimization",
    )
    p.add_argument("--use-oracle-target", dest="use_oracle_target", action="store_true", default=None)
    p.add_argument("--no-use-oracle-target", dest="use_oracle_target", action="store_false")
    p.add_argument("--activate-gain", type=float, default=None, help="Override actuator activate gain")
    p.add_argument("--srna-deg-rate", type=float, default=None, help="Override sRNA degradation actuator rate (1/h)")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for CRN-tRSSA")
    return p.parse_args()


def main() -> int:
    t_start = time.perf_counter()
    args = parse_args()

    spec = _load_spec(Path(args.spec), args.parts)
    cand_payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    all_cands = list(cand_payload.get("candidates") or [])
    if not all_cands:
        raise ValueError(f"No candidates found in {args.candidates}")

    d_cfg = spec.interface.supergraph.denoising
    design_mode = str(spec.interface.design_mode)
    denoising_active = (
        (design_mode != "evaluate")
        and bool(d_cfg.enabled)
        and (not args.skip_denoise)
    )

    top_k = int(args.top_k if args.top_k is not None else d_cfg.top_k_candidates)
    crn_cells = int(args.crn_cells if args.crn_cells is not None else d_cfg.crn_cells)
    val_cells = int(args.val_cells if args.val_cells is not None else max(crn_cells, 32))
    warmstart_lna = bool(d_cfg.warmstart_lna) and (not args.no_lna) and denoising_active
    track_anchor_w = float(
        args.track_anchor_weight if args.track_anchor_weight is not None else d_cfg.track_anchor_weight
    )
    burden_w = float(args.burden_weight)

    # Inherit Stage 3 gains so ODE, LNA, and tRSSA share 100% identical physics
    s3_cfg = cand_payload.get("config") or {}
    activate_gain = float(
        args.activate_gain
        if args.activate_gain is not None
        else cand_payload.get("activate_gain", s3_cfg.get("activate_gain", DEFAULT_ACTIVATE_GAIN))
    )
    srna_deg_rate = float(
        args.srna_deg_rate
        if args.srna_deg_rate is not None
        else cand_payload.get("srna_deg_rate", s3_cfg.get("srna_deg_rate", DEFAULT_SRNA_DEG_RATE))
    )
    s3_use_oracle = cand_payload.get("use_oracle_target", s3_cfg.get("use_oracle_target"))
    use_oracle_target = bool(
        args.use_oracle_target
        if args.use_oracle_target is not None
        else (s3_use_oracle if s3_use_oracle is not None else False)
    )

    t_grid_min = np.asarray(
        cand_payload.get("t_grid_min")
        or all_cands[0].get("nominal_snapshot", {}).get("t_grid_min")
        or np.linspace(0.0, spec.objective.t_horizon_min, 144),
        dtype=np.float64,
    )
    t_grid_j = jnp.asarray(t_grid_min, dtype=jnp.float64)
    dtmax = compute_dtmax(t_grid_min)

    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(
        spec=spec,
        plant_sim=plant_sim,
        activate_gain=activate_gain,
        srna_deg_rate=srna_deg_rate,
    )
    plant_jax = compile_plant_jax(spec)
    ref_curves = build_reference_trajectories(spec, t_grid_min)
    sensor_scales = _extract_sensor_scales(spec, plant_sim, t_grid_min)

    oracle_path = Path(args.oracle) if args.oracle else None
    plant_stds, oracle_stds_score, raw_oracle_targets, oracle_failure_baseline = _load_oracle_noise_floor(
        oracle_path, spec, t_grid_min
    )
    oracle_targets = raw_oracle_targets if use_oracle_target else None
    plant_stds_j = jnp.stack(
        [jnp.asarray(plant_stds[t.name], dtype=jnp.float64) for t in spec.objective.targets], axis=0
    )

    part_matcher: Optional[PartMatcher] = None
    k_bound_weight = 0.0
    k_bound_margin = float(args.k_bound_margin)
    if args.parts:
        extra_paths = list(dict.fromkeys(
            str(p)
            for p in list(getattr(spec.interface.library, "extra_parts_lib", None) or [])
            + list(args.extra_parts or [])
            if p
        ))
        parts_lib_data = load_parts_library(args.parts, extra_paths=extra_paths)
        part_matcher = PartMatcher(
            parts_lib_data,
            pairing_mode=str(getattr(spec.interface.library, "pairing_mode", "prefer")),
            pin_parts=dict(getattr(spec.interface.library, "pin_parts", None) or {}),
            exclude_parts=list(getattr(spec.interface.library, "exclude_parts", None) or []),
        )
        k_bound_weight = float(args.k_bound_weight if args.k_bound_weight is not None else 1.5)
    elif args.k_bound_weight is not None and float(args.k_bound_weight) > 0.0:
        print(
            "[WARNING] --k-bound-weight > 0 specified without --parts; k_half barrier disabled.",
            file=sys.stderr,
        )

    selected_cands = all_cands[: max(1, top_k)]
    print(
        f"=== TRISMEGISTUS Stage 4: Intrinsic Denoising ({spec.name}) ===\n"
        f"Mode: {design_mode} | Active: {denoising_active} | Candidates: {len(selected_cands)} | "
        f"LNA: {warmstart_lna} ({args.lna_steps} steps) | CRN-tRSSA: {crn_cells} cells ({args.trssa_evals} evals) | "
        f"Gains: act={activate_gain}, srna_deg={srna_deg_rate} | k_bound_w={k_bound_weight}"
    )

    out_candidates: List[Dict[str, Any]] = []
    val_seed = int(args.seed) + 10_000

    for c_idx, cand in enumerate(selected_cands):
        c_t0 = time.perf_counter()
        theta_nom = copy.deepcopy(cand["circuit"])
        snap = cand.get("nominal_snapshot") or {}

        # Extract y_nom_means from Stage 3 snapshot (or compute via closed-loop ODE if absent)
        raw_nom_means = snap.get("y_nom_means")
        if raw_nom_means:
            nom_means = {
                t.name: np.asarray(raw_nom_means[t.name], dtype=np.float64)
                for t in spec.objective.targets
            }
        else:
            ode_sim = cl_sim.simulate_ode(theta_nom, t_grid_min)
            obs_ode = evaluate_observables(
                spec,
                t_grid_min,
                ode_sim.species[:, :, :plant_sim.n_species],
                ode_sim.phi_tx,
                ode_sim.phi_tl,
                ode_sim.mu_per_h,
            )
            nom_means = {t.name: obs_ode[t.name][0] for t in spec.objective.targets}

        nom_means_j = jnp.stack(
            [jnp.asarray(nom_means[t.name], dtype=jnp.float64) for t in spec.objective.targets], axis=0
        )
        ref_scales_j = jnp.asarray(
            [max(float(np.max(np.abs(nom_means[t.name]))), 1.0) for t in spec.objective.targets],
            dtype=jnp.float64,
        )

        # Build frozen-topology supergraph representation around theta_nom
        seed_spec = _circuit_dict_to_seed_spec(theta_nom)
        spec_tmp = copy.deepcopy(spec)
        spec_tmp.interface.controller = seed_spec
        topo, constraints, _b3, _b4 = build_seed_supergraph(
            spec=spec_tmp,
            plant=plant_jax,
            sensor_scales=sensor_scales,
            activate_gain=activate_gain,
            srna_deg_rate=srna_deg_rate,
            force_lock_all=False,
        )
        fixed_masks = _b3 if isinstance(_b3, FixedTopologyMasks) else _b4
        raw_nom = init_params_from_seed(
            topo,
            seed_spec,
            sensor_scales,
            float(plant_jax.mu_max),
            jax.random.PRNGKey(args.seed + c_idx),
            jitter_scale=0.0,
        )
        free_specs = _extract_free_param_specs(topo, fixed_masks, constraints)

        # Baseline CRN-tRSSA evaluation on training seed
        crn_seed = int(args.seed) + 100 * c_idx
        loss_nom_crn, _, _ = _eval_circuit_trssa_denoising(
            spec=spec,
            cl_sim=cl_sim,
            circuit_dict=theta_nom,
            t_grid_min=t_grid_min,
            nom_means=nom_means,
            plant_stds=plant_stds,
            ref_curves=ref_curves,
            oracle_targets=oracle_targets,
            oracle_failure_baseline=oracle_failure_baseline,
            n_cells=crn_cells,
            seed=crn_seed,
            track_anchor_weight=track_anchor_w,
            burden_weight=burden_w,
            include_quantiles=False,
            oracle_stds_score=oracle_stds_score,
            part_matcher=part_matcher,
            k_bound_weight=k_bound_weight,
            k_bound_margin=k_bound_margin,
        )

        lna_summary: Dict[str, Any] = {"used": False}
        raw_best_crn = raw_nom
        loss_best_crn = loss_nom_crn
        loss_lna_crn: Optional[float] = None
        trssa_n_evals = 0
        t_trssa = 0.0

        if denoising_active and len(free_specs) > 0:
            # --- Phase 4A: LNA Warmstart ---
            if warmstart_lna and args.lna_steps > 0:
                raw_lna, lna_summary = run_lna_warmstart(
                    plant=plant_jax,
                    topo=topo,
                    raw_init=raw_nom,
                    fixed_masks=fixed_masks,
                    constraints=constraints,
                    t_grid_j=t_grid_j,
                    nom_means_j=nom_means_j,
                    ref_scales_j=ref_scales_j,
                    plant_stds_j=plant_stds_j,
                    dtmax=dtmax,
                    track_anchor_weight=track_anchor_w,
                    burden_weight=burden_w,
                    n_steps=int(args.lna_steps),
                    lr=float(args.lna_lr),
                    part_matcher=part_matcher,
                    k_bound_weight=k_bound_weight,
                    k_bound_margin=k_bound_margin,
                )
                circ_lna = _raw_to_circuit_dict(topo, raw_lna, fixed_masks, constraints, theta_nom)
                loss_lna_crn, _, _ = _eval_circuit_trssa_denoising(
                    spec=spec,
                    cl_sim=cl_sim,
                    circuit_dict=circ_lna,
                    t_grid_min=t_grid_min,
                    nom_means=nom_means,
                    plant_stds=plant_stds,
                    ref_curves=ref_curves,
                    oracle_targets=oracle_targets,
                    oracle_failure_baseline=oracle_failure_baseline,
                    n_cells=crn_cells,
                    seed=crn_seed,
                    track_anchor_weight=track_anchor_w,
                    burden_weight=burden_w,
                    include_quantiles=False,
                    oracle_stds_score=oracle_stds_score,
                    part_matcher=part_matcher,
                    k_bound_weight=k_bound_weight,
                    k_bound_margin=k_bound_margin,
                )
                if loss_lna_crn < loss_best_crn:
                    loss_best_crn = loss_lna_crn
                    raw_best_crn = raw_lna

            # --- Phase 4B: CRN-tRSSA Refinement ---
            t_tr0 = time.perf_counter()
            raw_best_crn, loss_best_crn, trssa_n_evals = run_crn_trssa_refinement(
                spec=spec,
                cl_sim=cl_sim,
                topo=topo,
                raw_start=raw_best_crn,
                fixed_masks=fixed_masks,
                constraints=constraints,
                base_circuit=theta_nom,
                free_specs=free_specs,
                t_grid_min=t_grid_min,
                nom_means=nom_means,
                plant_stds=plant_stds,
                ref_curves=ref_curves,
                oracle_targets=oracle_targets,
                oracle_failure_baseline=oracle_failure_baseline,
                start_loss=loss_best_crn,
                crn_cells=crn_cells,
                crn_seed=crn_seed,
                max_evals=int(args.trssa_evals),
                track_anchor_weight=track_anchor_w,
                burden_weight=burden_w,
                opt_seed=int(args.seed) + 500 + c_idx,
                oracle_stds_score=oracle_stds_score,
                part_matcher=part_matcher,
                k_bound_weight=k_bound_weight,
                k_bound_margin=k_bound_margin,
            )
            t_trssa = time.perf_counter() - t_tr0

        theta_cand_denoised = (
            _raw_to_circuit_dict(topo, raw_best_crn, fixed_masks, constraints, theta_nom)
            if (denoising_active and len(free_specs) > 0)
            else copy.deepcopy(theta_nom)
        )

        # --- Held-out Validation Audit (0% parameter uncertainty) ---
        val_loss_pre, d_pre, audit_pre = _eval_circuit_trssa_denoising(
            spec=spec,
            cl_sim=cl_sim,
            circuit_dict=theta_nom,
            t_grid_min=t_grid_min,
            nom_means=nom_means,
            plant_stds=plant_stds,
            ref_curves=ref_curves,
            oracle_targets=oracle_targets,
            oracle_failure_baseline=oracle_failure_baseline,
            n_cells=val_cells,
            seed=val_seed + c_idx,
            track_anchor_weight=track_anchor_w,
            burden_weight=burden_w,
            include_quantiles=True,
            oracle_stds_score=oracle_stds_score,
            part_matcher=part_matcher,
            k_bound_weight=k_bound_weight,
            k_bound_margin=k_bound_margin,
        )

        if denoising_active and len(free_specs) > 0 and loss_best_crn < loss_nom_crn - 1e-9:
            val_loss_post, d_post, audit_post = _eval_circuit_trssa_denoising(
                spec=spec,
                cl_sim=cl_sim,
                circuit_dict=theta_cand_denoised,
                t_grid_min=t_grid_min,
                nom_means=nom_means,
                plant_stds=plant_stds,
                ref_curves=ref_curves,
                oracle_targets=oracle_targets,
                oracle_failure_baseline=oracle_failure_baseline,
                n_cells=val_cells,
                seed=val_seed + c_idx,
                track_anchor_weight=track_anchor_w,
                burden_weight=burden_w,
                include_quantiles=True,
                oracle_stds_score=oracle_stds_score,
                part_matcher=part_matcher,
                k_bound_weight=k_bound_weight,
                k_bound_margin=k_bound_margin,
            )
            if val_loss_post <= val_loss_pre + 1e-6:
                denoising_accepted = True
                theta_denoised = theta_cand_denoised
            else:
                denoising_accepted = False
                theta_denoised = copy.deepcopy(theta_nom)
                val_loss_post, d_post, audit_post = val_loss_pre, d_pre, audit_pre
        else:
            denoising_accepted = False
            theta_denoised = copy.deepcopy(theta_nom)
            val_loss_post, d_post, audit_post = val_loss_pre, d_pre, audit_pre

        ex_pre = float(d_pre["excess_noise_vs_oracle"])
        ex_post = float(d_post["excess_noise_vs_oracle"])
        red_pct = (100.0 * (ex_pre - ex_post) / max(ex_pre, 1e-6)) if ex_pre > 1e-6 else 0.0

        deltas = {
            "val_loss_pre": float(val_loss_pre),
            "val_loss_post": float(val_loss_post),
            "excess_noise_pre": ex_pre,
            "excess_noise_post": ex_post,
            "excess_noise_reduction_pct": float(red_pct),
            "total_noise_pre": float(audit_pre["total_noise_norm"]),
            "total_noise_post": float(audit_post["total_noise_norm"]),
            "anchor_mse_pre": float(d_pre["anchor_mse_norm"]),
            "anchor_mse_post": float(d_post["anchor_mse_norm"]),
            "tracking_mse_pre": float(audit_pre["tracking_mse_norm"]),
            "tracking_mse_post": float(audit_post["tracking_mse_norm"]),
            "burden_pre": float(audit_pre["burden_mean"]),
            "burden_post": float(audit_post["burden_mean"]),
            "k_bound_pen_pre": float(d_pre.get("k_half_bound_penalty", 0.0)),
            "k_bound_pen_post": float(d_post.get("k_half_bound_penalty", 0.0)),
        }

        print(
            f"  [#{cand.get('rank', c_idx + 1)} | {(cand.get('topology_hash') or cand.get('topo_hash') or '')[:8]}] "
            f"free={len(free_specs)} | CRN: {loss_nom_crn:.3f}"
            + (f" -> LNA:{loss_lna_crn:.3f}" if loss_lna_crn is not None else "")
            + f" -> {loss_best_crn:.3f} | "
            f"Val excess_noise: {ex_pre:.3f} -> {ex_post:.3f} ({red_pct:+.1f}%) | "
            f"anchor_mse={deltas['anchor_mse_post']:.4f} | "
            f"accepted={denoising_accepted} ({time.perf_counter() - c_t0:.1f}s)"
        )

        out_candidates.append(
            {
                "rank": int(cand.get("rank", c_idx + 1)),
                "topology_hash": cand.get("topology_hash") or cand.get("topo_hash"),
                "portfolio": cand.get("portfolio") or {},
                "selection_reason": cand.get("selection_reason"),
                "is_ablated": bool(cand.get("is_ablated", False)),
                "ode_summary": cand.get("ode_summary") or {},
                "nominal_snapshot": snap,
                "theta_nom": theta_nom,
                "theta_denoised": theta_denoised,
                "denoising_accepted": bool(denoising_accepted),
                "n_free_params": int(len(free_specs)),
                "lna_summary": lna_summary,
                "trssa_opt_summary": {
                    "n_evals": int(trssa_n_evals),
                    "crn_cells": int(crn_cells),
                    "loss_nom_crn": float(loss_nom_crn),
                    "loss_lna_crn": float(loss_lna_crn) if loss_lna_crn is not None else None,
                    "loss_final_crn": float(loss_best_crn),
                    "elapsed_s": round(t_trssa, 2),
                },
                "denoising_deltas": deltas,
                "intrinsic_audit_pre": audit_pre,
                "intrinsic_audit_post": audit_post,
            }
        )

    payload = {
        "system_name": spec.name,
        "design_mode": design_mode,
        "denoising_active": bool(denoising_active),
        "t_grid_min": t_grid_min.tolist(),
        "activate_gain": activate_gain,
        "srna_deg_rate": srna_deg_rate,
        "use_oracle_target": bool(use_oracle_target),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "activate_gain": activate_gain,
            "srna_deg_rate": srna_deg_rate,
            "use_oracle_target": bool(use_oracle_target),
            "top_k": top_k,
            "warmstart_lna": warmstart_lna,
            "lna_steps": int(args.lna_steps),
            "crn_cells": crn_cells,
            "val_cells": val_cells,
            "trssa_evals": int(args.trssa_evals),
            "track_anchor_weight": track_anchor_w,
            "burden_weight": burden_w,
            "k_bound_weight": float(k_bound_weight),
            "k_bound_margin": float(k_bound_margin),
            "seed": int(args.seed),
        },
        "candidates": out_candidates,
    }

    out_path = Path(args.out_denoised)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.out_report:
        rep_path = Path(args.out_report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(_render_report(payload), encoding="utf-8")

    print(f"Saved Stage 4 denoised pairs -> {out_path} ({payload['elapsed_s']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
