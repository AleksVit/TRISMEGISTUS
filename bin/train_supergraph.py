#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 3: Differentiable Supergraph Training (JAX + Diffrax).

Pure ODE optimization (0% parameter uncertainty) replacing SA/CircuitMutator:
  1. Portfolio sweep across (protein, srna) counts and (lambda_node, lambda_burden, seed).
  2. Relax (Group Lasso + edge L1 + mutual-exclusion + sRNA softmax annealing).
  3. Prune (threshold + sign resolution + sRNA argmax + reachability w/ sequestration).
  4. Canonical topology deduplication + unbiased Refit (no L1/Group Lasso bias).
  5. Leave-One-Node-Out ablation keeping simpler topologies within ablation_tol_rel.
  6. Final unified scoring via lib/metrics.py and nominal snapshot export for Stage 4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax

from lib.metrics import score_circuit_ensemble
from lib.plant_autodiff import (
    build_jax_targets,
    compile_plant_jax,
    compute_dtmax,
)
from lib.spec import ProblemSpec, load_and_validate_spec
from lib.supergraph import (
    DEFAULT_ACTIVATE_GAIN,
    DEFAULT_SRNA_DEG_RATE,
    FixedTopologyMasks,
    RawSupergraphParams,
    SupergraphConstraints,
    SupergraphTopology,
    build_seed_supergraph,
    build_supergraph_topology,
    init_params_from_seed,
    canonical_topology_hash,
    compute_supergraph_loss,
    init_supergraph_params,
    make_portfolio_nodes,
    prune_supergraph,
    simulate_supergraph_ode,
)


def _load_spec(spec_path: Path, parts_lib: Optional[str]) -> ProblemSpec:
    if spec_path.suffix.lower() in (".yaml", ".yml"):
        return load_and_validate_spec(str(spec_path), base_parts_lib=parts_lib)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    return ProblemSpec.from_dict(payload)


def _extract_sensor_scales(
    spec: ProblemSpec,
    oracle_payload: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    oracle_sp = (oracle_payload or {}).get("oracle_rssa", {}).get("species", {})
    scales: Dict[str, float] = {}
    for s in spec.species:
        if s.name in spec.interface.sensors:
            fallback = max(float(s.x0) * 10.0, 100.0)
            scales[s.name] = max(float(oracle_sp.get(s.name, {}).get("scale", fallback)), 10.0)
    return scales


def _parse_float_list(raw: str) -> List[float]:
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _stack_pytrees(items: List[Any]) -> Any:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *items)


def _slice_pytree(batched: Any, idx: int) -> Any:
    return jax.tree_util.tree_map(lambda x: x[idx], batched)


def _build_relax_runner(
    plant: Any,
    topo: SupergraphTopology,
    t_grid_j: jnp.ndarray,
    track_refs_j: Dict[str, jnp.ndarray],
    ref_scales_j: Dict[str, jnp.ndarray],
    dtmax: float,
    n_steps: int,
    lr: float,
    lambda_safety: float,
    lambda_mutex: float,
    rtol: float,
    atol: float,
    constraints: Optional[SupergraphConstraints] = None,
) -> Any:
    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.12)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    ramp_steps = max(int(0.30 * n_steps), 1)

    def run_one(
        raw0: RawSupergraphParams,
        l_node: jnp.ndarray,
        l_sparse: jnp.ndarray,
        l_burden: jnp.ndarray,
    ) -> Tuple[RawSupergraphParams, jnp.ndarray, jnp.ndarray]:
        opt_state = optimizer.init(raw0)

        def step_fn(carry: Any, step_idx: jnp.ndarray) -> Tuple[Any, jnp.ndarray]:
            raw_cur, st_cur = carry
            progress = step_idx / max(n_steps - 1, 1)
            reg_ramp = jnp.minimum(1.0, (step_idx + 1.0) / float(ramp_steps))
            srna_temp = 1.0 * (1.0 - progress) + 0.25 * progress

            def obj(r: RawSupergraphParams) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
                return compute_supergraph_loss(
                    plant=plant,
                    topo=topo,
                    raw=r,
                    t_grid_min=t_grid_j,
                    track_refs=track_refs_j,
                    ref_scales=ref_scales_j,
                    dtmax=dtmax,
                    lambda_burden=l_burden,
                    lambda_node=l_node,
                    lambda_sparse=l_sparse,
                    lambda_safety=lambda_safety,
                    lambda_mutex=lambda_mutex,
                    reg_ramp=reg_ramp,
                    srna_temp=srna_temp,
                    fixed_masks=None,
                    constraints=constraints,
                    rtol=rtol,
                    atol=atol,
                )

            (loss, aux), grads = jax.value_and_grad(obj, has_aux=True)(raw_cur)
            grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
            updates, st_next = optimizer.update(grads, st_cur, raw_cur)
            raw_next = optax.apply_updates(raw_cur, updates)
            return (raw_next, st_next), aux["loss_track"]

        (raw_fin, _), hist_track = jax.lax.scan(
            step_fn, (raw0, opt_state), jnp.arange(n_steps, dtype=jnp.float64)
        )
        final_loss, final_aux = compute_supergraph_loss(
            plant=plant,
            topo=topo,
            raw=raw_fin,
            t_grid_min=t_grid_j,
            track_refs=track_refs_j,
            ref_scales=ref_scales_j,
            dtmax=dtmax,
            lambda_burden=l_burden,
            lambda_node=0.0,
            lambda_sparse=0.0,
            lambda_safety=lambda_safety,
            lambda_mutex=0.0,
            reg_ramp=0.0,
            srna_temp=0.25,
            fixed_masks=None,
            constraints=constraints,
            rtol=rtol,
            atol=atol,
        )
        return raw_fin, final_loss, final_aux["loss_track"]

    return jax.jit(jax.vmap(run_one, in_axes=(0, 0, 0, 0)))


def _build_refit_runner(
    plant: Any,
    topo: SupergraphTopology,
    t_grid_j: jnp.ndarray,
    track_refs_j: Dict[str, jnp.ndarray],
    ref_scales_j: Dict[str, jnp.ndarray],
    dtmax: float,
    n_steps: int,
    lr: float,
    lambda_safety: float,
    rtol: float,
    atol: float,
    constraints: Optional[SupergraphConstraints] = None,
) -> Any:
    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.08)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))

    def run_one(
        raw0: RawSupergraphParams,
        fixed_masks: FixedTopologyMasks,
        l_burden: jnp.ndarray,
    ) -> Tuple[RawSupergraphParams, jnp.ndarray]:
        opt_state = optimizer.init(raw0)
        init_best_loss = jnp.asarray(1e9, dtype=jnp.float64)

        def step_fn(carry: Any, _step_idx: jnp.ndarray) -> Tuple[Any, jnp.ndarray]:
            raw_cur, st_cur, best_raw, best_loss = carry

            def obj(r: RawSupergraphParams) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
                return compute_supergraph_loss(
                    plant=plant,
                    topo=topo,
                    raw=r,
                    t_grid_min=t_grid_j,
                    track_refs=track_refs_j,
                    ref_scales=ref_scales_j,
                    dtmax=dtmax,
                    lambda_burden=l_burden,
                    lambda_node=0.0,
                    lambda_sparse=0.0,
                    lambda_safety=lambda_safety,
                    lambda_mutex=0.0,
                    reg_ramp=0.0,
                    srna_temp=0.25,
                    fixed_masks=fixed_masks,
                    constraints=constraints,
                    rtol=rtol,
                    atol=atol,
                )

            (loss, _aux), grads = jax.value_and_grad(obj, has_aux=True)(raw_cur)
            grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
            improved = jnp.isfinite(loss) & (loss < best_loss)
            new_best_loss = jnp.where(improved, loss, best_loss)
            new_best_raw = jax.tree_util.tree_map(
                lambda a, b: jnp.where(improved, a, b), raw_cur, best_raw
            )
            updates, st_next = optimizer.update(grads, st_cur, raw_cur)
            raw_next = optax.apply_updates(raw_cur, updates)
            return (raw_next, st_next, new_best_raw, new_best_loss), new_best_loss

        (_, _, best_raw_fin, best_loss_fin), _ = jax.lax.scan(
            step_fn,
            (raw0, opt_state, raw0, init_best_loss),
            jnp.arange(n_steps, dtype=jnp.float64),
        )
        return best_raw_fin, best_loss_fin

    return jax.jit(jax.vmap(run_one, in_axes=(0, 0, 0)))


def _score_candidate_unified(
    spec: ProblemSpec,
    plant: Any,
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    t_grid_min: np.ndarray,
    ref_curves_np: Dict[str, Dict[str, np.ndarray]],
    oracle_targets_np: Optional[Dict[str, np.ndarray]],
    dtmax: float,
    constraints: Optional[SupergraphConstraints] = None,
    seed_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    t_grid_j = jnp.asarray(t_grid_min, dtype=jnp.float64)
    sim = simulate_supergraph_ode(
        plant=plant,
        topo=topo,
        raw=raw,
        t_grid_min=t_grid_j,
        dtmax=dtmax,
        srna_temp=0.25,
        fixed_masks=fixed_masks,
        constraints=constraints,
        rtol=1e-5,
        atol=1e-7,
        max_steps=8192,
    )
    if not bool(sim["ok"]):
        return None

    pruned = prune_supergraph(
        topo=topo,
        raw=raw,
        prune_threshold=0.5,
        direct_sensor_actuation=bool(spec.interface.library.direct_sensor_actuation),
        seq_threshold=0.03,
        fixed_masks_override=fixed_masks,
        constraints=constraints,
        seed_meta=seed_meta,
    )
    if pruned is None:
        return None
    circuit_dict, _ = pruned

    x_np = np.asarray(sim["x_traj"], dtype=np.float64)[None, :, :]
    ptx_np = np.asarray(sim["phi_tx"], dtype=np.float64)[None, :]
    ptl_np = np.asarray(sim["phi_tl"], dtype=np.float64)[None, :]
    mu_np = np.asarray(sim["mu_h"], dtype=np.float64)[None, :]

    metrics = score_circuit_ensemble(
        spec=spec,
        t_grid_min=t_grid_min,
        species=x_np,
        phi_tx=ptx_np,
        phi_tl=ptl_np,
        mu_per_h=mu_np,
        ref_curves=ref_curves_np,
        oracle_targets=oracle_targets_np,
        oracle_stds=None,
        oracle_failure_baseline=None,
        circuit_dict=circuit_dict,
    )
    y_nom_means = {k: list(v["obs_mean_traj"]) for k, v in metrics["targets"].items()}
    return {
        "circuit": circuit_dict,
        "metrics": metrics,
        "nominal_snapshot": {
            "theta_nom": circuit_dict,
            "y_nom_means": y_nom_means,
            "phi_tl_nom_mean": metrics["host_bus"]["phi_tl_mean_traj"],
            "t_grid_min": t_grid_min.tolist(),
        },
        "ode_summary": {
            "tracking_mse_norm": metrics["tracking_mse_norm"],
            "tracking_rel_err": metrics["tracking_rel_err"],
            "burden_mean": metrics["burden_mean"],
            "safety_loss": metrics["safety_loss"],
            "min_phi_tl": metrics["ribosome_pool"]["min_phi_tl_5th"],
            "complexity": metrics["complexity"],
        },
    }


def _render_report(payload: Dict[str, Any]) -> str:
    lines = [
        f"# TRISMEGISTUS Stage 3 — Supergraph ODE Report: {payload['spec_name']}",
        "",
        f"- **Design mode:** `{payload['design_mode']}` | **Target:** `{'oracle y*' if payload['use_oracle_target'] else 'y_ref (smoothed)'}`",
        f"- **Elapsed:** {payload['elapsed_sec']:.1f} s | **Unique candidates:** {len(payload['candidates'])}",
        f"- **Gains:** `activate_gain={payload['hyperparams']['activate_gain']}`, `srna_deg_rate={payload['hyperparams']['srna_deg_rate']}` 1/h",
        "",
        "| Rank | Portfolio | N / E / Seq | Track MSE | Rel Err | Burden (1-Φ_TL) | Min Φ_TL | Safety | Ablated | Topology |",
        "| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for c in payload["candidates"]:
        s = c["ode_summary"]
        comp = s["complexity"]
        pf = c["portfolio"]
        edges_str = "; ".join(
            f"{e['source']}{'+>' if e['mode']=='activate' else '-|'}{e['target']}"
            for e in c["circuit"]["edges"]
        )
        if c["circuit"].get("sequestration"):
            edges_str += "; " + "; ".join(
                f"{sq['node_a']}+{sq['node_b']}->0" for sq in c["circuit"]["sequestration"]
            )
        lines.append(
            f"| #{c['rank']} | {pf['protein']}P+{pf['srna']}S | "
            f"{comp['n_nodes']}/{comp['n_edges']}/{comp['n_seq']} | "
            f"{s['tracking_mse_norm']:.4f} | {s['tracking_rel_err']:.3f} | "
            f"{s['burden_mean']:.3f} | {s['min_phi_tl']:.3f} | {s['safety_loss']:.4f} | "
            f"{'yes' if c['source_run']['is_ablated'] else 'no'} | `{edges_str}` |"
        )
    return "\n".join(lines) + "\n"

def _select_diverse_top_k(
    candidates: List[Dict[str, Any]],
    sensors: List[str],
    top_k: Optional[int],
) -> List[Dict[str, Any]]:
    ordered = sorted(candidates, key=lambda c: c["rank_score"])
    if top_k is None or top_k <= 0 or len(ordered) <= top_k:
        return ordered

    sensor_set = set(sensors)
    selected: List[Dict[str, Any]] = []
    seen_hashes: set = set()

    def _add(item: Dict[str, Any], tag: str) -> None:
        h = item["topology_hash"]
        if h not in seen_hashes and len(selected) < top_k:
            seen_hashes.add(h)
            item = dict(item)
            item["selection_tag"] = tag
            selected.append(item)

    # Tier 1: best candidate per structural niche (family mix + sensor sign pattern)
    # Prefer safety-compliant circuits first; fall back to any if niche has only unsafe ones.
    niche_best: Dict[Tuple[bool, bool, Tuple[str, ...]], Dict[str, Any]] = {}
    for c in ordered:
        circ = c.get("circuit", {})
        fams = {nd["family"] for nd in circ.get("nodes", [])}
        s_modes = tuple(sorted({
            e["mode"] for e in circ.get("edges", []) if e["source"] in sensor_set
        }))
        key = ("protein" in fams, "srna" in fams, s_modes)
        prev = niche_best.get(key)
        c_safe = c["ode_summary"]["safety_loss"] < 0.05
        if prev is None:
            niche_best[key] = c
        else:
            p_safe = prev["ode_summary"]["safety_loss"] < 0.05
            if (c_safe and not p_safe) or (c_safe == p_safe and c["rank_score"] < prev["rank_score"]):
                niche_best[key] = c
    for c in sorted(niche_best.values(), key=lambda x: x["rank_score"]):
        _add(c, "niche_best")

    # Tier 2: Pareto-nondominated on (tracking_mse_norm, burden_mean, n_nodes)
    def _obj(c: Dict[str, Any]) -> Tuple[float, float, int]:
        return (
            float(c["ode_summary"]["tracking_mse_norm"]),
            float(c["ode_summary"]["burden_mean"]),
            len(c["circuit"].get("nodes", [])),
        )

    for c in ordered:
        if c["ode_summary"]["safety_loss"] >= 0.05:
            continue
        oc = _obj(c)
        dominated = any(
            (op[0] <= oc[0] and op[1] <= oc[1] and op[2] <= oc[2])
            and (op[0] < oc[0] or op[1] < oc[1] or op[2] < oc[2])
            for other in ordered
            if other["topology_hash"] != c["topology_hash"]
            and other["ode_summary"]["safety_loss"] < 0.05
            for op in (_obj(other),)
        )
        if not dominated:
            _add(c, "pareto")

    # Tier 3: fill remaining slots by global rank_score
    for c in ordered:
        _add(c, "top_rank")

    selected.sort(key=lambda c: c["rank_score"])
    return selected

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: JAX+Diffrax Supergraph Controller Trainer")
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json or YAML spec.")
    parser.add_argument("--parts", default=None, help="Base parts library JSON (only needed if --spec is YAML).")
    parser.add_argument("--oracle", default=None, help="Optional oracle_profile.json (scales & y* target).")
    parser.add_argument("--use-oracle-target", action="store_true", help="Track oracle y*(t) instead of y_ref(t).")
    parser.add_argument("--grid-points", type=int, default=144)
    parser.add_argument("--profile", choices=["quick", "standard", "full"], default="standard")
    parser.add_argument("--relax-steps", type=int, default=None)
    parser.add_argument("--refit-steps", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lambda-burden", default=None)
    parser.add_argument("--lambda-node", default=None)
    parser.add_argument("--lambda-sparse-ratio", type=float, default=0.35)
    parser.add_argument("--lambda-safety", type=float, default=2.0)
    parser.add_argument("--lambda-mutex", type=float, default=0.25)
    parser.add_argument("--activate-gain", type=float, default=DEFAULT_ACTIVATE_GAIN)
    parser.add_argument("--srna-deg-rate", type=float, default=DEFAULT_SRNA_DEG_RATE)
    parser.add_argument("--max-portfolios", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--out-candidates", required=True)
    parser.add_argument("--out-report", default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    spec = _load_spec(Path(args.spec), args.parts)

    presets = {
        "quick":    {"relax": 260, "refit": 220, "seeds": 2, "lb": "0.05,0.20", "ln": "0.01,0.04"},
        "standard": {"relax": 480, "refit": 340, "seeds": 3, "lb": "0.05,0.20", "ln": "0.005,0.02,0.06"},
        "full":     {"relax": 750, "refit": 500, "seeds": 4, "lb": "0.02,0.10,0.30", "ln": "0.004,0.015,0.05"},
    }[args.profile]
    relax_steps = args.relax_steps if args.relax_steps is not None else presets["relax"]
    refit_steps = args.refit_steps if args.refit_steps is not None else presets["refit"]
    n_seeds = args.seeds if args.seeds is not None else presets["seeds"]
    lb_grid = _parse_float_list(args.lambda_burden if args.lambda_burden is not None else presets["lb"])
    ln_grid = _parse_float_list(args.lambda_node if args.lambda_node is not None else presets["ln"])

    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None
    t_grid_min = np.linspace(0.0, float(spec.objective.t_horizon_min), int(args.grid_points))
    dtmax = compute_dtmax(t_grid_min, cap_min=2.0)

    plant = compile_plant_jax(spec)
    ref_curves_np, track_refs_j, ref_scales_j = build_jax_targets(
        spec, t_grid_min, oracle_payload=oracle_payload, use_oracle_target=bool(args.use_oracle_target)
    )
    oracle_targets_np = (
        {k: np.asarray(v, dtype=np.float64) for k, v in track_refs_j.items()}
        if args.use_oracle_target else None
    )
    sensor_scales = _extract_sensor_scales(spec, oracle_payload)
    t_grid_j = jnp.asarray(t_grid_min, dtype=jnp.float64)
    prune_thr = float(spec.interface.supergraph.prune_threshold)
    ablation_tol = float(spec.interface.supergraph.ablation_tol_rel)
    direct = bool(spec.interface.library.direct_sensor_actuation)

    design_mode = str(spec.interface.design_mode)
    all_candidates_by_hash: Dict[str, Dict[str, Any]] = {}
    ranked_override: Optional[List[Dict[str, Any]]] = None

    print(f"=== TRISMEGISTUS Stage 3: Supergraph ODE ({spec.name}) | mode={design_mode} ===")
    print(f"JAX devices: {jax.devices()} | x64: {jax.config.jax_enable_x64}")

    if design_mode == "evaluate":
        topo, constraints, fmask, seed_meta = build_seed_supergraph(
            spec=spec,
            plant=plant,
            sensor_scales=sensor_scales,
            activate_gain=args.activate_gain,
            srna_deg_rate=args.srna_deg_rate,
            force_lock_all=True,
        )
        r_eval = init_params_from_seed(
            topo, spec.interface.controller, sensor_scales, float(plant.mu_max),
            jax.random.PRNGKey(42), auto_rescale_k_half=False, jitter_scale=0.0,
        )
        scored = _score_candidate_unified(
            spec, plant, topo, r_eval, fmask, t_grid_min, ref_curves_np, oracle_targets_np, dtmax,
            constraints=constraints, seed_meta=seed_meta,
        )
        if scored is None:
            raise RuntimeError("evaluate mode failed: ODE integration or reachability check did not succeed.")
        n_p = len(topo.protein_indices)
        n_s = len(topo.srna_indices)
        thash = canonical_topology_hash(scored["circuit"])
        rs = (
            scored["ode_summary"]["tracking_mse_norm"]
            + 0.2 * scored["ode_summary"]["burden_mean"]
            + scored["ode_summary"]["safety_loss"]
        )
        ranked_override = [
            {
                "topology_hash": thash,
                "portfolio": {"protein": n_p, "srna": n_s},
                "source_run": {"mode": "evaluate", "is_ablated": False},
                "rank_score": float(rs),
                **scored,
            }
        ]
        portfolios: List[Tuple[int, int]] = []

    elif design_mode == "retune":
        topo, constraints, fmask, seed_meta = build_seed_supergraph(
            spec=spec,
            plant=plant,
            sensor_scales=sensor_scales,
            activate_gain=args.activate_gain,
            srna_deg_rate=args.srna_deg_rate,
            force_lock_all=False,
        )
        n_p = len(topo.protein_indices)
        n_s = len(topo.srna_indices)
        print(f"Retune fixed topology ({n_p}P, {n_s}S) | lb={lb_grid} x {n_seeds} seeds | refit={refit_steps}")

        base_key = jax.random.PRNGKey(777)
        raw_inits_rt: List[RawSupergraphParams] = []
        fmask_list_rt: List[FixedTopologyMasks] = []
        lb_list_rt: List[float] = []
        meta_list_rt: List[Dict[str, Any]] = []
        rc = 0
        for lb in lb_grid:
            for sd in range(n_seeds):
                k = jax.random.fold_in(base_key, rc)
                rc += 1
                raw_inits_rt.append(
                    init_params_from_seed(
                        topo,
                        spec.interface.controller,
                        sensor_scales,
                        float(plant.mu_max),
                        k,
                        auto_rescale_k_half=True,
                        jitter_scale=0.0 if sd == 0 else 0.25,
                    )
                )
                fmask_list_rt.append(fmask)
                lb_list_rt.append(lb)
                meta_list_rt.append({"mode": "retune", "seed": sd, "lambda_burden": lb, "is_ablated": False})

        refit_fn = _build_refit_runner(
            plant=plant,
            topo=topo,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            n_steps=refit_steps,
            lr=args.lr * 0.8,
            lambda_safety=args.lambda_safety,
            rtol=1e-5,
            atol=1e-7,
            constraints=constraints,
        )
        refit_raw_b, refit_loss_b = refit_fn(
            _stack_pytrees(raw_inits_rt),
            _stack_pytrees(fmask_list_rt),
            jnp.asarray(lb_list_rt, dtype=jnp.float64),
        )
        jax.block_until_ready(refit_loss_b)

        best_per_lb: Dict[float, Dict[str, Any]] = {}
        for idx in range(len(raw_inits_rt)):
            r_best = _slice_pytree(refit_raw_b, idx)
            scored = _score_candidate_unified(
                spec, plant, topo, r_best, fmask, t_grid_min, ref_curves_np, oracle_targets_np, dtmax,
                constraints=constraints, seed_meta=seed_meta,
            )
            if scored is None:
                continue
            rs = (
                scored["ode_summary"]["tracking_mse_norm"]
                + 0.2 * scored["ode_summary"]["burden_mean"]
                + scored["ode_summary"]["safety_loss"]
            )
            thash = canonical_topology_hash(scored["circuit"])
            entry = {
                "topology_hash": thash,
                "portfolio": {"protein": n_p, "srna": n_s},
                "source_run": meta_list_rt[idx],
                "rank_score": float(rs),
                **scored,
            }
            lb_val = lb_list_rt[idx]
            if lb_val not in best_per_lb or rs < best_per_lb[lb_val]["rank_score"]:
                best_per_lb[lb_val] = entry

        ranked_override = sorted(best_per_lb.values(), key=lambda c: c["rank_score"])
        portfolios = []

    else:
        portfolios = []
        if design_mode == "scaffold":
            if spec.interface.controller is None:
                raise ValueError("design_mode='scaffold' requires spec.interface.controller.")
            n_seed_p = sum(1 for nd in spec.interface.controller.nodes if (nd.family or "protein") == "protein")
            n_seed_s = sum(1 for nd in spec.interface.controller.nodes if nd.family == "srna")
            max_n = int(spec.interface.library.max_nodes)
            portfolios.append((n_seed_p, n_seed_s))
            for p in spec.interface.supergraph.node_portfolios:
                tup = (int(p.protein), int(p.srna))
                if tup[0] >= n_seed_p and tup[1] >= n_seed_s and (tup[0] + tup[1]) <= max_n and tup not in portfolios:
                    portfolios.append(tup)
        else:
            if direct:
                portfolios.append((0, 0))
            for p in spec.interface.supergraph.node_portfolios:
                tup = (int(p.protein), int(p.srna))
                if tup not in portfolios:
                    portfolios.append(tup)
        if args.max_portfolios is not None:
            portfolios = portfolios[: int(args.max_portfolios)]

        print(f"Portfolios: {portfolios} | grid: lb={lb_grid} x ln={ln_grid} x {n_seeds} seeds")
        print(f"Steps: relax={relax_steps}, refit={refit_steps} | prune_thr={prune_thr} | ablation_tol={ablation_tol}")

    for n_p, n_s in portfolios:
        constraints_p: Optional[SupergraphConstraints] = None
        seed_meta_p: Optional[Dict[str, Any]] = None
        if design_mode == "scaffold":
            n_seed_p = sum(1 for nd in spec.interface.controller.nodes if (nd.family or "protein") == "protein")
            n_seed_s = sum(1 for nd in spec.interface.controller.nodes if nd.family == "srna")
            topo, constraints_p, _, seed_meta_p = build_seed_supergraph(
                spec=spec,
                plant=plant,
                sensor_scales=sensor_scales,
                extra_protein=n_p - n_seed_p,
                extra_srna=n_s - n_seed_s,
                activate_gain=args.activate_gain,
                srna_deg_rate=args.srna_deg_rate,
                force_lock_all=False,
            )
        else:
            nodes = make_portfolio_nodes(n_p, n_s, layer_id=0)
            topo = build_supergraph_topology(
                spec=spec,
                plant=plant,
                nodes=nodes,
                sensor_scales=sensor_scales,
                activate_gain=args.activate_gain,
                srna_deg_rate=args.srna_deg_rate,
            )
        if not topo.has_any_actuator_path():
            print(f"  [skip] portfolio ({n_p}P, {n_s}S): no biophysically valid actuator path.")
            continue

        tp0 = time.perf_counter()
        raw_inits: List[RawSupergraphParams] = []
        ln_list: List[float] = []
        ls_list: List[float] = []
        lb_list: List[float] = []
        meta_list: List[Dict[str, Any]] = []
        base_key = jax.random.PRNGKey(1000 * n_p + 100 * n_s + 42)
        run_counter = 0

        for lb in lb_grid:
            for ln in ln_grid:
                for sd in range(n_seeds):
                    k = jax.random.fold_in(base_key, run_counter)
                    run_counter += 1
                    if design_mode == "scaffold":
                        r0 = init_params_from_seed(
                            topo, spec.interface.controller, sensor_scales, float(plant.mu_max),
                            k, auto_rescale_k_half=False, jitter_scale=0.20,
                        )
                    else:
                        r0 = init_supergraph_params(topo, sensor_scales, float(plant.mu_max), k)
                    if n_seeds >= 2 and topo.n_sensors > 0:
                        s_bias = 0.55 if (sd % 2 == 0) else -0.55
                        if constraints_p is not None:
                            free_s = (
                                (1.0 - constraints_p.lock_w_plus[: topo.n_sensors, :])
                                * (1.0 - constraints_p.lock_w_minus[: topo.n_sensors, :])
                            )
                        else:
                            free_s = 1.0
                        r0 = dataclasses.replace(
                            r0,
                            logit_w_plus=r0.logit_w_plus.at[: topo.n_sensors, :].add(s_bias * free_s),
                            logit_w_minus=r0.logit_w_minus.at[: topo.n_sensors, :].add(-s_bias * free_s),
                        )
                    raw_inits.append(r0)
                    ln_list.append(ln)
                    ls_list.append(ln * args.lambda_sparse_ratio)
                    lb_list.append(lb)
                    meta_list.append({"seed": sd, "lambda_node": ln, "lambda_burden": lb, "is_ablated": False})

        # 1. Relax (batched via vmap + jit)
        relax_fn = _build_relax_runner(
            plant=plant,
            topo=topo,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            n_steps=relax_steps,
            lr=args.lr,
            lambda_safety=args.lambda_safety,
            lambda_mutex=args.lambda_mutex,
            rtol=1e-4,
            atol=1e-6,
            constraints=constraints_p,
        )
        raw_fin_b, fin_loss_b, fin_track_b = relax_fn(
            _stack_pytrees(raw_inits),
            jnp.asarray(ln_list, dtype=jnp.float64),
            jnp.asarray(ls_list, dtype=jnp.float64),
            jnp.asarray(lb_list, dtype=jnp.float64),
        )
        jax.block_until_ready(fin_loss_b)

        # 2. Prune & deduplicate per portfolio before Refit
        unique_refit_tasks: Dict[str, Tuple[RawSupergraphParams, FixedTopologyMasks, float, Dict[str, Any]]] = {}
        fin_loss_np = np.asarray(fin_loss_b)
        for idx in range(len(raw_inits)):
            if not np.isfinite(fin_loss_np[idx]) or fin_loss_np[idx] >= 500.0:
                continue
            r_i = _slice_pytree(raw_fin_b, idx)
            pruned = prune_supergraph(
                topo=topo,
                raw=r_i,
                prune_threshold=prune_thr,
                direct_sensor_actuation=direct,
                constraints=constraints_p,
                seed_meta=seed_meta_p,
            )
            if pruned is None:
                continue
            circ, fmasks = pruned
            thash = canonical_topology_hash(circ)
            prev = unique_refit_tasks.get(thash)
            score_sel = float(fin_track_b[idx]) + float(lb_list[idx]) * 0.2
            if prev is None or score_sel < prev[3]["_sel_loss"]:
                m_copy = dict(meta_list[idx])
                m_copy["_sel_loss"] = score_sel
                unique_refit_tasks[thash] = (r_i, fmasks, float(lb_list[idx]), m_copy)

        if not unique_refit_tasks:
            print(f"  [({n_p}P, {n_s}S)] {len(raw_inits)} relaxed -> 0 surviving after prune ({time.perf_counter()-tp0:.1f}s)")
            continue

        # 3. Unbiased Refit (batched on the same padded portfolio shape => 1 JIT compile)
        refit_fn = _build_refit_runner(
            plant=plant,
            topo=topo,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            n_steps=refit_steps,
            lr=args.lr * 0.8,
            lambda_safety=args.lambda_safety,
            rtol=1e-5,
            atol=1e-7,
            constraints=constraints_p,
        )
        t_keys = list(unique_refit_tasks.keys())
        r_ref_in = _stack_pytrees([unique_refit_tasks[k][0] for k in t_keys])
        m_ref_in = _stack_pytrees([unique_refit_tasks[k][1] for k in t_keys])
        lb_ref_in = jnp.asarray([unique_refit_tasks[k][2] for k in t_keys], dtype=jnp.float64)
        refit_raw_b, refit_loss_b = refit_fn(r_ref_in, m_ref_in, lb_ref_in)
        jax.block_until_ready(refit_loss_b)

        abl_tasks: List[Tuple[str, RawSupergraphParams, FixedTopologyMasks, float, float, Dict[str, Any]]] = []
        n_scored = 0
        for idx, thash in enumerate(t_keys):
            r_best = _slice_pytree(refit_raw_b, idx)
            fmask = unique_refit_tasks[thash][1]
            lb_val = unique_refit_tasks[thash][2]
            meta = {k: v for k, v in unique_refit_tasks[thash][3].items() if not k.startswith("_")}
            scored = _score_candidate_unified(
                spec, plant, topo, r_best, fmask, t_grid_min, ref_curves_np, oracle_targets_np, dtmax,
                constraints=constraints_p, seed_meta=seed_meta_p,
            )
            if scored is None:
                continue
            n_scored += 1
            rank_score = (
                scored["ode_summary"]["tracking_mse_norm"]
                + 0.2 * scored["ode_summary"]["burden_mean"]
                + scored["ode_summary"]["safety_loss"]
            )
            entry = {
                "topology_hash": thash,
                "portfolio": {"protein": n_p, "srna": n_s},
                "source_run": meta,
                "rank_score": float(rank_score),
                **scored,
            }
            prev = all_candidates_by_hash.get(thash)
            if prev is None or rank_score < prev["rank_score"]:
                all_candidates_by_hash[thash] = entry

            # Queue Leave-One-Node-Out ablation if node removal leaves >= min required nodes
            if not args.no_ablation and len(scored["circuit"]["nodes"]) >= (1 if direct else 2):
                for nd in topo.nodes:
                    # Check node is active in fmask
                    ni = next(i for i, x in enumerate(topo.nodes) if x.id == nd.id)
                    if constraints_p is not None and float(constraints_p.lock_node_topo[ni]) > 0.5:
                        continue
                    if (
                        float(jnp.sum(fmask.w_plus[topo.n_sensors + ni])) == 0.0
                        and float(jnp.sum(fmask.w_minus[topo.n_sensors + ni])) == 0.0
                        and float(jnp.sum(fmask.k_seq_mask[ni])) == 0.0
                        and float(jnp.sum(fmask.k_seq_mask[:, ni])) == 0.0
                    ):
                        continue
                    abl = prune_supergraph(
                        topo=topo,
                        raw=r_best,
                        prune_threshold=0.5,
                        direct_sensor_actuation=direct,
                        drop_node_id=nd.id,
                        fixed_masks_override=fmask,
                        constraints=constraints_p,
                        seed_meta=seed_meta_p,
                    )
                    if abl is None:
                        continue
                    abl_circ, abl_mask = abl
                    abl_hash = canonical_topology_hash(abl_circ)
                    if abl_hash == thash:
                        continue
                    abl_meta = {**meta, "is_ablated": True, "ablated_from": thash, "dropped_node": nd.id}
                    abl_tasks.append((abl_hash, r_best, abl_mask, lb_val, scored["ode_summary"]["tracking_mse_norm"], abl_meta))

        # 4. Run Leave-One-Node-Out ablation refits on the same compiled refit_fn
        n_abl_kept = 0
        if abl_tasks:
            abl_raw_b, abl_loss_b = refit_fn(
                _stack_pytrees([t[1] for t in abl_tasks]),
                _stack_pytrees([t[2] for t in abl_tasks]),
                jnp.asarray([t[3] for t in abl_tasks], dtype=jnp.float64),
            )
            jax.block_until_ready(abl_loss_b)
            for idx, (abl_hash, _, abl_mask, _, parent_mse, abl_meta) in enumerate(abl_tasks):
                r_abl = _slice_pytree(abl_raw_b, idx)
                scored_a = _score_candidate_unified(
                    spec, plant, topo, r_abl, abl_mask, t_grid_min, ref_curves_np, oracle_targets_np, dtmax,
                    constraints=constraints_p, seed_meta=seed_meta_p,
                )
                if scored_a is None:
                    continue
                child_mse = scored_a["ode_summary"]["tracking_mse_norm"]
                if child_mse <= parent_mse + max(ablation_tol * max(parent_mse, 1e-4), 0.005):
                    rs_a = child_mse + 0.2 * scored_a["ode_summary"]["burden_mean"] + scored_a["ode_summary"]["safety_loss"]
                    entry_a = {
                        "topology_hash": abl_hash,
                        "portfolio": {"protein": n_p, "srna": n_s},
                        "source_run": {**abl_meta, "ablation_delta_mse": float(child_mse - parent_mse)},
                        "rank_score": float(rs_a),
                        **scored_a,
                    }
                    prev_a = all_candidates_by_hash.get(abl_hash)
                    if prev_a is None or rs_a < prev_a["rank_score"]:
                        all_candidates_by_hash[abl_hash] = entry_a
                        n_abl_kept += 1

        print(
            f"  [({n_p}P, {n_s}S)] relaxed={len(raw_inits)} -> unique={len(t_keys)} "
            f"-> refit={n_scored}, ablated_kept={n_abl_kept} ({time.perf_counter()-tp0:.1f}s)"
        )

    if ranked_override is not None:
        ranked = ranked_override
    else:
        ranked = _select_diverse_top_k(
            list(all_candidates_by_hash.values()),
            sensors=list(spec.interface.sensors),
            top_k=args.top_k,
        )
    for i, item in enumerate(ranked, start=1):
        item["rank"] = i

    payload: Dict[str, Any] = {
        "stage": "03_supergraph_ode",
        "spec_name": spec.name,
        "design_mode": spec.interface.design_mode,
        "use_oracle_target": bool(args.use_oracle_target),
        "t_grid_min": t_grid_min.tolist(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hyperparams": {
            "profile": args.profile,
            "relax_steps": relax_steps,
            "refit_steps": refit_steps,
            "n_seeds": n_seeds,
            "lr": args.lr,
            "lambda_burden_grid": lb_grid,
            "lambda_node_grid": ln_grid,
            "lambda_sparse_ratio": args.lambda_sparse_ratio,
            "lambda_safety": args.lambda_safety,
            "lambda_mutex": args.lambda_mutex,
            "prune_threshold": prune_thr,
            "ablation_tol_rel": ablation_tol,
            "activate_gain": args.activate_gain,
            "srna_deg_rate": args.srna_deg_rate,
        },
        "candidates": ranked,
    }

    out_path = Path(args.out_candidates)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report = _render_report(payload)
    if args.out_report:
        rp = Path(args.out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(report, encoding="utf-8")
    print()
    print(report)


if __name__ == "__main__":
    main()
