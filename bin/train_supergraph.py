#!/usr/bin/env python3
"""Stage 3: JAX+Diffrax Supergraph Controller Trainer (library-aware)."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "True")

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax

import lib.spec as _spec_mod
import lib.supergraph as _sg
from lib.parts_lib import (
    LibraryBounds,
    derive_library_bounds,
    load_parts_library,
)
from lib.plant_autodiff import (
    build_jax_targets,
    compile_plant_jax,
    compute_dtmax,
)
from lib.supergraph import (
    FixedTopologyMasks,
    RawSupergraphParams,
    SupergraphConstraints,
    SupergraphTopology,
    build_seed_supergraph,
    build_supergraph_topology,
    canonical_topology_hash,
    compute_supergraph_loss,
    init_params_from_seed,
    init_supergraph_params,
    make_portfolio_nodes,
    prune_supergraph,
    resolve_library_bounds,
)

DEFAULT_ACTIVATE_GAIN = float(getattr(_sg, "DEFAULT_ACTIVATE_GAIN", 20.0))
DEFAULT_SRNA_DEG_RATE = float(getattr(_sg, "DEFAULT_SRNA_DEG_RATE", 60.0))
DEFAULT_SEQ_THRESHOLD = 0.03
DEFAULT_PRUNE_THRESHOLD = 0.08
DEFAULT_ABLATION_TOL = 0.15
DEFAULT_ABLATION_SAFETY_TOL = 0.05
DEFAULT_ABLATION_BURDEN_TOL = 0.05
DEFAULT_BOUNDS_LOG_MARGIN = 0.05


# ---------------------------------------------------------------------------
# Spec, Oracle & Parts Library Helpers
# ---------------------------------------------------------------------------


def _parse_float_list(raw: str) -> List[float]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated float list, got {raw!r}")
    return vals


def _parse_str_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _resolve_existing_path(raw: Optional[str], spec_dir: Optional[Path] = None) -> Optional[str]:
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return str(p.resolve())
    if spec_dir is not None:
        cand = spec_dir / p
        if cand.exists():
            return str(cand.resolve())
    cand_root = REPO_ROOT / p
    if cand_root.exists():
        return str(cand_root.resolve())
    return str(p)


def _load_spec(spec_path: Path, parts_path: Optional[str] = None) -> Any:
    suffix = spec_path.suffix.lower()
    load_fn = getattr(_spec_mod, "load_and_validate_spec", None)
    if suffix in (".yaml", ".yml"):
        if load_fn is None:
            raise ImportError("lib.spec.load_and_validate_spec is required to load YAML specs.")
        kwargs: Dict[str, Any] = {}
        if parts_path:
            kwargs["base_parts_lib"] = parts_path
        return load_fn(str(spec_path), **kwargs)

    # JSON (validated_spec.json)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    for loader_name in ("spec_from_dict", "from_dict"):
        fn = getattr(_spec_mod, loader_name, None)
        if callable(fn):
            return fn(payload)

    problem_cls = getattr(_spec_mod, "ProblemSpec", None)
    if problem_cls is not None:
        for method_name in ("from_dict", "model_validate", "parse_obj"):
            method = getattr(problem_cls, method_name, None)
            if callable(method):
                return method(payload)
        return problem_cls(**payload)

    if callable(load_fn):
        return load_fn(str(spec_path))

    raise RuntimeError(
        f"Cannot deserialize {spec_path}: no supported loader found in lib.spec."
    )


def _extract_sensor_scales(spec: Any, oracle_payload: Optional[Dict[str, Any]]) -> Dict[str, float]:
    sensors = list(spec.interface.sensors)
    scales: Dict[str, float] = {}

    def _positive_float(val: Any) -> Optional[float]:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if (np.isfinite(f) and f > 0.0) else None

    if isinstance(oracle_payload, dict):
        direct = oracle_payload.get("sensor_scales")
        if isinstance(direct, Mapping):
            for s in sensors:
                v = _positive_float(direct.get(s))
                if v is not None:
                    scales[s] = v

        for container_key in ("sensors", "sensor_stats", "stats", "nominal_sensor_scales"):
            container = oracle_payload.get(container_key)
            if isinstance(container, Mapping):
                for s in sensors:
                    if s in scales:
                        continue
                    entry = container.get(s)
                    if isinstance(entry, Mapping):
                        for stat_key in ("scale", "p95", "max", "peak", "mean"):
                            v = _positive_float(entry.get(stat_key))
                            if v is not None:
                                scales[s] = v
                                break
                    else:
                        v = _positive_float(entry)
                        if v is not None:
                            scales[s] = v

    spec_scales = getattr(spec.interface, "sensor_scales", None)
    if isinstance(spec_scales, Mapping):
        for s in sensors:
            if s not in scales:
                v = _positive_float(spec_scales.get(s))
                if v is not None:
                    scales[s] = v

    missing = [s for s in sensors if s not in scales]
    if missing:
        print(
            f"[train_supergraph] WARNING: sensor scales missing for {missing}; "
            "falling back to 100.0 (pass --oracle oracle_profile.json to calibrate)."
        )
        for s in missing:
            scales[s] = 100.0

    return scales


def _normalize_pin_parts(raw: Any) -> Optional[Dict[str, str]]:
    if not raw:
        return None
    if isinstance(raw, Mapping):
        out = {str(k): str(v) for k, v in raw.items() if v is not None and str(v).strip()}
        return out or None
    return None


def _normalize_hill_n_bounds(raw: Any) -> Optional[Tuple[float, float]]:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo, hi = float(raw[0]), float(raw[1])
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0.0 and hi >= lo:
            return (lo, hi)
    return None


def _load_library_context(
    spec: Any,
    spec_path: Path,
    args: argparse.Namespace,
) -> Tuple[Optional[LibraryBounds], Dict[str, Any], Dict[str, Any]]:
    """Load merged parts library & derive bounds used consistently across Stage 3."""
    lib_cfg = getattr(spec.interface, "library", None)
    design_mode = str(spec.interface.design_mode)
    sg_cfg = getattr(spec.interface, "supergraph", None)
    direct = bool(getattr(sg_cfg, "direct_sensor_actuation", False)) if sg_cfg is not None else False

    spec_pairing = getattr(lib_cfg, "pairing_mode", None) if lib_cfg is not None else None
    pairing_mode = str(args.pairing_mode or spec_pairing or "prefer").lower()

    spec_dir = spec_path.resolve().parent
    spec_base_raw = getattr(lib_cfg, "base_parts_lib", None) if lib_cfg is not None else None
    base_path = _resolve_existing_path(args.parts or spec_base_raw, spec_dir=spec_dir)

    spec_extra_raw = getattr(lib_cfg, "extra_parts_lib", None) if lib_cfg is not None else None
    extra_candidates: List[str] = []
    if isinstance(spec_extra_raw, (list, tuple)):
        extra_candidates.extend(str(p) for p in spec_extra_raw if p)
    elif isinstance(spec_extra_raw, str) and spec_extra_raw.strip():
        extra_candidates.append(spec_extra_raw.strip())
    for item in args.extra_parts or []:
        extra_candidates.extend(_parse_str_list(item))
    extra_paths = [
        p for p in (_resolve_existing_path(x, spec_dir=spec_dir) for x in _dedupe_preserve_order(extra_candidates))
        if p is not None
    ]

    spec_replace = bool(getattr(lib_cfg, "replace_base", False)) if lib_cfg is not None else False
    replace_base = bool(args.replace_base or spec_replace)

    spec_excl = list(getattr(lib_cfg, "exclude_parts", None) or ()) if lib_cfg is not None else []
    cli_excl = _parse_str_list(args.exclude_parts)
    exclude_parts = _dedupe_preserve_order([*spec_excl, *cli_excl])

    pin_parts = _normalize_pin_parts(getattr(lib_cfg, "pin_parts", None) if lib_cfg is not None else None)
    spec_hill_n_bounds = _normalize_hill_n_bounds(
        getattr(lib_cfg, "hill_n_bounds", None) if lib_cfg is not None else None
    )

    use_library_bounds = (not args.no_library_bounds) and (pairing_mode != "off")
    lib_bounds: Optional[LibraryBounds] = None
    parts_lib_dict: Optional[Dict[str, Any]] = None
    warnings: Tuple[str, ...] = ()

    if use_library_bounds:
        if replace_base and not extra_paths:
            raise ValueError(
                "replace_base=True requires at least one extra parts library (--extra-parts or spec.interface.library.extra_parts_lib)."
            )
        if base_path is None and not extra_paths:
            print(
                "[train_supergraph] NOTE: no --parts / extra_parts_lib provided; "
                "attempting default load_parts_library(base_path=None)."
            )
        try:
            parts_lib_dict = load_parts_library(
                base_path=base_path,
                extra_paths=extra_paths or None,
                replace_base=replace_base,
            )
        except Exception as exc:
            if args.strict_library:
                raise
            print(f"[train_supergraph] WARNING: failed to load parts library ({exc}); using fallback defaults.")
            parts_lib_dict = None

        if parts_lib_dict is not None:
            allow_empty_nodes = bool(direct or design_mode in ("scaffold", "retune", "evaluate"))
            lib_bounds = derive_library_bounds(
                parts_lib_dict,
                pairing_mode=pairing_mode,
                pin_parts=pin_parts,
                exclude_parts=exclude_parts or None,
                spec_hill_n_bounds=spec_hill_n_bounds,
                sensor_names=list(spec.interface.sensors),
                allow_empty_nodes=allow_empty_nodes,
                intersect_spec_hill_n=True,
            )
            fallback_hill_n = spec_hill_n_bounds or (1.2, 3.8)
            resolved = resolve_library_bounds(
                spec_hill_n_bounds=fallback_hill_n,
                library_bounds=lib_bounds,
                exclude_parts=exclude_parts or None,
                pin_parts=pin_parts,
                strict_library_features=bool(args.strict_library_features),
            )
            warnings = tuple(getattr(resolved, "warnings", ()) or ())
            available_families = tuple(lib_bounds.available_families)
            bounds_source = str(getattr(resolved, "source", "library_bounds"))
            sequestration_allowed = bool(getattr(resolved, "allow_sequestration", lib_bounds.sequestration_allowed))
            has_sensor_ifaces = bool(lib_bounds.has_sensor_interfaces)
            library_version = str(lib_bounds.library_version)
            effective_family_bounds = {
                fam: {k: [float(v[0]), float(v[1])] for k, v in fdict.items()}
                for fam, fdict in resolved.family_bounds.items()
            }
            effective_host_load = {
                fam: [float(v[0]), float(v[1])]
                for fam, v in resolved.family_host_load.items()
            }
            effective_iface_k = {
                fam: [float(v[0]), float(v[1])]
                for fam, v in resolved.interface_k_bounds.items()
            }
            effective_iface_n = {
                fam: [float(v[0]), float(v[1])]
                for fam, v in resolved.interface_n_bounds.items()
            }
            effective_k_seq = (
                [float(resolved.sequestration_k_bounds[0]), float(resolved.sequestration_k_bounds[1])]
                if resolved.sequestration_k_bounds is not None
                else None
            )
        else:
            available_families = ("protein", "srna")
            bounds_source = "fallback_defaults"
            sequestration_allowed = True
            has_sensor_ifaces = False
            library_version = "unavailable"
            effective_family_bounds = {}
            effective_host_load = {}
            effective_iface_k = {}
            effective_iface_n = {}
            effective_k_seq = None
    else:
        available_families = ("protein", "srna")
        bounds_source = "disabled_fallback_defaults"
        sequestration_allowed = True
        has_sensor_ifaces = False
        library_version = "disabled"
        effective_family_bounds = {}
        effective_host_load = {}
        effective_iface_k = {}
        effective_iface_n = {}
        effective_k_seq = None

    lib_kwargs: Dict[str, Any] = {
        "library_bounds": lib_bounds,
        "exclude_parts": exclude_parts or None,
        "pin_parts": pin_parts,
        "bounds_log_margin": float(args.bounds_log_margin),
        "bound_sensors": bool(args.bound_sensors),
        "strict_library": bool(args.strict_library),
        "strict_library_features": bool(args.strict_library_features),
    }

    library_meta: Dict[str, Any] = {
        "enabled": bool(use_library_bounds and lib_bounds is not None),
        "source": bounds_source,
        "library_version": library_version,
        "base_path": base_path,
        "extra_paths": extra_paths,
        "replace_base": replace_base,
        "pairing_mode": pairing_mode,
        "exclude_parts": exclude_parts,
        "pin_parts": pin_parts,
        "spec_hill_n_bounds": list(spec_hill_n_bounds) if spec_hill_n_bounds is not None else None,
        "bounds_log_margin": float(args.bounds_log_margin),
        "bound_sensors": bool(args.bound_sensors),
        "strict_library": bool(args.strict_library),
        "strict_library_features": bool(args.strict_library_features),
        "available_families": list(available_families),
        "sequestration_allowed": sequestration_allowed,
        "has_sensor_interfaces": has_sensor_ifaces,
        "effective_bounds": {
            "family_bounds": effective_family_bounds,
            "family_host_load": effective_host_load,
            "interface_k_bounds": effective_iface_k,
            "interface_n_bounds": effective_iface_n,
            "sequestration_k_bounds": effective_k_seq,
        },
        "warnings": list(warnings),
    }
    return lib_bounds, lib_kwargs, library_meta


def _log_effective_bounds(topo: SupergraphTopology, label: str, srna_deg_rate: float) -> None:
    print(f"[train_supergraph] {label} | srna_deg_rate={srna_deg_rate:g} | bounds_source={topo.bounds_source}")
    if hasattr(topo, "describe_bounds") and callable(topo.describe_bounds):
        print(topo.describe_bounds())
        return
    print(
        f"  families={topo.available_families} | allow_seq={topo.allow_sequestration} "
        f"| n_nodes={len(topo.nodes)} | log_margin={topo.bounds_log_margin}"
    )
    if topo.nodes:
        tau_lo, tau_hi = np.asarray(topo.tau_lo, dtype=float), np.asarray(topo.tau_hi, dtype=float)
        a0_lo, a0_hi = np.asarray(topo.a0_lo, dtype=float), np.asarray(topo.a0_hi, dtype=float)
        am_lo, am_hi = np.asarray(topo.am_lo, dtype=float), np.asarray(topo.am_hi, dtype=float)
        print(
            f"  tau=[{tau_lo.min():.2f}, {tau_hi.max():.2f}] | "
            f"alpha_0=[{a0_lo.min():.3f}, {a0_hi.max():.2f}] | "
            f"alpha_max=[{am_lo.min():.2f}, {am_hi.max():.2f}]"
        )
    k_lo = np.exp(np.asarray(topo.log_k_lo, dtype=float))
    k_hi = np.exp(np.asarray(topo.log_k_hi, dtype=float))
    n_lo = np.asarray(topo.hill_n_lo, dtype=float)
    n_hi = np.asarray(topo.hill_n_hi, dtype=float)
    print(
        f"  k_half=[{k_lo.min():.2f}, {k_hi.max():.2f}] | "
        f"hill_n=[{n_lo.min():.2f}, {n_hi.max():.2f}] | k_seq_max={float(topo.k_seq_max):.3g}"
    )


# ---------------------------------------------------------------------------
# Portfolio Enumeration & Filtering
# ---------------------------------------------------------------------------


def _parse_portfolio_entry(entry: Any) -> Tuple[int, int]:
    if isinstance(entry, Mapping):
        return (int(entry.get("protein", 0)), int(entry.get("srna", 0)))
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return (int(entry[0]), int(entry[1]))
    if hasattr(entry, "protein") and hasattr(entry, "srna"):
        n_p, n_s = int(entry.protein), int(entry.srna)
        if n_p < 0 or n_s < 0:
            raise ValueError(f"Portfolio counts must be non-negative: {entry!r}")
        return (n_p, n_s)
    raise ValueError(f"Unsupported portfolio entry format: {entry!r}")


def _filter_portfolios_by_library(
    portfolios: List[Tuple[int, int]],
    available_families: Tuple[str, ...],
    seed_counts: Tuple[int, int] = (0, 0),
    is_scaffold: bool = False,
) -> List[Tuple[int, int]]:
    avail = set(available_families)
    has_prot = "protein" in avail
    has_srna = "srna" in avail
    seed_p, seed_s = seed_counts

    kept: List[Tuple[int, int]] = []
    for n_p, n_s in portfolios:
        if is_scaffold:
            if (n_p > seed_p and not has_prot) or (n_s > seed_s and not has_srna):
                continue
        else:
            if (n_p > 0 and not has_prot) or (n_s > 0 and not has_srna):
                continue
        kept.append((n_p, n_s))
    return kept


def _build_portfolios(
    spec: Any,
    design_mode: str,
    available_families: Tuple[str, ...],
    seed_counts: Tuple[int, int] = (0, 0),
    max_portfolios: Optional[int] = None,
) -> List[Tuple[int, int]]:
    sg_cfg = getattr(spec.interface, "supergraph", None)
    lib_cfg = getattr(spec.interface, "library", None)
    direct = bool(
        (getattr(sg_cfg, "direct_sensor_actuation", False) if sg_cfg is not None else False)
        or (getattr(lib_cfg, "direct_sensor_actuation", False) if lib_cfg is not None else False)
    )
    raw_portfolios = getattr(sg_cfg, "node_portfolios", None) if sg_cfg is not None else None
    max_nodes_cfg = getattr(sg_cfg, "max_nodes", None) if sg_cfg is not None else None
    if max_nodes_cfg is None and lib_cfg is not None:
        max_nodes_cfg = getattr(lib_cfg, "max_nodes", None)

    portfolios: List[Tuple[int, int]] = []
    if design_mode == "scaffold":
        sp, ss = seed_counts
        portfolios.append((sp, ss))
        if raw_portfolios:
            for item in raw_portfolios:
                np_, ns_ = _parse_portfolio_entry(item)
                if np_ >= sp and ns_ >= ss:
                    if max_nodes_cfg is None or (np_ + ns_) <= int(max_nodes_cfg):
                        portfolios.append((np_, ns_))
        else:
            max_n = int(max_nodes_cfg) if max_nodes_cfg is not None else (sp + ss + 2)
            for total in range(sp + ss + 1, max_n + 1):
                for dp in range(total - (sp + ss) + 1):
                    ds = (total - (sp + ss)) - dp
                    portfolios.append((sp + dp, ss + ds))
    else:
        if direct:
            portfolios.append((0, 0))
        if raw_portfolios:
            for item in raw_portfolios:
                portfolios.append(_parse_portfolio_entry(item))
        else:
            portfolios.extend([(1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (1, 2)])

    # Deduplicate preserving order
    unique: List[Tuple[int, int]] = []
    seen = set()
    for p in portfolios:
        if p[0] < 0 or p[1] < 0:
            continue
        if p not in seen:
            seen.add(p)
            unique.append(p)

    filtered = _filter_portfolios_by_library(
        unique,
        available_families=available_families,
        seed_counts=seed_counts,
        is_scaffold=(design_mode == "scaffold"),
    )
    dropped = [p for p in unique if p not in filtered]
    if dropped:
        print(
            f"[train_supergraph] Filtered out portfolios incompatible with available_families={available_families}: {dropped}"
        )

    if max_portfolios is not None and max_portfolios > 0:
        filtered = filtered[: int(max_portfolios)]
    return filtered


# ---------------------------------------------------------------------------
# Pytree & Initialization Utilities
# ---------------------------------------------------------------------------


def _stack_pytrees(trees: Sequence[Any]) -> Any:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *trees)


def _slice_pytree(tree: Any, idx: int) -> Any:
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def _replace_raw_logits(
    raw: RawSupergraphParams,
    logit_w_plus: jnp.ndarray,
    logit_w_minus: jnp.ndarray,
) -> RawSupergraphParams:
    if dataclasses.is_dataclass(raw):
        return dataclasses.replace(raw, logit_w_plus=logit_w_plus, logit_w_minus=logit_w_minus)
    return RawSupergraphParams(
        raw_tau=raw.raw_tau,
        raw_alpha_0=raw.raw_alpha_0,
        raw_alpha_max=raw.raw_alpha_max,
        logit_w_plus=logit_w_plus,
        logit_w_minus=logit_w_minus,
        srna_null_logit=raw.srna_null_logit,
        raw_log_k_plus=raw.raw_log_k_plus,
        raw_log_k_minus=raw.raw_log_k_minus,
        raw_n_plus=raw.raw_n_plus,
        raw_n_minus=raw.raw_n_minus,
        raw_k_seq=raw.raw_k_seq,
    )


def _apply_antithetic_sensor_bias(
    raw: RawSupergraphParams,
    topo: SupergraphTopology,
    seed_idx: int,
    constraints: Optional[SupergraphConstraints] = None,
    magnitude: float = 0.55,
) -> RawSupergraphParams:
    """Break sensor-edge sign symmetry across paired seeds without touching locked edges."""
    if raw.logit_w_plus.size == 0 or magnitude <= 0.0:
        return raw
    sensor_set = set(topo.sensors)
    sensor_rows = [i for i, src in enumerate(topo.masks.sources) if src in sensor_set]
    if not sensor_rows:
        return raw

    sign = float(magnitude) if (seed_idx % 2 == 0) else -float(magnitude)
    m_plus = np.asarray(topo.M_plus, dtype=float)
    m_minus = np.asarray(topo.M_minus, dtype=float)
    lp = np.array(raw.logit_w_plus, dtype=np.float64, copy=True)
    lm = np.array(raw.logit_w_minus, dtype=np.float64, copy=True)

    lock_wp = (
        np.asarray(constraints.lock_w_plus, dtype=bool)
        if constraints is not None
        else np.zeros_like(lp, dtype=bool)
    )
    lock_wm = (
        np.asarray(constraints.lock_w_minus, dtype=bool)
        if constraints is not None
        else np.zeros_like(lm, dtype=bool)
    )

    for r in sensor_rows:
        plus_mask = (m_plus[r, :] > 0.5) & (~lock_wp[r, :])
        minus_mask = (m_minus[r, :] > 0.5) & (~lock_wm[r, :])
        lp[r, plus_mask] += sign
        lm[r, minus_mask] -= sign

    return _replace_raw_logits(
        raw,
        jnp.asarray(lp, dtype=raw.logit_w_plus.dtype),
        jnp.asarray(lm, dtype=raw.logit_w_minus.dtype),
    )


def _extract_aux_components(
    aux: Mapping[str, Any],
    fallback_loss: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Read (loss_track, loss_burden, loss_safety) safely from compute_supergraph_loss aux."""
    zero = jnp.array(0.0, dtype=jnp.float64)
    track = jnp.asarray(aux.get("loss_track", fallback_loss), dtype=jnp.float64)
    burden = jnp.asarray(
        aux.get("loss_burden", aux.get("burden_mean", aux.get("burden", zero))),
        dtype=jnp.float64,
    )
    safety = jnp.asarray(
        aux.get("loss_safety", aux.get("safety_loss", aux.get("safety", zero))),
        dtype=jnp.float64,
    )
    return track, burden, safety


# ---------------------------------------------------------------------------
# Batched JAX Optimization Runners
# ---------------------------------------------------------------------------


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
    lambda_part_snap: float = 0.0,
    part_snap_temp: float = 0.25,
    constraints: Optional[SupergraphConstraints] = None,
) -> Any:
    schedule = optax.cosine_decay_schedule(
        init_value=float(lr),
        decay_steps=max(int(n_steps), 1),
        alpha=0.1,
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    steps_denom = float(max(int(n_steps) - 1, 1))

    def _relax_one(
        raw_init: RawSupergraphParams,
        lambda_node: jnp.ndarray,
        lambda_sparse: jnp.ndarray,
        lambda_burden: jnp.ndarray,
    ) -> Tuple[RawSupergraphParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        opt_state = optimizer.init(raw_init)

        def _body(carry: Tuple[RawSupergraphParams, Any], step_i: jnp.ndarray):
            raw, st = carry
            frac = step_i.astype(jnp.float64) / steps_denom
            reg_ramp = jnp.minimum(1.0, frac / 0.30)
            srna_temp = 1.0 - 0.75 * frac

            def _loss_fn(x: RawSupergraphParams):
                return compute_supergraph_loss(
                    plant=plant,
                    topo=topo,
                    raw=x,
                    t_grid_min=t_grid_j,
                    track_refs=track_refs_j,
                    ref_scales=ref_scales_j,
                    dtmax=dtmax,
                    lambda_burden=lambda_burden,
                    lambda_node=lambda_node,
                    lambda_sparse=lambda_sparse,
                    lambda_safety=lambda_safety,
                    lambda_mutex=lambda_mutex,
                    reg_ramp=reg_ramp,
                    srna_temp=srna_temp,
                    fixed_masks=None,
                    constraints=constraints,
                    lambda_part_snap=lambda_part_snap * reg_ramp,
                    part_snap_temp=part_snap_temp,
                )

            (_, _), grads = jax.value_and_grad(_loss_fn, has_aux=True)(raw)
            grads = jax.tree_util.tree_map(
                lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads
            )
            updates, st_next = optimizer.update(grads, st, raw)
            raw_next = optax.apply_updates(raw, updates)
            return (raw_next, st_next), None

        (raw_fin, _), _ = jax.lax.scan(
            _body, (raw_init, opt_state), jnp.arange(int(n_steps))
        )
        loss_fin, aux_fin = compute_supergraph_loss(
            plant=plant,
            topo=topo,
            raw=raw_fin,
            t_grid_min=t_grid_j,
            track_refs=track_refs_j,
            ref_scales=ref_scales_j,
            dtmax=dtmax,
            lambda_burden=lambda_burden,
            lambda_node=lambda_node,
            lambda_sparse=lambda_sparse,
            lambda_safety=lambda_safety,
            lambda_mutex=lambda_mutex,
            reg_ramp=1.0,
            srna_temp=0.25,
            fixed_masks=None,
            constraints=constraints,
            lambda_part_snap=lambda_part_snap,
            part_snap_temp=part_snap_temp,
        )
        track_fin, _, safety_fin = _extract_aux_components(aux_fin, loss_fin)
        return raw_fin, loss_fin, track_fin, safety_fin

    return jax.jit(jax.vmap(_relax_one, in_axes=(0, 0, 0, 0)))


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
    lambda_part_snap: float = 0.0,
    part_snap_temp: float = 0.25,
    constraints: Optional[SupergraphConstraints] = None,
) -> Any:
    schedule = optax.cosine_decay_schedule(
        init_value=float(lr),
        decay_steps=max(int(n_steps), 1),
        alpha=0.1,
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))

    def _refit_one(
        raw_init: RawSupergraphParams,
        fixed_masks: FixedTopologyMasks,
        lambda_burden: jnp.ndarray,
    ) -> Tuple[RawSupergraphParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        opt_state = optimizer.init(raw_init)
        inf = jnp.array(jnp.inf, dtype=jnp.float64)

        def _loss_fn(x: RawSupergraphParams):
            return compute_supergraph_loss(
                plant=plant,
                topo=topo,
                raw=x,
                t_grid_min=t_grid_j,
                track_refs=track_refs_j,
                ref_scales=ref_scales_j,
                dtmax=dtmax,
                lambda_burden=lambda_burden,
                lambda_node=0.0,
                lambda_sparse=0.0,
                lambda_safety=lambda_safety,
                lambda_mutex=0.0,
                reg_ramp=1.0,
                srna_temp=0.25,
                fixed_masks=fixed_masks,
                constraints=constraints,
                lambda_part_snap=lambda_part_snap,
                part_snap_temp=part_snap_temp,
            )

        def _body(carry, _step_i):
            raw, st, best_raw, best_loss, best_track, best_burden, best_safety = carry
            (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(raw)
            track, burden, safety = _extract_aux_components(aux, loss)

            is_better = jnp.isfinite(loss) & (loss < best_loss)
            best_raw = jax.tree_util.tree_map(
                lambda a, b: jnp.where(is_better, a, b), raw, best_raw
            )
            best_loss = jnp.where(is_better, loss, best_loss)
            best_track = jnp.where(is_better, track, best_track)
            best_burden = jnp.where(is_better, burden, best_burden)
            best_safety = jnp.where(is_better, safety, best_safety)

            grads = jax.tree_util.tree_map(
                lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads
            )
            updates, st_next = optimizer.update(grads, st, raw)
            raw_next = optax.apply_updates(raw, updates)
            return (raw_next, st_next, best_raw, best_loss, best_track, best_burden, best_safety), None

        (_, _, best_raw, best_loss, best_track, best_burden, best_safety), _ = jax.lax.scan(
            _body,
            (raw_init, opt_state, raw_init, inf, inf, inf, inf),
            jnp.arange(int(n_steps)),
        )

        # Evaluate final point too in case last step beat prior best
        loss_fin, aux_fin = _loss_fn(best_raw)
        track_fin, burden_fin, safety_fin = _extract_aux_components(aux_fin, loss_fin)
        return best_raw, loss_fin, track_fin, burden_fin, safety_fin

    return jax.jit(jax.vmap(_refit_one, in_axes=(0, 0, 0)))


def _score_candidate_unified(
    plant: Any,
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    fixed_masks: FixedTopologyMasks,
    t_grid_j: jnp.ndarray,
    track_refs_j: Dict[str, jnp.ndarray],
    ref_scales_j: Dict[str, jnp.ndarray],
    dtmax: float,
    lambda_burden: float,
    lambda_safety: float,
    prune_threshold: float,
    seq_threshold: float,
    direct_sensor_actuation: bool,
    portfolio: Tuple[int, int],
    constraints: Optional[SupergraphConstraints] = None,
    seed_meta: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    pruned = prune_supergraph(
        topo=topo,
        raw=raw,
        prune_threshold=prune_threshold,
        direct_sensor_actuation=direct_sensor_actuation,
        seq_threshold=seq_threshold,
        fixed_masks_override=fixed_masks,
        constraints=constraints,
        seed_meta=seed_meta,
    )
    if pruned is None:
        return None
    circuit, canon_masks = pruned
    thash = canonical_topology_hash(circuit)

    loss_val, aux = compute_supergraph_loss(
        plant=plant,
        topo=topo,
        raw=raw,
        t_grid_min=t_grid_j,
        track_refs=track_refs_j,
        ref_scales=ref_scales_j,
        dtmax=dtmax,
        lambda_burden=lambda_burden,
        lambda_node=0.0,
        lambda_sparse=0.0,
        lambda_safety=lambda_safety,
        lambda_mutex=0.0,
        reg_ramp=1.0,
        srna_temp=0.25,
        fixed_masks=canon_masks,
        constraints=constraints,
        lambda_part_snap=0.0,
    )
    track_j, burden_j, safety_j = _extract_aux_components(aux, loss_val)
    loss_f = float(loss_val)
    track_f = float(track_j)
    burden_f = float(burden_j)
    safety_f = float(safety_j)
    if not (np.isfinite(loss_f) and np.isfinite(track_f) and np.isfinite(burden_f) and np.isfinite(safety_f)):
        return None

    nodes = circuit.get("nodes", [])
    edges = circuit.get("edges", [])
    seq = circuit.get("sequestration", [])

    record: Dict[str, Any] = {
        "topology_hash": thash,
        "portfolio": {"protein": int(portfolio[0]), "srna": int(portfolio[1])},
        "circuit": circuit,
        "metrics": {
            "tracking_mse_norm": track_f,
            "burden_mean": burden_f,
            "safety_loss": safety_f,
            "loss_total": loss_f,
            "n_nodes": int(len(nodes)),
            "n_edges": int(len(edges)),
            "n_seq": int(len(seq)),
            "lambda_burden": float(lambda_burden),
        },
        "meta": dict(meta or {}),
    }
    return record


# ---------------------------------------------------------------------------
# Diverse 3-Tier Top-K Selection
# ---------------------------------------------------------------------------


def _sensor_sign_signature(circuit: Dict[str, Any], sensors: Sequence[str]) -> Tuple[Tuple[str, str], ...]:
    sensor_set = set(sensors)
    sig = sorted(
        (str(e.get("source", "")), str(e.get("mode", "")))
        for e in circuit.get("edges", [])
        if str(e.get("source", "")) in sensor_set
    )
    return tuple(sig)


def _is_dominated_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    """True if b dominates a (smaller is better on all 3 objectives)."""
    return (
        b[0] <= a[0] and b[1] <= a[1] and b[2] <= a[2]
        and (b[0] < a[0] or b[1] < a[1] or b[2] < a[2])
    )


def _select_diverse_top_k(
    candidates: List[Dict[str, Any]],
    sensors: Sequence[str],
    top_k: int,
    safety_thr: float = 0.05,
) -> List[Dict[str, Any]]:
    if not candidates or top_k <= 0:
        return []

    def _sort_key(c: Dict[str, Any]) -> Tuple[bool, float, float, float]:
        m = c["metrics"]
        return (
            float(m["safety_loss"]) >= safety_thr,
            float(m["loss_total"]),
            float(m["tracking_mse_norm"]),
            float(m["burden_mean"]),
        )

    selected: Dict[str, Dict[str, Any]] = {}

    # Tier 1: best candidate per sensor-sign niche
    niches: Dict[Tuple[Tuple[str, str], ...], List[Dict[str, Any]]] = {}
    for c in candidates:
        sig = _sensor_sign_signature(c["circuit"], sensors)
        niches.setdefault(sig, []).append(c)
    for sig, group in sorted(niches.items(), key=lambda kv: min(kv[1], key=_sort_key)["metrics"]["tracking_mse_norm"]):
        best = min(group, key=_sort_key)
        th = best["topology_hash"]
        if th not in selected and len(selected) < top_k:
            item = dict(best)
            item["selection_tag"] = "niche_best"
            selected[th] = item

    # Tier 2: 3D Pareto front (tracking_mse_norm, burden_mean, n_nodes) among safe candidates
    safe = [c for c in candidates if float(c["metrics"]["safety_loss"]) < safety_thr]
    objs = {
        c["topology_hash"]: (
            float(c["metrics"]["tracking_mse_norm"]),
            float(c["metrics"]["burden_mean"]),
            float(c["metrics"]["n_nodes"]),
        )
        for c in safe
    }
    pareto_safe: List[Dict[str, Any]] = []
    for c in safe:
        th = c["topology_hash"]
        oa = objs[th]
        if not any(other["topology_hash"] != th and _is_dominated_3d(oa, objs[other["topology_hash"]]) for other in safe):
            pareto_safe.append(c)
    for c in sorted(pareto_safe, key=_sort_key):
        if len(selected) >= top_k:
            break
        th = c["topology_hash"]
        if th not in selected:
            item = dict(c)
            item["selection_tag"] = "pareto_3d"
            selected[th] = item

    # Tier 3: fill remaining slots by overall rank
    for c in sorted(candidates, key=_sort_key):
        if len(selected) >= top_k:
            break
        th = c["topology_hash"]
        if th not in selected:
            item = dict(c)
            item["selection_tag"] = "top_rank"
            selected[th] = item

    return sorted(selected.values(), key=_sort_key)[:top_k]


def _maybe_keep_candidate(
    store: Dict[str, Dict[str, Any]],
    cand: Dict[str, Any],
    safety_thr: float = 0.05,
) -> None:
    th = cand["topology_hash"]
    if th not in store:
        store[th] = cand
        return
    prev = store[th]
    new_key = (
        float(cand["metrics"]["safety_loss"]) >= safety_thr,
        float(cand["metrics"]["loss_total"]),
        float(cand["metrics"]["tracking_mse_norm"]),
    )
    old_key = (
        float(prev["metrics"]["safety_loss"]) >= safety_thr,
        float(prev["metrics"]["loss_total"]),
        float(prev["metrics"]["tracking_mse_norm"]),
    )
    if new_key < old_key:
        store[th] = cand


# ---------------------------------------------------------------------------
# Report Rendering
# ---------------------------------------------------------------------------


def _render_report(payload: Dict[str, Any]) -> str:
    hp = payload.get("hyperparams", {})
    lib = hp.get("library", {})
    lines: List[str] = [
        f"# Stage 3 Supergraph Report — `{payload.get('spec_name', '')}`",
        "",
        f"- **design_mode:** `{payload.get('design_mode')}`",
        f"- **use_oracle_target:** `{payload.get('use_oracle_target')}`",
        f"- **elapsed_sec:** `{payload.get('elapsed_sec')}`",
        f"- **profile:** `{hp.get('profile')}` (relax={hp.get('relax_steps')}, refit={hp.get('refit_steps')}, seeds={hp.get('n_seeds')})",
        f"- **kinetics:** `activate_gain={hp.get('activate_gain')}`, `srna_deg_rate={hp.get('srna_deg_rate')}`, `k_seq_max={hp.get('k_seq_max')}`",
        f"- **thresholds:** `prune={hp.get('prune_threshold')}`, `seq={hp.get('seq_threshold')}`, `direct_sensor_actuation={hp.get('direct_sensor_actuation')}`",
        f"- **library:** source=`{lib.get('source')}`, pairing_mode=`{lib.get('pairing_mode')}`, "
        f"families=`{lib.get('available_families')}`, sequestration=`{lib.get('sequestration_allowed')}`, "
        f"replace_base=`{lib.get('replace_base')}`, bounds_log_margin=`{lib.get('bounds_log_margin')}`",
    ]
    if lib.get("exclude_parts"):
        lines.append(f"- **exclude_parts:** `{lib.get('exclude_parts')}`")
    if lib.get("warnings"):
        lines.append(f"- **library_warnings:** `{lib.get('warnings')}`")

    eff = lib.get("effective_bounds", {})
    if eff.get("family_bounds"):
        lines.append("")
        lines.append("## Effective Library Bounds")
        lines.append("")
        for fam, fdict in eff["family_bounds"].items():
            hl = eff.get("family_host_load", {}).get(fam)
            ik = eff.get("interface_k_bounds", {}).get(fam)
            in_ = eff.get("interface_n_bounds", {}).get(fam)
            lines.append(
                f"- **{fam}:** nodes={fdict}, host_load={hl}, k_half={ik}, hill_n={in_}"
            )
        if eff.get("sequestration_k_bounds") is not None:
            lines.append(f"- **sequestration:** k_seq={eff['sequestration_k_bounds']}")

    cands = payload.get("candidates", [])
    lines.extend(["", "## Ranked Candidates", ""])
    if not cands:
        lines.append("_No valid candidates survived pruning and scoring._")
        return "\n".join(lines) + "\n"

    lines.append(
        "| Rank | Tag | Portfolio | Nodes | Edges | Seq | MSE | Burden | Safety | Loss | Ablated | Hash |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for c in cands:
        m = c["metrics"]
        p = c["portfolio"]
        meta = c.get("meta", {})
        lines.append(
            f"| {c.get('rank', '-')} | {c.get('selection_tag', '-')} | "
            f"{p.get('protein', 0)}P/{p.get('srna', 0)}S | "
            f"{m.get('n_nodes', 0)} | {m.get('n_edges', 0)} | {m.get('n_seq', 0)} | "
            f"{m.get('tracking_mse_norm', 0.0):.5f} | {m.get('burden_mean', 0.0):.4f} | "
            f"{m.get('safety_loss', 0.0):.4f} | {m.get('loss_total', 0.0):.5f} | "
            f"{'yes' if meta.get('is_ablated') else 'no'} | `{str(c.get('topology_hash', ''))[:10]}` |"
        )

    lines.extend(["", "## Candidate Topologies", ""])
    for c in cands:
        circ = c["circuit"]
        lines.append(f"### #{c.get('rank', '-')} (`{str(c.get('topology_hash', ''))[:10]}`, {c.get('selection_tag', '-')})")
        nodes_str = [
            f"{n['id']}:{n['family']}(tau={n.get('tau_min', 0):.1f}, a0={n.get('alpha_0', 0):.2f}, am={n.get('alpha_max', 0):.1f})"
            for n in circ.get("nodes", [])
        ]
        edges_str = [
            f"{e['source']} --{e['mode']}--> {e['target']} (K={e.get('k_half', 0):.1f}, n={e.get('hill_n', 0):.2f})"
            for e in circ.get("edges", [])
        ]
        lines.append(f"- **Nodes:** {', '.join(nodes_str) if nodes_str else 'none'}")
        lines.append(f"- **Edges:** {'; '.join(edges_str) if edges_str else 'none'}")
        seq = circ.get("sequestration", [])
        if seq:
            seq_str = [
                f"{q.get('node_a', q.get('species_a'))}<->{q.get('node_b', q.get('species_b'))}(k={q.get('k_seq', 0):.3g})"
                for q in seq
            ]
            lines.append(f"- **Sequestration:** {'; '.join(seq_str)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3: JAX+Diffrax Supergraph Controller Trainer")
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json or YAML spec.")
    parser.add_argument("--parts", default=None, help="Base parts library JSON (loaded for both YAML and JSON specs).")
    parser.add_argument("--extra-parts", action="append", default=None, help="Additional parts library JSON (repeatable or comma-separated).")
    parser.add_argument("--replace-base", action="store_true", help="Ignore base library and use only --extra-parts.")
    parser.add_argument("--pairing-mode", choices=["off", "prefer", "strict"], default=None, help="Override spec pairing_mode.")
    parser.add_argument("--exclude-parts", default=None, help="Comma-separated part IDs to exclude (merged with spec).")
    parser.add_argument("--bounds-log-margin", type=float, default=DEFAULT_BOUNDS_LOG_MARGIN)
    parser.add_argument("--bound-sensors", action="store_true", help="Use library sensor_interfaces bounds for sensor edges.")
    parser.add_argument("--strict-library", action="store_true", help="Fail if parts library loading/bounds fail.")
    parser.add_argument("--strict-library-features", action="store_true", help="Disable missing optional library features (e.g. sequestration).")
    parser.add_argument("--no-library-bounds", action="store_true", help="Ignore library bounds and use supergraph fallback defaults.")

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
    parser.add_argument("--lambda-part-snap", type=float, default=0.0)
    parser.add_argument("--part-snap-temp", type=float, default=0.25)
    parser.add_argument("--part-snap-in-refit", action="store_true", help="Also apply lambda_part_snap during Refit.")
    parser.add_argument("--relax-safety-penalty", type=float, default=2.0, help="Safety weight when deduplicating Relax runs.")

    parser.add_argument("--layout", default=None, help="Optional supergraph layout override (e.g. flat, layered).")
    parser.add_argument("--activate-gain", type=float, default=DEFAULT_ACTIVATE_GAIN)
    parser.add_argument("--srna-deg-rate", type=float, default=DEFAULT_SRNA_DEG_RATE)
    parser.add_argument("--k-seq-max", type=float, default=None)
    parser.add_argument("--prune-threshold", type=float, default=DEFAULT_PRUNE_THRESHOLD)
    parser.add_argument("--seq-threshold", type=float, default=DEFAULT_SEQ_THRESHOLD)
    parser.add_argument("--ablation-tol", type=float, default=DEFAULT_ABLATION_TOL)
    parser.add_argument("--ablation-safety-tol", type=float, default=DEFAULT_ABLATION_SAFETY_TOL)
    parser.add_argument("--ablation-burden-tol", type=float, default=DEFAULT_ABLATION_BURDEN_TOL)
    parser.add_argument("--no-antithetic-init", action="store_true", help="Disable ±0.55 sensor-sign antithetic init.")
    parser.add_argument("--max-portfolios", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--out-candidates", required=True)
    parser.add_argument("--out-report", default=None)
    return parser


def _write_outputs(payload: Dict[str, Any], out_candidates: str, out_report: Optional[str]) -> None:
    out_path = Path(out_candidates)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report = _render_report(payload)
    if out_report:
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(report, encoding="utf-8")
    print()
    print(report)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    t0 = time.perf_counter()
    spec_path = Path(args.spec)
    spec = _load_spec(spec_path, args.parts)
    design_mode = str(spec.interface.design_mode)

    sg_cfg = getattr(spec.interface, "supergraph", None)
    direct = bool(getattr(sg_cfg, "direct_sensor_actuation", False)) if sg_cfg is not None else False
    layout = args.layout if args.layout is not None else (getattr(sg_cfg, "layout", None) if sg_cfg is not None else None)
    prune_thr = float(args.prune_threshold)
    seq_thr = float(args.seq_threshold)
    ablation_tol = float(args.ablation_tol)
    ablation_safety_tol = float(args.ablation_safety_tol)
    ablation_burden_tol = float(args.ablation_burden_tol)
    refit_snap = float(args.lambda_part_snap) if args.part_snap_in_refit else 0.0

    presets = {
        "quick": {"relax": 260, "refit": 220, "seeds": 2, "lb": "0.05,0.20", "ln": "0.01,0.04"},
        "standard": {"relax": 480, "refit": 340, "seeds": 3, "lb": "0.05,0.20", "ln": "0.005,0.02,0.06"},
        "full": {"relax": 750, "refit": 500, "seeds": 4, "lb": "0.02,0.10,0.30", "ln": "0.004,0.015,0.05"},
    }[args.profile]
    relax_steps = int(args.relax_steps if args.relax_steps is not None else presets["relax"])
    refit_steps = int(args.refit_steps if args.refit_steps is not None else presets["refit"])
    n_seeds = int(args.seeds if args.seeds is not None else presets["seeds"])
    lb_grid = _parse_float_list(args.lambda_burden if args.lambda_burden is not None else presets["lb"])
    ln_grid = _parse_float_list(args.lambda_node if args.lambda_node is not None else presets["ln"])

    lib_bounds, lib_kwargs, library_meta = _load_library_context(spec, spec_path, args)
    available_families = tuple(library_meta["available_families"])

    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None
    sensor_scales = _extract_sensor_scales(spec, oracle_payload)

    t_grid_min = np.linspace(0.0, float(spec.objective.t_horizon_min), int(args.grid_points))
    t_grid_j = jnp.asarray(t_grid_min, dtype=jnp.float64)
    dtmax = compute_dtmax(t_grid_min, cap_min=2.0)

    plant = compile_plant_jax(spec)
    _, track_refs_j, ref_scales_j = build_jax_targets(
        spec,
        t_grid_min,
        oracle_payload=oracle_payload,
        use_oracle_target=bool(args.use_oracle_target),
    )

    def _make_payload(ranked: List[Dict[str, Any]]) -> Dict[str, Any]:
        for i, item in enumerate(ranked, start=1):
            item["rank"] = i
        return {
            "stage": "03_supergraph_ode",
            "spec_name": spec.name,
            "design_mode": design_mode,
            "use_oracle_target": bool(args.use_oracle_target),
            "t_grid_min": t_grid_min.tolist(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "hyperparams": {
                "profile": args.profile,
                "relax_steps": relax_steps,
                "refit_steps": refit_steps,
                "n_seeds": n_seeds,
                "lr": float(args.lr),
                "lambda_burden_grid": lb_grid,
                "lambda_node_grid": ln_grid,
                "lambda_sparse_ratio": float(args.lambda_sparse_ratio),
                "lambda_safety": float(args.lambda_safety),
                "lambda_mutex": float(args.lambda_mutex),
                "lambda_part_snap": float(args.lambda_part_snap),
                "part_snap_temp": float(args.part_snap_temp),
                "part_snap_in_refit": bool(args.part_snap_in_refit),
                "relax_safety_penalty": float(args.relax_safety_penalty),
                "prune_threshold": prune_thr,
                "seq_threshold": seq_thr,
                "ablation_tol_rel": ablation_tol,
                "ablation_safety_tol": ablation_safety_tol,
                "ablation_burden_tol": ablation_burden_tol,
                "antithetic_init": not bool(args.no_antithetic_init),
                "activate_gain": float(args.activate_gain),
                "srna_deg_rate": float(args.srna_deg_rate),
                "k_seq_max": float(args.k_seq_max) if args.k_seq_max is not None else None,
                "direct_sensor_actuation": bool(direct),
                "grid_points": int(len(t_grid_min)),
                "layout": layout,
                "bounds_log_margin": float(args.bounds_log_margin),
                "bound_sensors": bool(args.bound_sensors),
                "strict_library": bool(args.strict_library),
                "strict_library_features": bool(args.strict_library_features),
                "library": library_meta,
            },
            "candidates": ranked,
        }

    controller_seed = getattr(spec, "controller_seed", None)

    # ------------------------------------------------------------------
    # Mode: evaluate
    # ------------------------------------------------------------------
    if design_mode == "evaluate":
        seed_topo, seed_constraints, seed_masks, seed_meta = build_seed_supergraph(
            spec=spec,
            plant=plant,
            sensor_scales=sensor_scales,
            extra_protein=0,
            extra_srna=0,
            layout=layout,
            activate_gain=float(args.activate_gain),
            srna_deg_rate=float(args.srna_deg_rate),
            k_seq_max=args.k_seq_max,
            force_lock_all=True,
            controller_seed=controller_seed,
            **lib_kwargs,
        )
        _log_effective_bounds(seed_topo, "evaluate", float(args.srna_deg_rate))
        n_p = len(seed_topo.protein_indices)
        n_s = len(seed_topo.srna_indices)
        raw_eval = init_params_from_seed(
            topo=seed_topo,
            seed=controller_seed if controller_seed is not None else seed_meta,
            sensor_scales=sensor_scales,
            mu_max=float(plant.mu_max),
            rng_key=jax.random.PRNGKey(0),
            auto_rescale_k_half=False,
            jitter_scale=0.0,
        )
        cand = _score_candidate_unified(
            plant=plant,
            topo=seed_topo,
            raw=raw_eval,
            fixed_masks=seed_masks,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            lambda_burden=float(lb_grid[0]),
            lambda_safety=float(args.lambda_safety),
            prune_threshold=prune_thr,
            seq_threshold=seq_thr,
            direct_sensor_actuation=True,
            portfolio=(n_p, n_s),
            constraints=seed_constraints,
            seed_meta=seed_meta,
            meta={"mode": "evaluate", "is_ablated": False},
        )
        ranked: List[Dict[str, Any]] = []
        if cand is not None:
            cand["selection_tag"] = "evaluate"
            ranked.append(cand)
        _write_outputs(_make_payload(ranked), args.out_candidates, args.out_report)
        return

    # ------------------------------------------------------------------
    # Mode: retune
    # ------------------------------------------------------------------
    if design_mode == "retune":
        seed_topo, seed_constraints, seed_masks, seed_meta = build_seed_supergraph(
            spec=spec,
            plant=plant,
            sensor_scales=sensor_scales,
            extra_protein=0,
            extra_srna=0,
            layout=layout,
            activate_gain=float(args.activate_gain),
            srna_deg_rate=float(args.srna_deg_rate),
            k_seq_max=args.k_seq_max,
            force_lock_all=False,
            controller_seed=controller_seed,
            **lib_kwargs,
        )
        _log_effective_bounds(seed_topo, "retune", float(args.srna_deg_rate))
        n_p = len(seed_topo.protein_indices)
        n_s = len(seed_topo.srna_indices)
        seed_src = controller_seed if controller_seed is not None else seed_meta

        raw_inits: List[RawSupergraphParams] = []
        masks_list: List[FixedTopologyMasks] = []
        lb_list: List[float] = []
        meta_list: List[Dict[str, Any]] = []
        base_key = jax.random.PRNGKey(7001)
        idx = 0
        for lb in lb_grid:
            for sd in range(n_seeds):
                k = jax.random.fold_in(base_key, idx)
                idx += 1
                raw_inits.append(
                    init_params_from_seed(
                        topo=seed_topo,
                        seed=seed_src,
                        sensor_scales=sensor_scales,
                        mu_max=float(plant.mu_max),
                        rng_key=k,
                        auto_rescale_k_half=False,
                        jitter_scale=(0.0 if sd == 0 else 0.2),
                    )
                )
                masks_list.append(seed_masks)
                lb_list.append(float(lb))
                meta_list.append({"mode": "retune", "seed": sd, "lambda_burden": float(lb), "is_ablated": False})

        refit_fn = _build_refit_runner(
            plant=plant,
            topo=seed_topo,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            n_steps=refit_steps,
            lr=float(args.lr),
            lambda_safety=float(args.lambda_safety),
            lambda_part_snap=refit_snap,
            part_snap_temp=float(args.part_snap_temp),
            constraints=seed_constraints,
        )
        best_raws_b, best_loss_b, _, _, best_safety_b = refit_fn(
            _stack_pytrees(raw_inits),
            _stack_pytrees(masks_list),
            jnp.asarray(lb_list, dtype=jnp.float64),
        )
        jax.block_until_ready(best_loss_b)
        losses_np = np.asarray(best_loss_b, dtype=np.float64)
        safeties_np = np.asarray(best_safety_b, dtype=np.float64)

        best_per_lb: Dict[float, int] = {}
        for i, lb in enumerate(lb_list):
            if not np.isfinite(losses_np[i]):
                continue
            cand_key = (safeties_np[i] >= 0.05, losses_np[i])
            if lb not in best_per_lb:
                best_per_lb[lb] = i
            else:
                j = best_per_lb[lb]
                prev_key = (safeties_np[j] >= 0.05, losses_np[j])
                if cand_key < prev_key:
                    best_per_lb[lb] = i

        ranked = []
        for lb in lb_grid:
            if lb not in best_per_lb:
                continue
            i = best_per_lb[lb]
            cand = _score_candidate_unified(
                plant=plant,
                topo=seed_topo,
                raw=_slice_pytree(best_raws_b, i),
                fixed_masks=seed_masks,
                t_grid_j=t_grid_j,
                track_refs_j=track_refs_j,
                ref_scales_j=ref_scales_j,
                dtmax=dtmax,
                lambda_burden=float(lb),
                lambda_safety=float(args.lambda_safety),
                prune_threshold=prune_thr,
                seq_threshold=seq_thr,
                direct_sensor_actuation=True,
                portfolio=(n_p, n_s),
                constraints=seed_constraints,
                seed_meta=seed_meta,
                meta=meta_list[i],
            )
            if cand is not None:
                cand["selection_tag"] = "retune"
                ranked.append(cand)

        ranked.sort(
            key=lambda c: (
                float(c["metrics"]["safety_loss"]) >= 0.05,
                float(c["metrics"]["loss_total"]),
                float(c["metrics"]["tracking_mse_norm"]),
            )
        )
        _write_outputs(_make_payload(ranked[: args.top_k]), args.out_candidates, args.out_report)
        return

    # ------------------------------------------------------------------
    # Modes: synthesize & scaffold
    # ------------------------------------------------------------------
    is_scaffold = design_mode == "scaffold"
    seed_counts = (0, 0)
    base_seed_meta: Optional[Dict[str, Any]] = None
    if is_scaffold:
        base_topo, _, _, base_seed_meta = build_seed_supergraph(
            spec=spec,
            plant=plant,
            sensor_scales=sensor_scales,
            extra_protein=0,
            extra_srna=0,
            layout=layout,
            activate_gain=float(args.activate_gain),
            srna_deg_rate=float(args.srna_deg_rate),
            k_seq_max=args.k_seq_max,
            force_lock_all=False,
            controller_seed=controller_seed,
            **lib_kwargs,
        )
        seed_counts = (len(base_topo.protein_indices), len(base_topo.srna_indices))

    portfolios = _build_portfolios(
        spec=spec,
        design_mode=design_mode,
        available_families=available_families,
        seed_counts=seed_counts,
        max_portfolios=args.max_portfolios,
    )
    if not portfolios:
        raise RuntimeError(
            f"No portfolios compatible with design_mode={design_mode!r}, "
            f"available_families={available_families}, direct_sensor_actuation={direct}."
        )

    print(
        f"[train_supergraph] mode={design_mode} | profile={args.profile} | "
        f"portfolios={portfolios} | lb={lb_grid} | ln={ln_grid} | seeds={n_seeds} | "
        f"srna_deg_rate={args.srna_deg_rate:g} | bounds_source={library_meta['source']}"
    )

    all_candidates_by_hash: Dict[str, Dict[str, Any]] = {}
    logged_bounds = False

    for n_p, n_s in portfolios:
        tp0 = time.perf_counter()
        constraints: Optional[SupergraphConstraints] = None
        seed_meta: Optional[Dict[str, Any]] = None

        if is_scaffold:
            extra_p = max(0, n_p - seed_counts[0])
            extra_s = max(0, n_s - seed_counts[1])
            topo, constraints, _, seed_meta = build_seed_supergraph(
                spec=spec,
                plant=plant,
                sensor_scales=sensor_scales,
                extra_protein=extra_p,
                extra_srna=extra_s,
                layout=layout,
                activate_gain=float(args.activate_gain),
                srna_deg_rate=float(args.srna_deg_rate),
                k_seq_max=args.k_seq_max,
                force_lock_all=False,
                controller_seed=controller_seed,
                **lib_kwargs,
            )
            seed_src = controller_seed if controller_seed is not None else (seed_meta or base_seed_meta)
        else:
            nodes = make_portfolio_nodes(n_p, n_s, available_families=available_families)
            topo = build_supergraph_topology(
                spec=spec,
                plant=plant,
                nodes=nodes,
                sensor_scales=sensor_scales,
                layout=layout,
                activate_gain=float(args.activate_gain),
                srna_deg_rate=float(args.srna_deg_rate),
                k_seq_max=args.k_seq_max,
                **lib_kwargs,
            )
            seed_src = None

        if not logged_bounds or (n_p > 0 and n_s > 0):
            _log_effective_bounds(topo, f"portfolio=({n_p}P, {n_s}S)", float(args.srna_deg_rate))
            logged_bounds = True

        # Build batched Relax initializations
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
                    if is_scaffold:
                        raw_i = init_params_from_seed(
                            topo=topo,
                            seed=seed_src,
                            sensor_scales=sensor_scales,
                            mu_max=float(plant.mu_max),
                            rng_key=k,
                            auto_rescale_k_half=False,
                            jitter_scale=0.2,
                        )
                    else:
                        raw_i = init_supergraph_params(
                            topo=topo,
                            sensor_scales=sensor_scales,
                            mu_max=float(plant.mu_max),
                            rng_key=k,
                        )
                    if (not args.no_antithetic_init) and n_seeds >= 2:
                        raw_i = _apply_antithetic_sensor_bias(
                            raw_i, topo, seed_idx=sd, constraints=constraints, magnitude=0.55
                        )
                    raw_inits.append(raw_i)
                    ln_list.append(float(ln))
                    ls_list.append(float(ln) * float(args.lambda_sparse_ratio))
                    lb_list.append(float(lb))
                    meta_list.append(
                        {"seed": sd, "lambda_node": float(ln), "lambda_burden": float(lb), "is_ablated": False}
                    )

        # 1. Relax (batched via vmap + jit)
        relax_fn = _build_relax_runner(
            plant=plant,
            topo=topo,
            t_grid_j=t_grid_j,
            track_refs_j=track_refs_j,
            ref_scales_j=ref_scales_j,
            dtmax=dtmax,
            n_steps=relax_steps,
            lr=float(args.lr),
            lambda_safety=float(args.lambda_safety),
            lambda_mutex=float(args.lambda_mutex),
            lambda_part_snap=float(args.lambda_part_snap),
            part_snap_temp=float(args.part_snap_temp),
            constraints=constraints,
        )
        r_fin_b, fin_loss_b, fin_track_b, fin_safety_b = relax_fn(
            _stack_pytrees(raw_inits),
            jnp.asarray(ln_list, dtype=jnp.float64),
            jnp.asarray(ls_list, dtype=jnp.float64),
            jnp.asarray(lb_list, dtype=jnp.float64),
        )
        jax.block_until_ready(fin_loss_b)
        fin_loss_np = np.asarray(fin_loss_b, dtype=np.float64)
        fin_track_np = np.asarray(fin_track_b, dtype=np.float64)
        fin_safety_np = np.asarray(fin_safety_b, dtype=np.float64)

        # 2. Prune & safety-aware deduplication
        unique_refit_tasks: Dict[str, Tuple[RawSupergraphParams, FixedTopologyMasks, float, float, Dict[str, Any]]] = {}
        for idx in range(len(raw_inits)):
            if not (
                np.isfinite(fin_loss_np[idx])
                and np.isfinite(fin_track_np[idx])
                and np.isfinite(fin_safety_np[idx])
                and fin_loss_np[idx] < 500.0
            ):
                continue
            r_i = _slice_pytree(r_fin_b, idx)
            pruned = prune_supergraph(
                topo=topo,
                raw=r_i,
                prune_threshold=prune_thr,
                direct_sensor_actuation=direct,
                seq_threshold=seq_thr,
                constraints=constraints,
                seed_meta=seed_meta,
            )
            if pruned is None:
                continue
            circ, fmasks = pruned
            thash = canonical_topology_hash(circ)
            score_sel = (
                float(fin_track_np[idx])
                + 0.2 * float(lb_list[idx])
                + float(args.relax_safety_penalty) * float(fin_safety_np[idx])
            )
            if thash not in unique_refit_tasks or score_sel < unique_refit_tasks[thash][3]:
                unique_refit_tasks[thash] = (r_i, fmasks, float(lb_list[idx]), score_sel, meta_list[idx])

        t_keys = list(unique_refit_tasks.keys())
        n_scored = 0
        n_abl_kept = 0

        if t_keys:
            # 3. Unbiased Refit
            refit_fn = _build_refit_runner(
                plant=plant,
                topo=topo,
                t_grid_j=t_grid_j,
                track_refs_j=track_refs_j,
                ref_scales_j=ref_scales_j,
                dtmax=dtmax,
                n_steps=refit_steps,
                lr=float(args.lr),
                lambda_safety=float(args.lambda_safety),
                lambda_part_snap=refit_snap,
                part_snap_temp=float(args.part_snap_temp),
                constraints=constraints,
            )
            rf_raws_b, _, _, _, _ = refit_fn(
                _stack_pytrees([unique_refit_tasks[k][0] for k in t_keys]),
                _stack_pytrees([unique_refit_tasks[k][1] for k in t_keys]),
                jnp.asarray([unique_refit_tasks[k][2] for k in t_keys], dtype=jnp.float64),
            )
            jax.block_until_ready(rf_raws_b)

            parent_records: List[Tuple[RawSupergraphParams, FixedTopologyMasks, float, Dict[str, Any]]] = []
            for i, k in enumerate(t_keys):
                r_ref = _slice_pytree(rf_raws_b, i)
                _, fmasks, lb_val, _, m_dict = unique_refit_tasks[k]
                cand = _score_candidate_unified(
                    plant=plant,
                    topo=topo,
                    raw=r_ref,
                    fixed_masks=fmasks,
                    t_grid_j=t_grid_j,
                    track_refs_j=track_refs_j,
                    ref_scales_j=ref_scales_j,
                    dtmax=dtmax,
                    lambda_burden=lb_val,
                    lambda_safety=float(args.lambda_safety),
                    prune_threshold=prune_thr,
                    seq_threshold=seq_thr,
                    direct_sensor_actuation=direct,
                    portfolio=(n_p, n_s),
                    constraints=constraints,
                    seed_meta=seed_meta,
                    meta=m_dict,
                )
                if cand is None:
                    continue
                n_scored += 1
                _maybe_keep_candidate(all_candidates_by_hash, cand)
                parent_records.append((r_ref, fmasks, lb_val, cand))

            # 4. Leave-One-Node-Out Ablation (deduplicated by abl_hash)
            if (not args.no_ablation) and parent_records and len(topo.nodes) > 0:
                lock_node_np = (
                    np.asarray(constraints.lock_node_topo, dtype=bool)
                    if constraints is not None
                    else np.zeros(len(topo.nodes), dtype=bool)
                )
                abl_tasks_by_hash: Dict[
                    str,
                    Tuple[RawSupergraphParams, FixedTopologyMasks, float, Dict[str, Any], str],
                ] = {}

                for r_ref, fmasks, lb_val, parent_cand in parent_records:
                    alive_ids = {n["id"] for n in parent_cand["circuit"].get("nodes", [])}
                    for node_idx, nd in enumerate(topo.nodes):
                        if nd.id not in alive_ids:
                            continue
                        if node_idx < len(lock_node_np) and lock_node_np[node_idx]:
                            continue
                        abl_pruned = prune_supergraph(
                            topo=topo,
                            raw=r_ref,
                            prune_threshold=prune_thr,
                            direct_sensor_actuation=direct,
                            seq_threshold=seq_thr,
                            drop_node_id=nd.id,
                            fixed_masks_override=fmasks,
                            constraints=constraints,
                            seed_meta=seed_meta,
                        )
                        if abl_pruned is None:
                            continue
                        abl_circ, abl_masks = abl_pruned
                        abl_hash = canonical_topology_hash(abl_circ)
                        if abl_hash == parent_cand["topology_hash"]:
                            continue
                        prev = abl_tasks_by_hash.get(abl_hash)
                        parent_mse = float(parent_cand["metrics"]["tracking_mse_norm"])
                        if prev is None or parent_mse < float(prev[3]["metrics"]["tracking_mse_norm"]):
                            abl_tasks_by_hash[abl_hash] = (r_ref, abl_masks, lb_val, parent_cand, nd.id)

                abl_keys = list(abl_tasks_by_hash.keys())
                if abl_keys:
                    abl_raws_b, _, _, _, _ = refit_fn(
                        _stack_pytrees([abl_tasks_by_hash[k][0] for k in abl_keys]),
                        _stack_pytrees([abl_tasks_by_hash[k][1] for k in abl_keys]),
                        jnp.asarray([abl_tasks_by_hash[k][2] for k in abl_keys], dtype=jnp.float64),
                    )
                    jax.block_until_ready(abl_raws_b)

                    for i, abl_hash in enumerate(abl_keys):
                        _, abl_masks, lb_val, parent_cand, dropped_id = abl_tasks_by_hash[abl_hash]
                        child = _score_candidate_unified(
                            plant=plant,
                            topo=topo,
                            raw=_slice_pytree(abl_raws_b, i),
                            fixed_masks=abl_masks,
                            t_grid_j=t_grid_j,
                            track_refs_j=track_refs_j,
                            ref_scales_j=ref_scales_j,
                            dtmax=dtmax,
                            lambda_burden=lb_val,
                            lambda_safety=float(args.lambda_safety),
                            prune_threshold=prune_thr,
                            seq_threshold=seq_thr,
                            direct_sensor_actuation=direct,
                            portfolio=(n_p, n_s),
                            constraints=constraints,
                            seed_meta=seed_meta,
                            meta={
                                "is_ablated": True,
                                "dropped_node": dropped_id,
                                "parent_hash": parent_cand["topology_hash"],
                                "lambda_burden": lb_val,
                            },
                        )
                        if child is None:
                            continue
                        pm = parent_cand["metrics"]
                        cm = child["metrics"]
                        parent_mse = float(pm["tracking_mse_norm"])
                        mse_ok = float(cm["tracking_mse_norm"]) <= parent_mse + max(
                            ablation_tol * max(parent_mse, 1e-4), 0.005
                        )
                        safety_ok = float(cm["safety_loss"]) <= float(pm["safety_loss"]) + ablation_safety_tol
                        burden_ok = float(cm["burden_mean"]) <= float(pm["burden_mean"]) + ablation_burden_tol
                        if mse_ok and safety_ok and burden_ok:
                            _maybe_keep_candidate(all_candidates_by_hash, child)
                            n_abl_kept += 1

        print(
            f"  [({n_p}P, {n_s}S)] relaxed={len(raw_inits)} -> unique={len(t_keys)} "
            f"-> refit={n_scored}, ablated_kept={n_abl_kept} ({time.perf_counter() - tp0:.1f}s)"
        )

    ranked = _select_diverse_top_k(
        list(all_candidates_by_hash.values()),
        sensors=list(spec.interface.sensors),
        top_k=int(args.top_k),
    )
    _write_outputs(_make_payload(ranked), args.out_candidates, args.out_report)


if __name__ == "__main__":
    main()
