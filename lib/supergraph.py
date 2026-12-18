"""
TRISMEGISTUS — Differentiable Hill-Basis Controller Supergraph (JAX/Diffrax).

Design contracts prepared for future layer growth / auto_grow:
  1. layer_id (default=0) on every node spec and exported ControllerCircuit JSON.
  2. Centralized build_adjacency_mask(nodes, sensors, actuators, mode="flat", ...).
  3. from_state(prev_topo, prev_raw, add_nodes=..., ...) copying learned weights,
     preserving library bounds, and initializing new nodes with tiny asymmetric
     outgoing weights (~1e-3).
  4. Pruned output strictly matches the standard {"nodes", "edges", "sequestration"}
     JSON contract consumed by Stage 4 (denoise) and Stage 5 (pareto_audit).

Library-driven constraints (user library first, built-in constants only as fallback):
  - Node bounds (tau_min, alpha_0, alpha_max) and default host loads (w_tx, w_tl)
    are derived from the user's filtered library via resolve_library_bounds(...).
  - Edge bounds (log_k_half, hill_n) are per-source (n_src, 1) arrays derived from
    tf_promoter_interfaces / srna_target_interfaces (and optional sensor_interfaces),
    with hill_n intersected against spec.interface.library.hill_n_bounds.
  - Empty families, missing interface pools, optional protein/sensor `modes`, and
    absent/empty `sequestration_parts` are reflected directly in AdjacencyMasks.
  - Optional smooth table-distance penalty (`lambda_part_snap`, default 0.0) pulls
    active nodes/edges toward real discrete entries of the user's library table.
  - SupergraphConstraints (`val_*`) continues to bypass box bounds via jnp.where,
    preserving exact kinetics for lock="all" seed parts outside the active pool.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import diffrax
import jax.numpy as jnp
import numpy as np

from lib import sim_kernels as _sk
from lib.plant_autodiff import CompiledPlant, DT_MIN_TO_H
from lib.spec import ProblemSpec

# Align defaults with sim_kernels if exported there; otherwise safe biophysical defaults.
DEFAULT_ACTIVATE_GAIN: float = float(getattr(_sk, "ACTIVATE_GAIN", 20.0))
DEFAULT_SRNA_DEG_RATE: float = float(
    getattr(_sk, "SRNA_DEG_RATE", getattr(_sk, "K_SRNA_DEG", 60.0))
)
DEFAULT_K_SEQ_MAX: float = 1.0  # 1 / (molecules * hour)

# Fallback bounds used ONLY when no user library / LibraryBounds / PartsCatalog is supplied.
FAMILY_BOUNDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "srna": {
        "tau_min": (2.0, 8.5),
        "alpha_0": (0.05, 80.0),
        "alpha_max": (5.0, 1200.0),
    },
    "protein": {
        "tau_min": (15.0, 60.0),
        "alpha_0": (0.05, 60.0),
        "alpha_max": (5.0, 1000.0),
    },
}

FAMILY_HOST_LOAD: Dict[str, Tuple[float, float]] = {
    "srna": (0.002, 0.0),
    "protein": (0.004, 0.012),
}


# =============================================================================
# 1. LIBRARY BOUNDS RESOLUTION (LIBRARY-AGNOSTIC, USER-FIRST)
# =============================================================================

@dataclass(frozen=True)
class ResolvedLibraryBounds:
    """Normalized view of bounds, host loads, masks, and optional part tables."""
    source: str                                            # "library_bounds" | "parts_catalog" | "parts_lib" | "fallback_defaults"
    family_bounds: Dict[str, Dict[str, Tuple[float, float]]]
    family_host_load: Dict[str, Tuple[float, float]]
    interface_k_bounds: Dict[str, Tuple[float, float]]     # "protein" | "srna"
    interface_n_bounds: Dict[str, Tuple[float, float]]     # "protein" | "srna"
    sensor_k_bounds: Optional[Tuple[float, float]]
    sensor_n_bounds: Optional[Tuple[float, float]]
    sequestration_k_bounds: Optional[Tuple[float, float]]
    available_families: Tuple[str, ...]
    has_tf_interfaces: bool
    has_srna_interfaces: bool
    allow_protein_activate: bool
    allow_protein_repress: bool
    allow_sensor_activate: bool
    allow_sensor_repress: bool
    allow_sequestration: bool
    node_part_tables: Dict[str, Tuple[np.ndarray, np.ndarray]]   # fam -> (table (M,3), scales (3,))
    iface_tables: Dict[str, Tuple[np.ndarray, np.ndarray]]       # fam -> (table (K,2), scales (2,))
    sensor_iface_table: Optional[Tuple[np.ndarray, np.ndarray]]  # (table (K,2), scales (2,))
    seq_k_table: Optional[Tuple[np.ndarray, np.ndarray]]         # (log_k (S,), scale (1,))
    warnings: Tuple[str, ...] = ()


def _expand_log_bounds(lo: float, hi: float, log_margin: float, allow_zero_lo: bool = False) -> Tuple[float, float]:
    lo_f = float(lo)
    hi_f = float(hi)
    if allow_zero_lo:
        lo_f = max(lo_f, 0.0)
        hi_f = max(hi_f, lo_f)
    else:
        lo_f = max(lo_f, 1e-9)
        hi_f = max(hi_f, lo_f)
    if log_margin <= 0.0:
        return lo_f, hi_f
    factor = math.exp(float(log_margin))
    return lo_f / factor, hi_f * factor


def _intersect_bounds(
    a: Tuple[float, float],
    b: Optional[Tuple[float, float]],
    label: str,
) -> Tuple[float, float]:
    if b is None:
        return (float(a[0]), float(a[1]))
    lo = max(float(a[0]), float(b[0]))
    hi = min(float(a[1]), float(b[1]))
    if lo > hi:
        raise ValueError(
            f"Library {label} range ({float(a[0]):.4g}, {float(a[1]):.4g}) does not intersect "
            f"spec hill_n_bounds ({float(b[0]):.4g}, {float(b[1]):.4g})."
        )
    return lo, hi


def _collect_part_ids(pin_parts: Optional[Any]) -> Set[str]:
    if not pin_parts:
        return set()
    if isinstance(pin_parts, Mapping):
        out: Set[str] = set()
        for v in pin_parts.values():
            if isinstance(v, str) and v.strip():
                out.add(v.strip())
            elif isinstance(v, Mapping) and v.get("part_id"):
                out.add(str(v["part_id"]).strip())
        return out
    return {str(x).strip() for x in pin_parts if x}


def _filter_items(
    items: Optional[Sequence[Mapping[str, Any]]],
    excluded: Set[str],
    pinned_ids: Set[str],
) -> List[Mapping[str, Any]]:
    if not items:
        return []
    keep_out = excluded - pinned_ids
    return [it for it in items if str(it.get("part_id") or "") not in keep_out]


def _minmax_field(
    items: Sequence[Mapping[str, Any]],
    field_name: str,
    allow_zero: bool = False,
) -> Optional[Tuple[float, float]]:
    vals: List[float] = []
    for it in items:
        raw = it.get(field_name)
        if raw is None:
            continue
        val = float(raw)
        if (allow_zero and val >= 0.0) or (not allow_zero and val > 0.0):
            vals.append(val)
    return (min(vals), max(vals)) if vals else None


def _median_host_load(items: Sequence[Mapping[str, Any]], family: str) -> Tuple[float, float]:
    fallback = FAMILY_HOST_LOAD[family]
    if not items:
        return fallback
    w_tx = sorted(float(it.get("w_tx", fallback[0]) or 0.0) for it in items)
    w_tl = sorted(float(it.get("w_tl", fallback[1]) or 0.0) for it in items)
    mid = len(items) // 2
    return (w_tx[mid], w_tl[mid])


def _resolve_modes(items: Sequence[Mapping[str, Any]]) -> Tuple[bool, bool]:
    """
    If no item declares `modes`, both activate and repress remain enabled.
    If some items declare `modes`, omitted items still allow both (safe partial annotation).
    """
    if not items:
        return True, True
    if not any("modes" in it and it.get("modes") is not None for it in items):
        return True, True
    allow_act = False
    allow_rep = False
    for it in items:
        raw_modes = it.get("modes")
        if raw_modes is None:
            allow_act = True
            allow_rep = True
            continue
        mode_set = {str(m).strip().lower() for m in raw_modes if m is not None}
        if "activate" in mode_set or "activation" in mode_set or "+" in mode_set:
            allow_act = True
        if "repress" in mode_set or "repression" in mode_set or "-" in mode_set:
            allow_rep = True
    return allow_act, allow_rep


def _build_node_part_table(items: Sequence[Mapping[str, Any]]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    rows: List[List[float]] = []
    for it in items:
        tau = it.get("tau_min")
        a0 = it.get("alpha_0")
        am = it.get("alpha_max")
        if tau is None or a0 is None or am is None:
            continue
        tau_f, a0_f, am_f = float(tau), float(a0), float(am)
        if tau_f <= 0.0 or a0_f < 0.0 or am_f <= 0.0:
            continue
        rows.append([math.log(tau_f), math.log(a0_f + 1e-3), math.log(am_f)])
    if not rows:
        return None
    tbl = np.asarray(rows, dtype=np.float64)
    scales = np.maximum(np.ptp(tbl, axis=0), 0.15)
    return tbl, scales


def _build_iface_table(items: Sequence[Mapping[str, Any]]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    rows: List[List[float]] = []
    for it in items:
        kh = it.get("k_half")
        hn = it.get("hill_n")
        if kh is None or hn is None:
            continue
        kh_f, hn_f = float(kh), float(hn)
        if kh_f <= 0.0 or hn_f <= 0.0:
            continue
        rows.append([math.log(kh_f), hn_f])
    if not rows:
        return None
    tbl = np.asarray(rows, dtype=np.float64)
    scales = np.maximum(np.ptp(tbl, axis=0), np.array([0.25, 0.25], dtype=np.float64))
    return tbl, scales


def _build_seq_table(items: Sequence[Mapping[str, Any]]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    vals: List[float] = []
    for it in items:
        raw = it.get("k_seq")
        if raw is None:
            continue
        v = float(raw)
        if v > 0.0:
            vals.append(math.log(v))
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    scale = np.array([max(float(np.ptp(arr)), 0.25)], dtype=np.float64)
    return arr, scale


def _extract_edge_bounds_attr(obj: Any, family: str) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Reads optional `edge_bounds[family]` / `EdgeParamBounds` from a LibraryBounds object."""
    eb = getattr(obj, "edge_bounds", None)
    if not isinstance(eb, Mapping) or family not in eb:
        return None, None
    entry = eb[family]
    if isinstance(entry, Mapping):
        kb = entry.get("k_half")
        nb = entry.get("hill_n")
    else:
        kb = getattr(entry, "k_half", None) or getattr(entry, "k_bounds", None)
        nb = getattr(entry, "hill_n", None) or getattr(entry, "n_bounds", None)
    k_out = (float(kb[0]), float(kb[1])) if kb is not None else None
    n_out = (float(nb[0]), float(nb[1])) if nb is not None else None
    return k_out, n_out


def _pair_or_none(val: Any) -> Optional[Tuple[float, float]]:
    if val is None:
        return None
    if isinstance(val, (tuple, list)) and len(val) == 2 and val[0] is not None and val[1] is not None:
        return (float(val[0]), float(val[1]))
    return None


def resolve_library_bounds(
    spec_hill_n_bounds: Tuple[float, float],
    library_bounds: Optional[Any] = None,
    parts_catalog: Optional[Any] = None,
    parts_lib: Optional[Mapping[str, Any]] = None,
    exclude_parts: Optional[Iterable[str]] = None,
    pin_parts: Optional[Any] = None,
    strict_library_features: bool = False,
) -> ResolvedLibraryBounds:
    """
    Normalizes bounds from whichever library object the caller supplies:
      1. `library_bounds` (e.g., LibraryBounds from lib.parts_lib)
      2. `parts_catalog` (e.g., PartsCatalog from lib.parts_lib)
      3. `parts_lib` (raw parsed JSON dict)
      4. fallback built-in FAMILY_BOUNDS / FAMILY_HOST_LOAD when none are provided.

    When both `library_bounds` and `parts_catalog`/`parts_lib` are provided,
    `library_bounds` supplies the authoritative numeric bounds while catalog/dict
    enriches optional `modes`, `sequestration_parts`, `sensor_interfaces`, and
    discrete part tables for `lambda_part_snap`.
    """
    warnings: List[str] = []
    if library_bounds is None and parts_catalog is None and parts_lib is None:
        return ResolvedLibraryBounds(
            source="fallback_defaults",
            family_bounds={k: dict(v) for k, v in FAMILY_BOUNDS.items()},
            family_host_load=dict(FAMILY_HOST_LOAD),
            interface_k_bounds={},
            interface_n_bounds={},
            sensor_k_bounds=None,
            sensor_n_bounds=None,
            sequestration_k_bounds=None,
            available_families=("protein", "srna"),
            has_tf_interfaces=True,
            has_srna_interfaces=True,
            allow_protein_activate=True,
            allow_protein_repress=True,
            allow_sensor_activate=True,
            allow_sensor_repress=True,
            allow_sequestration=True,
            node_part_tables={},
            iface_tables={},
            sensor_iface_table=None,
            seq_k_table=None,
            warnings=(),
        )

    excluded = {str(x) for x in (exclude_parts or ())}
    pinned_ids = _collect_part_ids(pin_parts)

    # Pull raw item lists from parts_lib / parts_catalog / library_bounds if available.
    def _raw_list_from_sources(dict_keys: Tuple[str, ...], attr_names: Tuple[str, ...]) -> Tuple[bool, List[Mapping[str, Any]]]:
        if isinstance(parts_lib, Mapping):
            for dk in dict_keys:
                if dk in parts_lib and parts_lib[dk] is not None:
                    return True, _filter_items(parts_lib[dk], excluded, pinned_ids)
        for src_obj in (parts_catalog, library_bounds):
            if src_obj is None:
                continue
            for an in attr_names:
                val = getattr(src_obj, an, None)
                if val is not None:
                    return True, _filter_items(val, excluded, pinned_ids)
        return False, []

    has_prot_list, prot_items = _raw_list_from_sources(("protein_parts",), ("protein_parts",))
    has_srna_list, srna_items = _raw_list_from_sources(("srna_parts",), ("srna_parts",))
    has_tf_if_list, tf_if_items = _raw_list_from_sources(
        ("tf_promoter_interfaces", "regulatory_interfaces"),
        ("tf_interfaces", "tf_promoter_interfaces"),
    )
    has_srna_if_list, srna_if_items = _raw_list_from_sources(
        ("srna_target_interfaces", "regulatory_interfaces"),
        ("srna_interfaces", "srna_target_interfaces"),
    )
    has_sensor_if_list, sensor_if_items = _raw_list_from_sources(
        ("sensor_interfaces",),
        ("sensor_interfaces",),
    )
    has_seq_list, seq_items = _raw_list_from_sources(
        ("sequestration_parts",),
        ("sequestration_parts",),
    )

    family_bounds: Dict[str, Dict[str, Tuple[float, float]]] = {}
    family_host_load: Dict[str, Tuple[float, float]] = {}
    interface_k_bounds: Dict[str, Tuple[float, float]] = {}
    interface_n_bounds: Dict[str, Tuple[float, float]] = {}
    node_part_tables: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    iface_tables: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    available: List[str] = []

    if library_bounds is not None:
        source = "library_bounds"
        lb_fb = getattr(library_bounds, "family_bounds", None) or {}
        lb_hl = getattr(library_bounds, "family_host_load", None) or {}
        lb_ik = getattr(library_bounds, "interface_k_bounds", None) or {}
        lb_in = getattr(library_bounds, "interface_n_bounds", None) or {}
        lb_avail = getattr(library_bounds, "available_families", None)

        for fam, items in (("protein", prot_items), ("srna", srna_items)):
            if fam in lb_fb:
                fb_entry = lb_fb[fam]
                family_bounds[fam] = {
                    "tau_min": (float(fb_entry["tau_min"][0]), float(fb_entry["tau_min"][1])),
                    "alpha_0": (float(fb_entry["alpha_0"][0]), float(fb_entry["alpha_0"][1])),
                    "alpha_max": (float(fb_entry["alpha_max"][0]), float(fb_entry["alpha_max"][1])),
                }
            if fam in lb_hl:
                family_host_load[fam] = (float(lb_hl[fam][0]), float(lb_hl[fam][1]))
            elif fam in family_bounds:
                family_host_load[fam] = _median_host_load(items, fam)
            if items:
                tbl = _build_node_part_table(items)
                if tbl is not None:
                    node_part_tables[fam] = tbl

        if lb_avail is not None:
            available = [str(f) for f in lb_avail]
        else:
            available = [f for f in ("protein", "srna") if f in family_bounds]

        for fam, items in (("protein", tf_if_items), ("srna", srna_if_items)):
            eb_k, eb_n = _extract_edge_bounds_attr(library_bounds, fam)
            k_pair = _pair_or_none(lb_ik.get(fam)) or eb_k
            n_pair = _pair_or_none(lb_in.get(fam)) or eb_n
            if k_pair is not None:
                interface_k_bounds[fam] = k_pair
            if n_pair is not None:
                interface_n_bounds[fam] = _intersect_bounds(n_pair, spec_hill_n_bounds, f"{fam} hill_n")
            if items:
                itbl = _build_iface_table(items)
                if itbl is not None:
                    iface_tables[fam] = itbl

        # Optional sensor bounds on LibraryBounds
        eb_sk, eb_sn = _extract_edge_bounds_attr(library_bounds, "sensor")
        sensor_k_bounds = _pair_or_none(getattr(library_bounds, "sensor_k_bounds", None)) or eb_sk
        raw_sn = _pair_or_none(getattr(library_bounds, "sensor_n_bounds", None)) or eb_sn
        sensor_n_bounds = (
            _intersect_bounds(raw_sn, spec_hill_n_bounds, "sensor hill_n") if raw_sn is not None else None
        )

        # Optional sequestration bounds on LibraryBounds
        seq_k_bounds = _pair_or_none(getattr(library_bounds, "sequestration_k_bounds", None))
        lb_kseq_max = getattr(library_bounds, "k_seq_max", None)
        if seq_k_bounds is None and lb_kseq_max is not None and float(lb_kseq_max) > 0.0:
            seq_k_bounds = (min(1e-4, float(lb_kseq_max)), float(lb_kseq_max))
    else:
        source = "parts_catalog" if parts_catalog is not None else "parts_lib"
        get_nb = getattr(parts_catalog, "get_node_param_bounds", None) if parts_catalog is not None else None
        get_eb = getattr(parts_catalog, "get_edge_param_bounds", None) if parts_catalog is not None else None

        for fam, has_list, items in (
            ("protein", has_prot_list, prot_items),
            ("srna", has_srna_list, srna_items),
        ):
            nb_dict: Dict[str, Optional[Tuple[float, float]]] = {}
            if callable(get_nb):
                nb_dict = get_nb(fam) or {}
            elif has_list and items:
                nb_dict = {
                    "tau_min": _minmax_field(items, "tau_min", allow_zero=False),
                    "alpha_0": _minmax_field(items, "alpha_0", allow_zero=True),
                    "alpha_max": _minmax_field(items, "alpha_max", allow_zero=False),
                }
            if has_list and not items:
                continue
            if all(nb_dict.get(k) is not None for k in ("tau_min", "alpha_0", "alpha_max")):
                available.append(fam)
                family_bounds[fam] = {
                    "tau_min": nb_dict["tau_min"],  # type: ignore[assignment]
                    "alpha_0": nb_dict["alpha_0"],  # type: ignore[assignment]
                    "alpha_max": nb_dict["alpha_max"],  # type: ignore[assignment]
                }
                family_host_load[fam] = _median_host_load(items, fam)
                if items:
                    tbl = _build_node_part_table(items)
                    if tbl is not None:
                        node_part_tables[fam] = tbl

        for fam, has_list, items in (
            ("protein", has_tf_if_list, tf_if_items),
            ("srna", has_srna_if_list, srna_if_items),
        ):
            eb_dict: Dict[str, Optional[Tuple[float, float]]] = {}
            if callable(get_eb):
                eb_dict = get_eb(fam) or {}
            elif has_list and items:
                eb_dict = {
                    "k_half": _minmax_field(items, "k_half", allow_zero=False),
                    "hill_n": _minmax_field(items, "hill_n", allow_zero=False),
                }
            if eb_dict.get("k_half") is not None:
                interface_k_bounds[fam] = eb_dict["k_half"]  # type: ignore[assignment]
            if eb_dict.get("hill_n") is not None:
                interface_n_bounds[fam] = _intersect_bounds(
                    eb_dict["hill_n"],  # type: ignore[arg-type]
                    spec_hill_n_bounds,
                    f"{fam} hill_n",
                )
            if items:
                itbl = _build_iface_table(items)
                if itbl is not None:
                    iface_tables[fam] = itbl

        sensor_k_bounds = None
        sensor_n_bounds = None
        seq_k_bounds = None

    # Enrich sensor bounds from sensor_interfaces list if present
    sensor_iface_table: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if has_sensor_if_list and sensor_if_items:
        sk_b = _minmax_field(sensor_if_items, "k_half", allow_zero=False)
        sn_b = _minmax_field(sensor_if_items, "hill_n", allow_zero=False)
        if sensor_k_bounds is None and sk_b is not None:
            sensor_k_bounds = sk_b
        if sensor_n_bounds is None and sn_b is not None:
            sensor_n_bounds = _intersect_bounds(sn_b, spec_hill_n_bounds, "sensor hill_n")
        sensor_iface_table = _build_iface_table(sensor_if_items)

    # Enrich sequestration bounds from sequestration_parts list if present
    seq_k_table: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if has_seq_list and seq_items:
        qk_b = _minmax_field(seq_items, "k_seq", allow_zero=False)
        if seq_k_bounds is None and qk_b is not None:
            seq_k_bounds = qk_b
        seq_k_table = _build_seq_table(seq_items)

    if not available:
        raise ValueError("Filtered user parts library contains neither 'protein' nor 'srna' parts.")

    # Interface availability flags (honors optional flags on LibraryBounds too)
    has_tf_interfaces = bool(
        getattr(library_bounds, "has_tf_interfaces", None)
        if getattr(library_bounds, "has_tf_interfaces", None) is not None
        else ("protein" in interface_k_bounds or (has_tf_if_list and len(tf_if_items) > 0) or (not has_tf_if_list and "protein" in available))
    )
    has_srna_interfaces = bool(
        getattr(library_bounds, "has_srna_interfaces", None)
        if getattr(library_bounds, "has_srna_interfaces", None) is not None
        else ("srna" in interface_k_bounds or (has_srna_if_list and len(srna_if_items) > 0) or (not has_srna_if_list and "srna" in available))
    )

    if "protein" in available and not has_tf_interfaces:
        warnings.append("Protein parts are present, but tf_promoter_interfaces is empty; protein regulatory edges are masked off.")
    if "srna" in available and not has_srna_interfaces:
        warnings.append("sRNA parts are present, but srna_target_interfaces is empty; sRNA regulatory edges are masked off.")

    # Regulation modes from protein_parts / sensor_interfaces (or optional attrs on LibraryBounds)
    lb_pmodes = getattr(library_bounds, "protein_modes", None) or getattr(library_bounds, "allowed_protein_modes", None)
    if lb_pmodes is not None:
        mset = {str(m).strip().lower() for m in lb_pmodes}
        allow_p_act = ("activate" in mset) or ("activation" in mset) or ("+" in mset)
        allow_p_rep = ("repress" in mset) or ("repression" in mset) or ("-" in mset)
    elif has_prot_list and prot_items:
        allow_p_act, allow_p_rep = _resolve_modes(prot_items)
    else:
        allow_p_act, allow_p_rep = True, True

    if has_sensor_if_list and sensor_if_items:
        allow_s_act, allow_s_rep = _resolve_modes(sensor_if_items)
    else:
        allow_s_act, allow_s_rep = True, True

    # Sequestration availability:
    # - explicit empty `sequestration_parts: []` -> disabled
    # - explicit non-empty `sequestration_parts` or `sequestration_k_bounds` -> enabled
    # - key absent -> disabled only when strict_library_features=True
    lb_has_seq = getattr(library_bounds, "has_sequestration", None)
    if lb_has_seq is not None:
        allow_seq = bool(lb_has_seq)
    elif has_seq_list:
        allow_seq = len(seq_items) > 0
        if not allow_seq:
            warnings.append("Library defines empty sequestration_parts; M_seq is disabled.")
    elif seq_k_bounds is not None:
        allow_seq = True
    else:
        allow_seq = not strict_library_features
        if not allow_seq:
            warnings.append("strict_library_features=True and no sequestration_parts found; M_seq is disabled.")

    return ResolvedLibraryBounds(
        source=source,
        family_bounds=family_bounds,
        family_host_load=family_host_load,
        interface_k_bounds=interface_k_bounds,
        interface_n_bounds=interface_n_bounds,
        sensor_k_bounds=sensor_k_bounds,
        sensor_n_bounds=sensor_n_bounds,
        sequestration_k_bounds=seq_k_bounds,
        available_families=tuple(available),
        has_tf_interfaces=has_tf_interfaces,
        has_srna_interfaces=has_srna_interfaces,
        allow_protein_activate=allow_p_act,
        allow_protein_repress=allow_p_rep,
        allow_sensor_activate=allow_s_act,
        allow_sensor_repress=allow_s_rep,
        allow_sequestration=allow_seq,
        node_part_tables=node_part_tables,
        iface_tables=iface_tables,
        sensor_iface_table=sensor_iface_table,
        seq_k_table=seq_k_table,
        warnings=tuple(warnings),
    )


# =============================================================================
# 2. TOPOLOGY, LAYER_ID & CENTRALIZED BIOPHYSICAL MASK BUILDER
# =============================================================================

@dataclass(frozen=True)
class SupergraphNodeConfig:
    id: str
    family: str           # "protein" | "srna"
    layer_id: int = 0
    w_tx: Optional[float] = None
    w_tl: Optional[float] = None


@dataclass(frozen=True)
class AdjacencyMasks:
    M_plus: np.ndarray            # (n_src, n_dst) float64 {0, 1}
    M_minus: np.ndarray           # (n_src, n_dst) float64 {0, 1}
    M_seq: np.ndarray             # (n_nodes, n_nodes) symmetric float64 {0, 1}
    sources: Tuple[str, ...]
    targets: Tuple[str, ...]
    dual_act_pairs: Tuple[Tuple[int, int], ...]
    mode: str


def _actuator_to_dict(act: Any, plant: CompiledPlant) -> Dict[str, Any]:
    mode = str(act.mode)
    rxn_id = getattr(act, "reaction", None) or getattr(act, "reaction_id", None)
    tgt_sp = getattr(act, "target_species", None)
    info: Dict[str, Any] = {
        "mode": mode,
        "reaction": str(rxn_id) if rxn_id is not None else None,
        "target_species": str(tgt_sp) if tgt_sp is not None else None,
        "rxn_idx": plant.reaction_index[str(rxn_id)] if rxn_id is not None else None,
        "sp_idx": plant.species_index[str(tgt_sp)] if tgt_sp is not None else None,
    }
    if mode in ("activate", "repress") and info["rxn_idx"] is None:
        raise ValueError(f"Actuator mode='{mode}' requires a valid plant reaction id.")
    if mode == "srna_degrade" and info["sp_idx"] is None:
        raise ValueError("Actuator mode='srna_degrade' requires a valid target_species.")
    return info


def build_adjacency_mask(
    nodes: Sequence[SupergraphNodeConfig],
    sensors: Sequence[str],
    actuators: Sequence[Dict[str, Any]],
    mode: str = "flat",
    direct_sensor_actuation: bool = False,
    *,
    allow_protein_activate: bool = True,
    allow_protein_repress: bool = True,
    allow_srna_repress: bool = True,
    allow_sequestration: bool = True,
    allow_sensor_activate: bool = True,
    allow_sensor_repress: bool = True,
    has_protein_parts: bool = True,
    has_srna_parts: bool = True,
    has_tf_interfaces: bool = True,
    has_srna_interfaces: bool = True,
) -> AdjacencyMasks:
    """
    Single source of truth for biophysically and library-permitted edges:
      - sRNAs cannot activate transcriptional targets or self-regulate.
      - sRNAs can repress protein nodes or drive 'srna_degrade' actuators (if sRNA pool & interfaces exist).
      - Proteins can activate/repress nodes (incl. self) and drive 'activate'/'repress' actuators
        subject to library `modes` and presence of tf_promoter_interfaces.
      - Actuators always receive 'activate' edges (presence drives the actuator port).
      - Sequestration M_seq is symmetric with zero diagonal (and zeroed if disallowed by library).
    """
    if mode != "flat":
        if mode == "layered":
            raise NotImplementedError(
                "layout='layered' mask hook is reserved for future multi-layer growth; use mode='flat' in v1."
            )
        raise ValueError(f"Unknown supergraph layout mode: {mode!r}")

    n_s = len(sensors)
    n_n = len(nodes)
    n_a = len(actuators)
    n_src = n_s + n_n
    n_dst = n_n + n_a

    sources = tuple(list(sensors) + [n.id for n in nodes])
    targets = tuple([n.id for n in nodes] + [f"act:{i}" for i in range(n_a)])

    m_plus = np.zeros((n_src, n_dst), dtype=np.float64)
    m_minus = np.zeros((n_src, n_dst), dtype=np.float64)
    m_seq = np.zeros((n_n, n_n), dtype=np.float64)

    def _node_family_enabled(nd: SupergraphNodeConfig) -> bool:
        return has_srna_parts if nd.family == "srna" else has_protein_parts

    # Sensor -> controller nodes
    for si in range(n_s):
        for nj, dst_node in enumerate(nodes):
            if not _node_family_enabled(dst_node):
                continue
            if allow_sensor_activate:
                m_plus[si, nj] = 1.0
            if allow_sensor_repress:
                m_minus[si, nj] = 1.0
        if direct_sensor_actuation:
            for ai in range(n_a):
                if allow_sensor_activate:
                    m_plus[si, n_n + ai] = 1.0

    # Node -> node and node -> actuator
    for ni, src_node in enumerate(nodes):
        if not _node_family_enabled(src_node):
            continue
        s_idx = n_s + ni
        for nj, dst_node in enumerate(nodes):
            if not _node_family_enabled(dst_node):
                continue
            if src_node.family == "srna":
                if (
                    has_srna_interfaces
                    and allow_srna_repress
                    and ni != nj
                    and dst_node.family == "protein"
                ):
                    m_minus[s_idx, nj] = 1.0
            else:
                if has_tf_interfaces:
                    if allow_protein_activate:
                        m_plus[s_idx, nj] = 1.0
                    if allow_protein_repress:
                        m_minus[s_idx, nj] = 1.0

        for ai, act in enumerate(actuators):
            a_mode = act["mode"]
            if src_node.family == "srna" and a_mode == "srna_degrade":
                if has_srna_interfaces and allow_srna_repress:
                    m_plus[s_idx, n_n + ai] = 1.0
            elif src_node.family == "protein" and a_mode == "activate":
                if has_tf_interfaces and allow_protein_activate:
                    m_plus[s_idx, n_n + ai] = 1.0
            elif src_node.family == "protein" and a_mode == "repress":
                if has_tf_interfaces and allow_protein_repress:
                    m_plus[s_idx, n_n + ai] = 1.0

    # Sequestration (all distinct enabled pairs i != j)
    if allow_sequestration:
        for i in range(n_n):
            if not _node_family_enabled(nodes[i]):
                continue
            for j in range(i + 1, n_n):
                if not _node_family_enabled(nodes[j]):
                    continue
                m_seq[i, j] = 1.0
                m_seq[j, i] = 1.0

    # Dual-actuation pairs targeting the exact same plant reaction
    dual_pairs: List[Tuple[int, int]] = []
    rxn_act_modes: Dict[int, Dict[str, List[int]]] = {}
    for ai, act in enumerate(actuators):
        if act["rxn_idx"] is not None and act["mode"] in ("activate", "repress"):
            rxn_act_modes.setdefault(act["rxn_idx"], {"activate": [], "repress": []})
            rxn_act_modes[act["rxn_idx"]][act["mode"]].append(ai)
    for by_mode in rxn_act_modes.values():
        for ia in by_mode["activate"]:
            for ir in by_mode["repress"]:
                dual_pairs.append((ia, ir))

    return AdjacencyMasks(
        M_plus=m_plus,
        M_minus=m_minus,
        M_seq=m_seq,
        sources=sources,
        targets=targets,
        dual_act_pairs=tuple(dual_pairs),
        mode=mode,
    )


def make_portfolio_nodes(
    n_protein: int,
    n_srna: int,
    layer_id: int = 0,
    available_families: Optional[Sequence[str]] = None,
) -> Tuple[SupergraphNodeConfig, ...]:
    avail = set(available_families) if available_families is not None else {"protein", "srna"}
    np_eff = int(n_protein) if "protein" in avail else 0
    ns_eff = int(n_srna) if "srna" in avail else 0
    nodes: List[SupergraphNodeConfig] = []
    idx = 0
    for _ in range(max(np_eff, 0)):
        nodes.append(SupergraphNodeConfig(id=f"C{idx}", family="protein", layer_id=layer_id))
        idx += 1
    for _ in range(max(ns_eff, 0)):
        nodes.append(SupergraphNodeConfig(id=f"C{idx}", family="srna", layer_id=layer_id))
        idx += 1
    return tuple(nodes)


# =============================================================================
# 3. SUPERGRAPH TOPOLOGY & PARAMETER PYTREE
# =============================================================================

@dataclass(frozen=True)
class SupergraphTopology:
    sensors: Tuple[str, ...]
    sensor_species_idx: jnp.ndarray
    nodes: Tuple[SupergraphNodeConfig, ...]
    actuators: Tuple[Dict[str, Any], ...]
    masks: AdjacencyMasks

    M_plus: jnp.ndarray
    M_minus: jnp.ndarray
    M_seq_upper: jnp.ndarray

    tau_lo: jnp.ndarray
    tau_hi: jnp.ndarray
    a0_lo: jnp.ndarray
    a0_hi: jnp.ndarray
    am_lo: jnp.ndarray
    am_hi: jnp.ndarray
    w_tx_ctrl: jnp.ndarray
    w_tl_ctrl: jnp.ndarray
    is_srna_mask: jnp.ndarray
    srna_indices: Tuple[int, ...]
    protein_indices: Tuple[int, ...]

    log_k_lo: jnp.ndarray     # (n_src, 1)
    log_k_hi: jnp.ndarray     # (n_src, 1)
    hill_n_lo: jnp.ndarray    # (n_src, 1)  (changed from scalar float for per-source library bounds)
    hill_n_hi: jnp.ndarray    # (n_src, 1)
    activate_gain: float
    srna_deg_rate: float
    k_seq_max: float

    # Dynamic metadata & optional discrete tables for soft part snapping
    c_clip_max: float = 2000.0
    bounds_source: str = "fallback_defaults"
    bounds_log_margin: float = 0.0
    bound_sensors: bool = False
    strict_library: bool = False
    strict_library_features: bool = False
    available_families: Tuple[str, ...] = ("protein", "srna")
    allow_sequestration: bool = True
    resolved_library: Optional[ResolvedLibraryBounds] = None

    node_part_table_prot: Optional[jnp.ndarray] = None
    node_part_scales_prot: Optional[jnp.ndarray] = None
    node_part_table_srna: Optional[jnp.ndarray] = None
    node_part_scales_srna: Optional[jnp.ndarray] = None
    iface_table_prot: Optional[jnp.ndarray] = None
    iface_scales_prot: Optional[jnp.ndarray] = None
    iface_table_srna: Optional[jnp.ndarray] = None
    iface_scales_srna: Optional[jnp.ndarray] = None
    sensor_iface_table: Optional[jnp.ndarray] = None
    sensor_iface_scales: Optional[jnp.ndarray] = None
    seq_k_table: Optional[jnp.ndarray] = None
    seq_k_scale: Optional[jnp.ndarray] = None

    @property
    def n_sensors(self) -> int:
        return len(self.sensors)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_actuators(self) -> int:
        return len(self.actuators)

    @property
    def n_src(self) -> int:
        return self.n_sensors + self.n_nodes

    @property
    def n_dst(self) -> int:
        return self.n_nodes + self.n_actuators

    def has_any_actuator_path(self) -> bool:
        return bool(np.sum(self.masks.M_plus[:, self.n_nodes:]) > 0.0)

    def describe_bounds(self) -> Dict[str, Any]:
        """JSON-serializable summary of effective bounds for Stage 3/4 logging."""
        rl = self.resolved_library
        return {
            "bounds_source": self.bounds_source,
            "bounds_log_margin": float(self.bounds_log_margin),
            "bound_sensors": bool(self.bound_sensors),
            "strict_library_features": bool(self.strict_library_features),
            "available_families": list(self.available_families),
            "allow_sequestration": bool(self.allow_sequestration),
            "k_seq_max": float(self.k_seq_max),
            "c_clip_max": float(self.c_clip_max),
            "family_bounds": {k: dict(v) for k, v in rl.family_bounds.items()} if rl else {},
            "family_host_load": dict(rl.family_host_load) if rl else {},
            "interface_k_bounds": dict(rl.interface_k_bounds) if rl else {},
            "interface_n_bounds": dict(rl.interface_n_bounds) if rl else {},
            "sensor_k_bounds": rl.sensor_k_bounds if rl else None,
            "sensor_n_bounds": rl.sensor_n_bounds if rl else None,
            "protein_allowed_modes": (
                [m for m, ok in (("activate", rl.allow_protein_activate), ("repress", rl.allow_protein_repress)) if ok]
                if rl
                else ["activate", "repress"]
            ),
            "has_soft_snap_tables": bool(
                self.node_part_table_prot is not None
                or self.node_part_table_srna is not None
                or self.iface_table_prot is not None
                or self.iface_table_srna is not None
            ),
            "warnings": list(rl.warnings) if rl else [],
        }


@jax.tree_util.register_pytree_node_class
@dataclass
class RawSupergraphParams:
    raw_tau: jnp.ndarray           # (n_nodes,)
    raw_alpha_0: jnp.ndarray       # (n_nodes,)
    raw_alpha_max: jnp.ndarray     # (n_nodes,)
    logit_w_plus: jnp.ndarray      # (n_src, n_dst)
    logit_w_minus: jnp.ndarray     # (n_src, n_dst)
    srna_null_logit: jnp.ndarray   # (n_nodes,) (used only at srna_indices)
    raw_log_k_plus: jnp.ndarray    # (n_src, n_dst)
    raw_log_k_minus: jnp.ndarray   # (n_src, n_dst)
    raw_n_plus: jnp.ndarray        # (n_src, n_dst)
    raw_n_minus: jnp.ndarray       # (n_src, n_dst)
    raw_k_seq: jnp.ndarray         # (n_nodes, n_nodes)

    def tree_flatten(self) -> Tuple[Tuple[jnp.ndarray, ...], None]:
        return (
            (
                self.raw_tau,
                self.raw_alpha_0,
                self.raw_alpha_max,
                self.logit_w_plus,
                self.logit_w_minus,
                self.srna_null_logit,
                self.raw_log_k_plus,
                self.raw_log_k_minus,
                self.raw_n_plus,
                self.raw_n_minus,
                self.raw_k_seq,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux: Any, children: Sequence[jnp.ndarray]) -> "RawSupergraphParams":
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class FixedTopologyMasks:
    """Locks binary edge weights and alive nodes for Refit (or future scaffold/retune modes)."""
    w_plus: jnp.ndarray          # (n_src, n_dst) {0, 1}
    w_minus: jnp.ndarray         # (n_src, n_dst) {0, 1}
    k_seq_mask: jnp.ndarray      # (n_nodes, n_nodes) upper-triangular {0, 1}
    node_alive: jnp.ndarray      # (n_nodes,) {0, 1}

    def tree_flatten(self) -> Tuple[Tuple[jnp.ndarray, ...], None]:
        return ((self.w_plus, self.w_minus, self.k_seq_mask, self.node_alive), None)

    @classmethod
    def tree_unflatten(cls, _aux: Any, children: Sequence[jnp.ndarray]) -> "FixedTopologyMasks":
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class SupergraphConstraints:
    """
    Unified constraint masks for scaffold / retune / evaluate modes:
      - lock_*: binary {0, 1} masks marking frozen physical kinetic values (lock='all')
        or mandatory topology elements (lock in {'topology', 'all'}).
      - val_*: exact physical values applied via jnp.where inside unpack_params,
        preserving real part_id kinetics without clipping to library/family bounds.
    """
    lock_tau: jnp.ndarray            # (n_nodes,)
    val_tau: jnp.ndarray             # (n_nodes,)
    lock_alpha_0: jnp.ndarray        # (n_nodes,)
    val_alpha_0: jnp.ndarray         # (n_nodes,)
    lock_alpha_max: jnp.ndarray      # (n_nodes,)
    val_alpha_max: jnp.ndarray       # (n_nodes,)
    lock_log_k_plus: jnp.ndarray     # (n_src, n_dst)
    val_log_k_plus: jnp.ndarray      # (n_src, n_dst)
    lock_log_k_minus: jnp.ndarray    # (n_src, n_dst)
    val_log_k_minus: jnp.ndarray     # (n_src, n_dst)
    lock_n_plus: jnp.ndarray         # (n_src, n_dst)
    val_n_plus: jnp.ndarray          # (n_src, n_dst)
    lock_n_minus: jnp.ndarray        # (n_src, n_dst)
    val_n_minus: jnp.ndarray         # (n_src, n_dst)
    lock_k_seq: jnp.ndarray          # (n_nodes, n_nodes) upper-triangular
    val_k_seq: jnp.ndarray           # (n_nodes, n_nodes) physical k_seq (1/(mol*h))
    lock_w_plus: jnp.ndarray         # (n_src, n_dst) mandatory activate edges
    lock_w_minus: jnp.ndarray        # (n_src, n_dst) mandatory repress edges
    lock_seq_topo: jnp.ndarray       # (n_nodes, n_nodes) upper-triangular mandatory seq
    lock_node_topo: jnp.ndarray      # (n_nodes,) mandatory nodes

    def tree_flatten(self) -> Tuple[Tuple[jnp.ndarray, ...], None]:
        return (
            (
                self.lock_tau,
                self.val_tau,
                self.lock_alpha_0,
                self.val_alpha_0,
                self.lock_alpha_max,
                self.val_alpha_max,
                self.lock_log_k_plus,
                self.val_log_k_plus,
                self.lock_log_k_minus,
                self.val_log_k_minus,
                self.lock_n_plus,
                self.val_n_plus,
                self.lock_n_minus,
                self.val_n_minus,
                self.lock_k_seq,
                self.val_k_seq,
                self.lock_w_plus,
                self.lock_w_minus,
                self.lock_seq_topo,
                self.lock_node_topo,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux: Any, children: Sequence[jnp.ndarray]) -> "SupergraphConstraints":
        return cls(*children)


def _assemble_topology_from_resolved(
    spec: ProblemSpec,
    plant: CompiledPlant,
    nodes: Sequence[SupergraphNodeConfig],
    sensor_scales: Dict[str, float],
    resolved: ResolvedLibraryBounds,
    layout: Optional[str] = None,
    activate_gain: float = DEFAULT_ACTIVATE_GAIN,
    srna_deg_rate: float = DEFAULT_SRNA_DEG_RATE,
    k_seq_max: Optional[float] = None,
    bounds_log_margin: float = 0.05,
    bound_sensors: bool = False,
    strict_library: bool = False,
    strict_library_features: bool = False,
) -> SupergraphTopology:
    sensors = tuple(spec.interface.sensors)
    act_dicts = tuple(_actuator_to_dict(a, plant) for a in spec.active_actuators())
    mode = layout or str(spec.interface.supergraph.layout)
    direct = bool(spec.interface.library.direct_sensor_actuation)

    using_library = resolved.source != "fallback_defaults"
    eff_margin = float(bounds_log_margin) if using_library else 0.0
    spec_n_lo, spec_n_hi = spec.interface.library.hill_n_bounds
    spec_n_bounds = (float(spec_n_lo), float(spec_n_hi))

    avail_set = set(resolved.available_families)
    if strict_library and using_library:
        for nd in nodes:
            if nd.family not in avail_set:
                raise ValueError(
                    f"Node '{nd.id}' requests family '{nd.family}', which is absent from the "
                    f"filtered user library (available={list(resolved.available_families)})."
                )

    masks = build_adjacency_mask(
        nodes,
        sensors,
        act_dicts,
        mode=mode,
        direct_sensor_actuation=direct,
        allow_protein_activate=resolved.allow_protein_activate,
        allow_protein_repress=resolved.allow_protein_repress,
        allow_srna_repress=True,
        allow_sequestration=resolved.allow_sequestration,
        allow_sensor_activate=resolved.allow_sensor_activate,
        allow_sensor_repress=resolved.allow_sensor_repress,
        has_protein_parts=("protein" in avail_set) if using_library else True,
        has_srna_parts=("srna" in avail_set) if using_library else True,
        has_tf_interfaces=resolved.has_tf_interfaces,
        has_srna_interfaces=resolved.has_srna_interfaces,
    )

    # Node bounds & host load (library first, FAMILY_BOUNDS / FAMILY_HOST_LOAD only as fallback)
    tau_lo_list: List[float] = []
    tau_hi_list: List[float] = []
    a0_lo_list: List[float] = []
    a0_hi_list: List[float] = []
    am_lo_list: List[float] = []
    am_hi_list: List[float] = []
    w_tx_list: List[float] = []
    w_tl_list: List[float] = []

    for nd in nodes:
        fam = nd.family
        fb = resolved.family_bounds.get(fam, FAMILY_BOUNDS[fam])
        m_here = eff_margin if fam in resolved.family_bounds else 0.0
        t_lo, t_hi = _expand_log_bounds(fb["tau_min"][0], fb["tau_min"][1], m_here, allow_zero_lo=False)
        z_lo, z_hi = _expand_log_bounds(fb["alpha_0"][0], fb["alpha_0"][1], m_here, allow_zero_lo=True)
        a_lo, a_hi = _expand_log_bounds(fb["alpha_max"][0], fb["alpha_max"][1], m_here, allow_zero_lo=False)
        tau_lo_list.append(t_lo)
        tau_hi_list.append(t_hi)
        a0_lo_list.append(z_lo)
        a0_hi_list.append(z_hi)
        am_lo_list.append(a_lo)
        am_hi_list.append(a_hi)

        hl_def = resolved.family_host_load.get(fam, FAMILY_HOST_LOAD[fam])
        w_tx_list.append(float(nd.w_tx) if nd.w_tx is not None else float(hl_def[0]))
        w_tl_list.append(float(nd.w_tl) if nd.w_tl is not None else float(hl_def[1]))

    tau_lo = np.array(tau_lo_list, dtype=np.float64)
    tau_hi = np.array(tau_hi_list, dtype=np.float64)
    a0_lo = np.array(a0_lo_list, dtype=np.float64)
    a0_hi = np.array(a0_hi_list, dtype=np.float64)
    am_lo = np.array(am_lo_list, dtype=np.float64)
    am_hi = np.array(am_hi_list, dtype=np.float64)
    w_tx_ctrl = np.array(w_tx_list, dtype=np.float64)
    w_tl_ctrl = np.array(w_tl_list, dtype=np.float64)

    is_srna = np.array([1.0 if n.family == "srna" else 0.0 for n in nodes], dtype=np.float64)
    srna_idx = tuple(i for i, n in enumerate(nodes) if n.family == "srna")
    prot_idx = tuple(i for i, n in enumerate(nodes) if n.family == "protein")

    # Safe dynamic steady-state ceiling for _warmstart_ctrl_x0 (replaces hardcoded 2000.0)
    if len(nodes) > 0:
        gamma_min_h = 60.0 * math.log(2.0) / np.maximum(tau_hi, 1e-3)
        ss_max_est = float(np.max((a0_hi + am_hi) / np.maximum(gamma_min_h, 1e-3)))
        c_clip_max = float(np.clip(max(2000.0, 3.0 * ss_max_est), 2000.0, 1e6))
    else:
        c_clip_max = 2000.0

    # Per-source K_1/2 and Hill-n bounds (shape (n_src, 1))
    min_k_rows: List[float] = []
    max_k_rows: List[float] = []
    n_lo_rows: List[float] = []
    n_hi_rows: List[float] = []

    all_if_n = list(resolved.interface_n_bounds.values())
    union_if_n: Optional[Tuple[float, float]] = (
        (min(b[0] for b in all_if_n), max(b[1] for b in all_if_n)) if all_if_n else None
    )

    for s in sensors:
        if resolved.sensor_k_bounds is not None:
            k_lo_s, k_hi_s = _expand_log_bounds(
                resolved.sensor_k_bounds[0], resolved.sensor_k_bounds[1], eff_margin, allow_zero_lo=False
            )
        else:
            k_lo_s = 1.0
            k_hi_s = max(5.0 * float(sensor_scales.get(s, 100.0)), 50.0)
        min_k_rows.append(k_lo_s)
        max_k_rows.append(k_hi_s)

        if resolved.sensor_n_bounds is not None:
            sn_lo, sn_hi = resolved.sensor_n_bounds
        elif bound_sensors and union_if_n is not None:
            sn_lo, sn_hi = union_if_n
        else:
            sn_lo, sn_hi = spec_n_bounds
        n_lo_rows.append(sn_lo)
        n_hi_rows.append(sn_hi)

    for nd in nodes:
        fam = nd.family
        if fam in resolved.interface_k_bounds:
            k_lo_n, k_hi_n = _expand_log_bounds(
                resolved.interface_k_bounds[fam][0],
                resolved.interface_k_bounds[fam][1],
                eff_margin,
                allow_zero_lo=False,
            )
        else:
            k_lo_n = 1.0
            k_hi_n = 1200.0 if fam == "srna" else 600.0
        min_k_rows.append(k_lo_n)
        max_k_rows.append(k_hi_n)

        if fam in resolved.interface_n_bounds:
            fn_lo, fn_hi = resolved.interface_n_bounds[fam]
        else:
            fn_lo, fn_hi = spec_n_bounds
        n_lo_rows.append(fn_lo)
        n_hi_rows.append(fn_hi)

    log_k_lo = np.log(np.maximum(np.array(min_k_rows, dtype=np.float64), 1e-9))[:, None]
    log_k_hi = np.log(np.maximum(np.array(max_k_rows, dtype=np.float64), 1e-9))[:, None]
    hill_n_lo = np.array(n_lo_rows, dtype=np.float64)[:, None]
    hill_n_hi = np.array(n_hi_rows, dtype=np.float64)[:, None]

    # Effective k_seq_max
    if k_seq_max is not None:
        eff_k_seq_max = float(k_seq_max)
    elif resolved.sequestration_k_bounds is not None:
        eff_k_seq_max = float(resolved.sequestration_k_bounds[1]) * math.exp(eff_margin)
    else:
        eff_k_seq_max = DEFAULT_K_SEQ_MAX

    m_seq_upper = np.triu(masks.M_seq, k=1)

    def _to_jnp_pair(pair: Optional[Tuple[np.ndarray, np.ndarray]]) -> Tuple[Optional[jnp.ndarray], Optional[jnp.ndarray]]:
        if pair is None:
            return None, None
        return jnp.asarray(pair[0], dtype=jnp.float64), jnp.asarray(pair[1], dtype=jnp.float64)

    nt_p, ns_p = _to_jnp_pair(resolved.node_part_tables.get("protein"))
    nt_s, ns_s = _to_jnp_pair(resolved.node_part_tables.get("srna"))
    it_p, is_p = _to_jnp_pair(resolved.iface_tables.get("protein"))
    it_s, is_s = _to_jnp_pair(resolved.iface_tables.get("srna"))
    sit, sis = _to_jnp_pair(resolved.sensor_iface_table)
    sqt, sqs = _to_jnp_pair(resolved.seq_k_table)

    return SupergraphTopology(
        sensors=sensors,
        sensor_species_idx=jnp.asarray([plant.species_index[s] for s in sensors], dtype=jnp.int32),
        nodes=tuple(nodes),
        actuators=act_dicts,
        masks=masks,
        M_plus=jnp.asarray(masks.M_plus, dtype=jnp.float64),
        M_minus=jnp.asarray(masks.M_minus, dtype=jnp.float64),
        M_seq_upper=jnp.asarray(m_seq_upper, dtype=jnp.float64),
        tau_lo=jnp.asarray(tau_lo, dtype=jnp.float64),
        tau_hi=jnp.asarray(tau_hi, dtype=jnp.float64),
        a0_lo=jnp.asarray(a0_lo, dtype=jnp.float64),
        a0_hi=jnp.asarray(a0_hi, dtype=jnp.float64),
        am_lo=jnp.asarray(am_lo, dtype=jnp.float64),
        am_hi=jnp.asarray(am_hi, dtype=jnp.float64),
        w_tx_ctrl=jnp.asarray(w_tx_ctrl, dtype=jnp.float64),
        w_tl_ctrl=jnp.asarray(w_tl_ctrl, dtype=jnp.float64),
        is_srna_mask=jnp.asarray(is_srna, dtype=jnp.float64),
        srna_indices=srna_idx,
        protein_indices=prot_idx,
        log_k_lo=jnp.asarray(log_k_lo, dtype=jnp.float64),
        log_k_hi=jnp.asarray(log_k_hi, dtype=jnp.float64),
        hill_n_lo=jnp.asarray(hill_n_lo, dtype=jnp.float64),
        hill_n_hi=jnp.asarray(hill_n_hi, dtype=jnp.float64),
        activate_gain=float(activate_gain),
        srna_deg_rate=float(srna_deg_rate),
        k_seq_max=eff_k_seq_max,
        c_clip_max=c_clip_max,
        bounds_source=resolved.source,
        bounds_log_margin=eff_margin,
        bound_sensors=bool(bound_sensors),
        strict_library=bool(strict_library),
        strict_library_features=bool(strict_library_features),
        available_families=resolved.available_families,
        allow_sequestration=resolved.allow_sequestration,
        resolved_library=resolved,
        node_part_table_prot=nt_p,
        node_part_scales_prot=ns_p,
        node_part_table_srna=nt_s,
        node_part_scales_srna=ns_s,
        iface_table_prot=it_p,
        iface_scales_prot=is_p,
        iface_table_srna=it_s,
        iface_scales_srna=is_s,
        sensor_iface_table=sit,
        sensor_iface_scales=sis,
        seq_k_table=sqt,
        seq_k_scale=sqs,
    )


def build_supergraph_topology(
    spec: ProblemSpec,
    plant: CompiledPlant,
    nodes: Sequence[SupergraphNodeConfig],
    sensor_scales: Dict[str, float],
    layout: Optional[str] = None,
    activate_gain: float = DEFAULT_ACTIVATE_GAIN,
    srna_deg_rate: float = DEFAULT_SRNA_DEG_RATE,
    k_seq_max: Optional[float] = None,
    *,
    library_bounds: Optional[Any] = None,
    parts_catalog: Optional[Any] = None,
    parts_lib: Optional[Mapping[str, Any]] = None,
    exclude_parts: Optional[Iterable[str]] = None,
    pin_parts: Optional[Any] = None,
    bounds_log_margin: float = 0.05,
    bound_sensors: bool = False,
    strict_library: bool = False,
    strict_library_features: bool = False,
) -> SupergraphTopology:
    spec_n_lo, spec_n_hi = spec.interface.library.hill_n_bounds
    resolved = resolve_library_bounds(
        spec_hill_n_bounds=(float(spec_n_lo), float(spec_n_hi)),
        library_bounds=library_bounds,
        parts_catalog=parts_catalog,
        parts_lib=parts_lib,
        exclude_parts=exclude_parts,
        pin_parts=pin_parts,
        strict_library_features=strict_library_features,
    )
    return _assemble_topology_from_resolved(
        spec=spec,
        plant=plant,
        nodes=nodes,
        sensor_scales=sensor_scales,
        resolved=resolved,
        layout=layout,
        activate_gain=activate_gain,
        srna_deg_rate=srna_deg_rate,
        k_seq_max=k_seq_max,
        bounds_log_margin=bounds_log_margin,
        bound_sensors=bound_sensors,
        strict_library=strict_library,
        strict_library_features=strict_library_features,
    )


def _inv_sigmoid(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def init_supergraph_params(
    topo: SupergraphTopology,
    sensor_scales: Dict[str, float],
    mu_max: float,
    rng_key: jax.Array,
) -> RawSupergraphParams:
    """
    Scale-free asymmetric initialization inside the active [lo, hi] bounds of each node
    and source. Breaks symmetry across nodes of the same family (distinct tau_min,
    alpha_0, alpha_max, and K_1/2 fractions) without saturating sigmoid logits on custom
    user libraries of arbitrary kinetic scale.
    """
    n_n = topo.n_nodes
    n_src = topo.n_src
    n_dst = topo.n_dst

    keys = jax.random.split(rng_key, 8)
    tau_lo_np = np.asarray(topo.tau_lo)
    tau_hi_np = np.asarray(topo.tau_hi)
    a0_lo_np = np.asarray(topo.a0_lo)
    a0_hi_np = np.asarray(topo.a0_hi)
    am_lo_np = np.asarray(topo.am_lo)
    am_hi_np = np.asarray(topo.am_hi)

    tau_frac = np.zeros(n_n, dtype=np.float64)
    a0_frac = np.zeros(n_n, dtype=np.float64)
    am_frac = np.zeros(n_n, dtype=np.float64)
    ss_est = np.zeros(n_n, dtype=np.float64)

    for _fam_name, indices in (("protein", topo.protein_indices), ("srna", topo.srna_indices)):
        m = len(indices)
        for rank, idx in enumerate(indices):
            t_f = 0.25 if m == 1 else (0.15 + 0.70 * rank / (m - 1))
            z_f = 0.20 if m == 1 else (0.10 + 0.50 * rank / (m - 1))
            a_f = 0.35 if m == 1 else (0.20 + 0.60 * rank / (m - 1))
            tau_frac[idx] = t_f
            a0_frac[idx] = z_f
            am_frac[idx] = a_f

            tau_val = tau_lo_np[idx] + t_f * (tau_hi_np[idx] - tau_lo_np[idx])
            a0_val = a0_lo_np[idx] + z_f * (a0_hi_np[idx] - a0_lo_np[idx])
            am_val = am_lo_np[idx] + a_f * (am_hi_np[idx] - am_lo_np[idx])
            deg_h = 60.0 * np.log(2.0) / max(tau_val, 0.5) + mu_max
            ss_est[idx] = max((a0_val + 0.5 * am_val) / max(deg_h, 0.5), 1e-3)

    raw_tau = jnp.asarray(_inv_sigmoid(tau_frac)) + 0.25 * jax.random.normal(keys[0], (n_n,))
    raw_alpha_0 = jnp.asarray(_inv_sigmoid(a0_frac)) + 0.20 * jax.random.normal(keys[1], (n_n,))
    raw_alpha_max = jnp.asarray(_inv_sigmoid(am_frac)) + 0.30 * jax.random.normal(keys[2], (n_n,))

    # Edge weights initialized softly around 0.45 with asymmetric jitter
    logit_w_plus = -0.2 + 0.7 * jax.random.normal(keys[3], (n_src, n_dst))
    logit_w_minus = -0.2 + 0.7 * jax.random.normal(keys[4], (n_src, n_dst))
    srna_null_logit = jnp.zeros((n_n,), dtype=jnp.float64)

    # Target initial K_1/2 across realistic source operating range, clamped safely inside [0.10, 0.85]
    # of each source's library log-span so wide libraries (e.g., 14..3200) don't saturate logits.
    log_k_lo_np = np.asarray(topo.log_k_lo)[:, 0]
    log_k_hi_np = np.asarray(topo.log_k_hi)[:, 0]
    src_scales = [max(float(sensor_scales.get(s, 100.0)), 1e-3) for s in topo.sensors] + list(ss_est)
    k_frac_p = np.zeros((n_src, n_dst), dtype=np.float64)
    k_frac_m = np.zeros((n_src, n_dst), dtype=np.float64)
    for si, sc in enumerate(src_scales):
        span = max(log_k_hi_np[si] - log_k_lo_np[si], 1e-6)
        for dj in range(n_dst):
            mult_p = 0.20 + 0.55 * ((si + dj) % 3) / 2.0
            mult_m = 0.30 + 0.55 * ((si + 2 * dj + 1) % 3) / 2.0
            kp = math.log(max(sc * mult_p, 1e-6))
            km = math.log(max(sc * mult_m, 1e-6))
            k_frac_p[si, dj] = float(np.clip((kp - log_k_lo_np[si]) / span, 0.10, 0.85))
            k_frac_m[si, dj] = float(np.clip((km - log_k_lo_np[si]) / span, 0.10, 0.85))

    raw_log_k_plus = jnp.asarray(_inv_sigmoid(k_frac_p)) + 0.40 * jax.random.normal(keys[5], (n_src, n_dst))
    raw_log_k_minus = jnp.asarray(_inv_sigmoid(k_frac_m)) + 0.40 * jax.random.normal(keys[6], (n_src, n_dst))

    raw_n_plus = 0.5 * jax.random.normal(keys[7], (n_src, n_dst))
    raw_n_minus = -0.5 * jax.random.normal(keys[7], (n_src, n_dst))

    # Sequestration starts effectively off (~1.2e-4 * k_seq_max); gradients lift it only if needed
    raw_k_seq = jnp.full((n_n, n_n), -9.0, dtype=jnp.float64)

    return RawSupergraphParams(
        raw_tau=raw_tau,
        raw_alpha_0=raw_alpha_0,
        raw_alpha_max=raw_alpha_max,
        logit_w_plus=logit_w_plus,
        logit_w_minus=logit_w_minus,
        srna_null_logit=srna_null_logit,
        raw_log_k_plus=raw_log_k_plus,
        raw_log_k_minus=raw_log_k_minus,
        raw_n_plus=raw_n_plus,
        raw_n_minus=raw_n_minus,
        raw_k_seq=raw_k_seq,
    )


def from_state(
    spec: ProblemSpec,
    plant: CompiledPlant,
    prev_topo: SupergraphTopology,
    prev_raw: RawSupergraphParams,
    add_nodes: Sequence[SupergraphNodeConfig],
    sensor_scales: Dict[str, float],
    rng_key: jax.Array,
    eps_weight: float = 1e-3,
    activate_gain: Optional[float] = None,
    srna_deg_rate: Optional[float] = None,
    *,
    library_bounds: Optional[Any] = None,
    parts_catalog: Optional[Any] = None,
    parts_lib: Optional[Mapping[str, Any]] = None,
    exclude_parts: Optional[Iterable[str]] = None,
    pin_parts: Optional[Any] = None,
    bounds_log_margin: Optional[float] = None,
    bound_sensors: Optional[bool] = None,
    strict_library: Optional[bool] = None,
    strict_library_features: Optional[bool] = None,
) -> Tuple[SupergraphTopology, RawSupergraphParams]:
    """
    Expansion hook for scaffold & future N -> N+1 / layered growth.
    Copies all learned parameters onto old indices, preserves library constraints,
    and gives newly added nodes tiny asymmetric outgoing weights (~eps_weight)
    so dynamics at step 0 is preserved.
    """
    all_nodes = list(prev_topo.nodes) + list(add_nodes)
    eff_margin = prev_topo.bounds_log_margin if bounds_log_margin is None else bounds_log_margin
    eff_bound_sensors = prev_topo.bound_sensors if bound_sensors is None else bound_sensors
    eff_strict = prev_topo.strict_library if strict_library is None else strict_library
    eff_strict_feat = prev_topo.strict_library_features if strict_library_features is None else strict_library_features

    if (
        library_bounds is None
        and parts_catalog is None
        and parts_lib is None
        and prev_topo.resolved_library is not None
    ):
        new_topo = _assemble_topology_from_resolved(
            spec=spec,
            plant=plant,
            nodes=all_nodes,
            sensor_scales=sensor_scales,
            resolved=prev_topo.resolved_library,
            layout=prev_topo.masks.mode,
            activate_gain=prev_topo.activate_gain if activate_gain is None else activate_gain,
            srna_deg_rate=prev_topo.srna_deg_rate if srna_deg_rate is None else srna_deg_rate,
            k_seq_max=prev_topo.k_seq_max,
            bounds_log_margin=eff_margin,
            bound_sensors=eff_bound_sensors,
            strict_library=eff_strict,
            strict_library_features=eff_strict_feat,
        )
    else:
        new_topo = build_supergraph_topology(
            spec=spec,
            plant=plant,
            nodes=all_nodes,
            sensor_scales=sensor_scales,
            layout=prev_topo.masks.mode,
            activate_gain=prev_topo.activate_gain if activate_gain is None else activate_gain,
            srna_deg_rate=prev_topo.srna_deg_rate if srna_deg_rate is None else srna_deg_rate,
            k_seq_max=prev_topo.k_seq_max,
            library_bounds=library_bounds,
            parts_catalog=parts_catalog,
            parts_lib=parts_lib,
            exclude_parts=exclude_parts,
            pin_parts=pin_parts,
            bounds_log_margin=eff_margin,
            bound_sensors=eff_bound_sensors,
            strict_library=eff_strict,
            strict_library_features=eff_strict_feat,
        )

    k_init, k1, k2 = jax.random.split(rng_key, 3)
    new_raw = init_supergraph_params(new_topo, sensor_scales, float(plant.mu_max), k_init)

    n_s = prev_topo.n_sensors
    n_old = prev_topo.n_nodes
    n_new = new_topo.n_nodes
    if n_old > 0:
        new_raw = RawSupergraphParams(
            raw_tau=new_raw.raw_tau.at[:n_old].set(prev_raw.raw_tau),
            raw_alpha_0=new_raw.raw_alpha_0.at[:n_old].set(prev_raw.raw_alpha_0),
            raw_alpha_max=new_raw.raw_alpha_max.at[:n_old].set(prev_raw.raw_alpha_max),
            logit_w_plus=new_raw.logit_w_plus,
            logit_w_minus=new_raw.logit_w_minus,
            srna_null_logit=new_raw.srna_null_logit.at[:n_old].set(prev_raw.srna_null_logit),
            raw_log_k_plus=new_raw.raw_log_k_plus,
            raw_log_k_minus=new_raw.raw_log_k_minus,
            raw_n_plus=new_raw.raw_n_plus,
            raw_n_minus=new_raw.raw_n_minus,
            raw_k_seq=new_raw.raw_k_seq.at[:n_old, :n_old].set(prev_raw.raw_k_seq),
        )

    def _copy_edge_mat(dst: jnp.ndarray, src: jnp.ndarray) -> jnp.ndarray:
        dst = dst.at[:n_s, :n_old].set(src[:n_s, :n_old])
        dst = dst.at[:n_s, n_new:].set(src[:n_s, n_old:])
        dst = dst.at[n_s:n_s + n_old, :n_old].set(src[n_s:, :n_old])
        dst = dst.at[n_s:n_s + n_old, n_new:].set(src[n_s:, n_old:])
        return dst

    eps_logit = float(_inv_sigmoid(np.array(eps_weight, dtype=np.float64)))

    logit_wp = _copy_edge_mat(new_raw.logit_w_plus, prev_raw.logit_w_plus)
    logit_wm = _copy_edge_mat(new_raw.logit_w_minus, prev_raw.logit_w_minus)
    logit_wp = logit_wp.at[n_s + n_old:, :].set(
        eps_logit + 0.25 * jax.random.normal(k1, (n_new - n_old, new_topo.n_dst))
    )
    logit_wm = logit_wm.at[n_s + n_old:, :].set(
        eps_logit + 0.25 * jax.random.normal(k2, (n_new - n_old, new_topo.n_dst))
    )
    srna_null = new_raw.srna_null_logit
    for idx in range(n_old, n_new):
        if new_topo.nodes[idx].family == "srna":
            srna_null = srna_null.at[idx].set(-eps_logit)

    raw_k_seq_new = jnp.full((n_new, n_new), eps_logit, dtype=jnp.float64)
    if n_old > 0:
        raw_k_seq_new = raw_k_seq_new.at[:n_old, :n_old].set(prev_raw.raw_k_seq)

    return new_topo, RawSupergraphParams(
        raw_tau=new_raw.raw_tau,
        raw_alpha_0=new_raw.raw_alpha_0,
        raw_alpha_max=new_raw.raw_alpha_max,
        logit_w_plus=logit_wp,
        logit_w_minus=logit_wm,
        srna_null_logit=srna_null,
        raw_log_k_plus=_copy_edge_mat(new_raw.raw_log_k_plus, prev_raw.raw_log_k_plus),
        raw_log_k_minus=_copy_edge_mat(new_raw.raw_log_k_minus, prev_raw.raw_log_k_minus),
        raw_n_plus=_copy_edge_mat(new_raw.raw_n_plus, prev_raw.raw_n_plus),
        raw_n_minus=_copy_edge_mat(new_raw.raw_n_minus, prev_raw.raw_n_minus),
        raw_k_seq=raw_k_seq_new,
    )


def expand_constraints(
    prev_topo: SupergraphTopology,
    prev_constraints: SupergraphConstraints,
    new_topo: SupergraphTopology,
) -> SupergraphConstraints:
    """Pads SupergraphConstraints when expanding prev_topo -> new_topo via from_state."""
    n_s = prev_topo.n_sensors
    n_old = prev_topo.n_nodes
    n_new = new_topo.n_nodes

    def _pad_1d(arr: jnp.ndarray) -> jnp.ndarray:
        out = jnp.zeros((n_new,), dtype=jnp.float64)
        return out.at[:n_old].set(arr) if n_old > 0 else out

    def _pad_nn(arr: jnp.ndarray) -> jnp.ndarray:
        out = jnp.zeros((n_new, n_new), dtype=jnp.float64)
        return out.at[:n_old, :n_old].set(arr) if n_old > 0 else out

    def _pad_edge(arr: jnp.ndarray) -> jnp.ndarray:
        out = jnp.zeros((new_topo.n_src, new_topo.n_dst), dtype=jnp.float64)
        out = out.at[:n_s, :n_old].set(arr[:n_s, :n_old])
        out = out.at[:n_s, n_new:].set(arr[:n_s, n_old:])
        if n_old > 0:
            out = out.at[n_s : n_s + n_old, :n_old].set(arr[n_s:, :n_old])
            out = out.at[n_s : n_s + n_old, n_new:].set(arr[n_s:, n_old:])
        return out

    return SupergraphConstraints(
        lock_tau=_pad_1d(prev_constraints.lock_tau),
        val_tau=_pad_1d(prev_constraints.val_tau),
        lock_alpha_0=_pad_1d(prev_constraints.lock_alpha_0),
        val_alpha_0=_pad_1d(prev_constraints.val_alpha_0),
        lock_alpha_max=_pad_1d(prev_constraints.lock_alpha_max),
        val_alpha_max=_pad_1d(prev_constraints.val_alpha_max),
        lock_log_k_plus=_pad_edge(prev_constraints.lock_log_k_plus),
        val_log_k_plus=_pad_edge(prev_constraints.val_log_k_plus),
        lock_log_k_minus=_pad_edge(prev_constraints.lock_log_k_minus),
        val_log_k_minus=_pad_edge(prev_constraints.val_log_k_minus),
        lock_n_plus=_pad_edge(prev_constraints.lock_n_plus),
        val_n_plus=_pad_edge(prev_constraints.val_n_plus),
        lock_n_minus=_pad_edge(prev_constraints.lock_n_minus),
        val_n_minus=_pad_edge(prev_constraints.val_n_minus),
        lock_k_seq=_pad_nn(prev_constraints.lock_k_seq),
        val_k_seq=_pad_nn(prev_constraints.val_k_seq),
        lock_w_plus=_pad_edge(prev_constraints.lock_w_plus),
        lock_w_minus=_pad_edge(prev_constraints.lock_w_minus),
        lock_seq_topo=_pad_nn(prev_constraints.lock_seq_topo),
        lock_node_topo=_pad_1d(prev_constraints.lock_node_topo),
    )


def build_seed_supergraph(
    spec: ProblemSpec,
    plant: CompiledPlant,
    sensor_scales: Dict[str, float],
    extra_protein: int = 0,
    extra_srna: int = 0,
    layout: Optional[str] = None,
    activate_gain: float = DEFAULT_ACTIVATE_GAIN,
    srna_deg_rate: float = DEFAULT_SRNA_DEG_RATE,
    k_seq_max: Optional[float] = None,
    force_lock_all: bool = False,
    controller_seed: Optional[Any] = None,
    *,
    library_bounds: Optional[Any] = None,
    parts_catalog: Optional[Any] = None,
    parts_lib: Optional[Mapping[str, Any]] = None,
    exclude_parts: Optional[Iterable[str]] = None,
    pin_parts: Optional[Any] = None,
    bounds_log_margin: float = 0.05,
    bound_sensors: bool = False,
    strict_library: bool = False,
    strict_library_features: bool = False,
) -> Tuple[SupergraphTopology, SupergraphConstraints, FixedTopologyMasks, Dict[str, Any]]:
    """
    Builds SupergraphTopology + SupergraphConstraints + exact seed FixedTopologyMasks + metadata
    from spec.interface.controller for scaffold / retune / evaluate modes.
    """
    seed = controller_seed if controller_seed is not None else spec.interface.controller
    if seed is None:
        raise ValueError("build_seed_supergraph requires spec.interface.controller (or controller_seed).")

    seed_nodes_cfg: List[SupergraphNodeConfig] = []
    used_ids: Set[str] = set()
    for nd in seed.nodes:
        fam = str(nd.family or "protein").strip()
        if fam not in ("protein", "srna"):
            raise ValueError(f"Unsupported family '{fam}' on seed node '{nd.id}'.")
        seed_nodes_cfg.append(
            SupergraphNodeConfig(
                id=str(nd.id),
                family=fam,
                layer_id=int(getattr(nd, "layer_id", 0)),
                w_tx=float(nd.w_tx) if nd.w_tx is not None else None,
                w_tl=float(nd.w_tl) if nd.w_tl is not None else None,
            )
        )
        used_ids.add(str(nd.id))

    def _next_free_id(counter: List[int]) -> str:
        while f"C{counter[0]}" in used_ids:
            counter[0] += 1
        nid = f"C{counter[0]}"
        used_ids.add(nid)
        counter[0] += 1
        return nid

    cnt = [0]
    free_nodes_cfg: List[SupergraphNodeConfig] = []
    for _ in range(max(int(extra_protein), 0)):
        free_nodes_cfg.append(SupergraphNodeConfig(id=_next_free_id(cnt), family="protein", layer_id=0))
    for _ in range(max(int(extra_srna), 0)):
        free_nodes_cfg.append(SupergraphNodeConfig(id=_next_free_id(cnt), family="srna", layer_id=0))

    all_nodes = tuple(seed_nodes_cfg + free_nodes_cfg)
    topo = build_supergraph_topology(
        spec=spec,
        plant=plant,
        nodes=all_nodes,
        sensor_scales=sensor_scales,
        layout=layout,
        activate_gain=activate_gain,
        srna_deg_rate=srna_deg_rate,
        k_seq_max=k_seq_max,
        library_bounds=library_bounds,
        parts_catalog=parts_catalog,
        parts_lib=parts_lib,
        exclude_parts=exclude_parts,
        pin_parts=pin_parts,
        bounds_log_margin=bounds_log_margin,
        bound_sensors=bound_sensors,
        strict_library=strict_library,
        strict_library_features=strict_library_features,
    )

    n_n = topo.n_nodes
    n_src = topo.n_src
    n_dst = topo.n_dst
    node_idx = {nd.id: i for i, nd in enumerate(topo.nodes)}
    src_idx = {s: i for i, s in enumerate(topo.masks.sources)}
    dst_idx = {d: i for i, d in enumerate(topo.masks.targets)}

    lock_tau = np.zeros((n_n,), dtype=np.float64)
    val_tau = np.zeros((n_n,), dtype=np.float64)
    lock_a0 = np.zeros((n_n,), dtype=np.float64)
    val_a0 = np.zeros((n_n,), dtype=np.float64)
    lock_am = np.zeros((n_n,), dtype=np.float64)
    val_am = np.zeros((n_n,), dtype=np.float64)
    lock_lkp = np.zeros((n_src, n_dst), dtype=np.float64)
    val_lkp = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_lkm = np.zeros((n_src, n_dst), dtype=np.float64)
    val_lkm = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_np = np.zeros((n_src, n_dst), dtype=np.float64)
    val_np = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_nm = np.zeros((n_src, n_dst), dtype=np.float64)
    val_nm = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_ks = np.zeros((n_n, n_n), dtype=np.float64)
    val_ks = np.zeros((n_n, n_n), dtype=np.float64)
    lock_wp = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_wm = np.zeros((n_src, n_dst), dtype=np.float64)
    lock_seq_topo = np.zeros((n_n, n_n), dtype=np.float64)
    lock_node_topo = np.zeros((n_n,), dtype=np.float64)

    seed_wp = np.zeros((n_src, n_dst), dtype=np.float64)
    seed_wm = np.zeros((n_src, n_dst), dtype=np.float64)
    seed_ks_mask = np.zeros((n_n, n_n), dtype=np.float64)
    seed_alive = np.zeros((n_n,), dtype=np.float64)

    seed_meta: Dict[str, Any] = {
        "nodes": {},
        "edges": {},
        "sequestration": {},
        "preserve_ids": set(),
    }

    for nd in seed.nodes:
        ni = node_idx[str(nd.id)]
        fam = topo.nodes[ni].family
        eff_lock = "all" if force_lock_all else str(getattr(nd, "lock", "topology"))
        seed_alive[ni] = 1.0
        if eff_lock in ("topology", "all"):
            lock_node_topo[ni] = 1.0
            seed_meta["preserve_ids"].add(str(nd.id))

        tau_def = 5.0 if fam == "srna" else 30.0
        if eff_lock == "all":
            if nd.tau_min is not None or force_lock_all:
                lock_tau[ni] = 1.0
                val_tau[ni] = float(nd.tau_min if nd.tau_min is not None else tau_def)
            if nd.alpha_0 is not None or force_lock_all:
                lock_a0[ni] = 1.0
                val_a0[ni] = float(nd.alpha_0 if nd.alpha_0 is not None else 0.5)
            if nd.alpha_max is not None or force_lock_all:
                lock_am[ni] = 1.0
                val_am[ni] = float(nd.alpha_max if nd.alpha_max is not None else 100.0)

        meta_nd: Dict[str, Any] = {"lock": eff_lock}
        if getattr(nd, "part_id", None):
            meta_nd["part_id"] = str(nd.part_id)
        if getattr(nd, "tf_family", None):
            meta_nd["tf_family"] = str(nd.tf_family)
        seed_meta["nodes"][str(nd.id)] = meta_nd

    for ed in seed.edges:
        src = str(ed.source)
        dst = str(ed.target)
        mode = str(getattr(ed, "mode", "activate"))
        eff_lock = "all" if force_lock_all else str(getattr(ed, "lock", "topology"))
        if src not in src_idx or dst not in dst_idx:
            raise ValueError(f"Seed edge '{src} -> {dst}' references unknown source/target.")
        si = src_idx[src]
        di = dst_idx[dst]

        if mode == "activate":
            if topo.masks.M_plus[si, di] < 0.5:
                raise ValueError(
                    f"Seed edge '{src} --(activate)--> {dst}' is disallowed by biophysical/library adjacency mask."
                )
            seed_wp[si, di] = 1.0
            if eff_lock in ("topology", "all"):
                lock_wp[si, di] = 1.0
            if eff_lock == "all":
                if ed.k_half is not None or force_lock_all:
                    lock_lkp[si, di] = 1.0
                    val_lkp[si, di] = float(np.log(max(float(ed.k_half if ed.k_half is not None else 50.0), 1e-6)))
                if ed.hill_n is not None or force_lock_all:
                    lock_np[si, di] = 1.0
                    val_np[si, di] = float(ed.hill_n if ed.hill_n is not None else 2.0)
        elif mode == "repress":
            if topo.masks.M_minus[si, di] < 0.5:
                hint = " (actuator targets always use mode='activate')" if dst.startswith("act:") else ""
                raise ValueError(
                    f"Seed edge '{src} --(repress)--> {dst}' is disallowed by biophysical/library adjacency mask{hint}."
                )
            seed_wm[si, di] = 1.0
            if eff_lock in ("topology", "all"):
                lock_wm[si, di] = 1.0
            if eff_lock == "all":
                if ed.k_half is not None or force_lock_all:
                    lock_lkm[si, di] = 1.0
                    val_lkm[si, di] = float(np.log(max(float(ed.k_half if ed.k_half is not None else 50.0), 1e-6)))
                if ed.hill_n is not None or force_lock_all:
                    lock_nm[si, di] = 1.0
                    val_nm[si, di] = float(ed.hill_n if ed.hill_n is not None else 2.0)
        else:
            raise ValueError(f"Unsupported edge mode '{mode}' on '{src} -> {dst}'.")

        meta_ed: Dict[str, Any] = {"lock": eff_lock}
        if getattr(ed, "part_id", None):
            meta_ed["part_id"] = str(ed.part_id)
        seed_meta["edges"][(src, dst, mode)] = meta_ed

    for sq in getattr(seed, "sequestration", []) or []:
        sa = str(getattr(sq, "species_a", None) or getattr(sq, "node_a", ""))
        sb = str(getattr(sq, "species_b", None) or getattr(sq, "node_b", ""))
        if sa not in node_idx or sb not in node_idx or sa == sb:
            raise ValueError(f"Invalid seed sequestration pair ({sa!r}, {sb!r}).")
        ia, ib = node_idx[sa], node_idx[sb]
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        if topo.masks.M_seq[lo, hi] < 0.5:
            raise ValueError(f"Seed sequestration ({sa}, {sb}) is disallowed by biophysical/library mask.")
        eff_lock = "all" if force_lock_all else str(getattr(sq, "lock", "topology"))
        seed_ks_mask[lo, hi] = 1.0
        if eff_lock in ("topology", "all"):
            lock_seq_topo[lo, hi] = 1.0
        if eff_lock == "all":
            if sq.k_seq is not None or force_lock_all:
                lock_ks[lo, hi] = 1.0
                val_ks[lo, hi] = float(sq.k_seq if sq.k_seq is not None else 0.1)
        seed_meta["sequestration"][tuple(sorted((sa, sb)))] = {"lock": eff_lock}

    constraints = SupergraphConstraints(
        lock_tau=jnp.asarray(lock_tau, dtype=jnp.float64),
        val_tau=jnp.asarray(val_tau, dtype=jnp.float64),
        lock_alpha_0=jnp.asarray(lock_a0, dtype=jnp.float64),
        val_alpha_0=jnp.asarray(val_a0, dtype=jnp.float64),
        lock_alpha_max=jnp.asarray(lock_am, dtype=jnp.float64),
        val_alpha_max=jnp.asarray(val_am, dtype=jnp.float64),
        lock_log_k_plus=jnp.asarray(lock_lkp, dtype=jnp.float64),
        val_log_k_plus=jnp.asarray(val_lkp, dtype=jnp.float64),
        lock_log_k_minus=jnp.asarray(lock_lkm, dtype=jnp.float64),
        val_log_k_minus=jnp.asarray(val_lkm, dtype=jnp.float64),
        lock_n_plus=jnp.asarray(lock_np, dtype=jnp.float64),
        val_n_plus=jnp.asarray(val_np, dtype=jnp.float64),
        lock_n_minus=jnp.asarray(lock_nm, dtype=jnp.float64),
        val_n_minus=jnp.asarray(val_nm, dtype=jnp.float64),
        lock_k_seq=jnp.asarray(lock_ks, dtype=jnp.float64),
        val_k_seq=jnp.asarray(val_ks, dtype=jnp.float64),
        lock_w_plus=jnp.asarray(lock_wp, dtype=jnp.float64),
        lock_w_minus=jnp.asarray(lock_wm, dtype=jnp.float64),
        lock_seq_topo=jnp.asarray(lock_seq_topo, dtype=jnp.float64),
        lock_node_topo=jnp.asarray(lock_node_topo, dtype=jnp.float64),
    )

    seed_fixed_masks = FixedTopologyMasks(
        w_plus=jnp.asarray(seed_wp, dtype=jnp.float64),
        w_minus=jnp.asarray(seed_wm, dtype=jnp.float64),
        k_seq_mask=jnp.asarray(seed_ks_mask, dtype=jnp.float64),
        node_alive=jnp.asarray(seed_alive, dtype=jnp.float64),
    )
    return topo, constraints, seed_fixed_masks, seed_meta


def init_params_from_seed(
    topo: SupergraphTopology,
    seed: Any,
    sensor_scales: Dict[str, float],
    mu_max: float,
    rng_key: jax.Array,
    auto_rescale_k_half: bool = False,
    jitter_scale: float = 0.20,
) -> RawSupergraphParams:
    """
    Initializes RawSupergraphParams around a ControllerSeedSpec.
    Handles per-source (n_src, 1) `log_k_lo/hi` and `hill_n_lo/hi` arrays.
    When auto_rescale_k_half=True (retune mode), unlocked K_1/2 values are rescaled to
    [0.2, 0.8] * sensor_scale for sensors and [0.15, 0.70] * C_i^ss for internal nodes.
    """
    base = init_supergraph_params(topo, sensor_scales, mu_max, rng_key)
    rng = np.random.default_rng(int(jax.random.bits(rng_key)) & 0xFFFFFFFF)

    raw_tau = np.asarray(base.raw_tau).copy()
    raw_a0 = np.asarray(base.raw_alpha_0).copy()
    raw_am = np.asarray(base.raw_alpha_max).copy()
    logit_wp = np.asarray(base.logit_w_plus).copy()
    logit_wm = np.asarray(base.logit_w_minus).copy()
    srna_null = np.asarray(base.srna_null_logit).copy()
    raw_lkp = np.asarray(base.raw_log_k_plus).copy()
    raw_lkm = np.asarray(base.raw_log_k_minus).copy()
    raw_np = np.asarray(base.raw_n_plus).copy()
    raw_nm = np.asarray(base.raw_n_minus).copy()
    raw_ks = np.asarray(base.raw_k_seq).copy()

    tau_lo = np.asarray(topo.tau_lo)
    tau_hi = np.asarray(topo.tau_hi)
    a0_lo = np.asarray(topo.a0_lo)
    a0_hi = np.asarray(topo.a0_hi)
    am_lo = np.asarray(topo.am_lo)
    am_hi = np.asarray(topo.am_hi)
    lk_lo = np.broadcast_to(np.asarray(topo.log_k_lo, dtype=np.float64), (topo.n_src, 1))[:, 0]
    lk_hi = np.broadcast_to(np.asarray(topo.log_k_hi, dtype=np.float64), (topo.n_src, 1))[:, 0]
    hn_lo = np.broadcast_to(np.asarray(topo.hill_n_lo, dtype=np.float64), (topo.n_src, 1))[:, 0]
    hn_hi = np.broadcast_to(np.asarray(topo.hill_n_hi, dtype=np.float64), (topo.n_src, 1))[:, 0]

    node_idx = {nd.id: i for i, nd in enumerate(topo.nodes)}
    src_idx = {s: i for i, s in enumerate(topo.masks.sources)}
    dst_idx = {d: i for i, d in enumerate(topo.masks.targets)}
    sensor_set = set(topo.sensors)

    def _to_logit(val: float, lo: float, hi: float, jit: float) -> float:
        frac = (float(val) - float(lo)) / max(float(hi) - float(lo), 1e-12)
        base_l = float(_inv_sigmoid(np.array(frac, dtype=np.float64)))
        return base_l + (float(rng.normal(0.0, jit)) if jit > 0.0 else 0.0)

    tau_est = np.zeros((topo.n_nodes,), dtype=np.float64)
    am_est = np.zeros((topo.n_nodes,), dtype=np.float64)
    for i in range(topo.n_nodes):
        tau_est[i] = 0.5 * (tau_lo[i] + tau_hi[i])
        am_est[i] = 0.5 * (am_lo[i] + am_hi[i])

    for nd in seed.nodes:
        ni = node_idx[str(nd.id)]
        jit = 0.0 if str(getattr(nd, "lock", "topology")) == "all" else float(jitter_scale)
        if nd.tau_min is not None:
            tau_est[ni] = float(nd.tau_min)
            raw_tau[ni] = _to_logit(float(nd.tau_min), tau_lo[ni], tau_hi[ni], jit)
        if nd.alpha_0 is not None:
            raw_a0[ni] = _to_logit(float(nd.alpha_0), a0_lo[ni], a0_hi[ni], jit)
        if nd.alpha_max is not None:
            am_est[ni] = float(nd.alpha_max)
            raw_am[ni] = _to_logit(float(nd.alpha_max), am_lo[ni], am_hi[ni], jit)

    for ed in seed.edges:
        src = str(ed.source)
        dst = str(ed.target)
        mode = str(getattr(ed, "mode", "activate"))
        si = src_idx[src]
        di = dst_idx[dst]
        is_all = str(getattr(ed, "lock", "topology")) == "all"
        jit = 0.0 if is_all else float(jitter_scale)

        if mode == "activate":
            logit_wp[si, di] = 4.0
            logit_wm[si, di] = -4.0
        else:
            logit_wm[si, di] = 4.0
            logit_wp[si, di] = -4.0

        if src in node_idx and topo.nodes[node_idx[src]].family == "srna":
            srna_null[node_idx[src]] = -4.0

        k_val: Optional[float] = float(ed.k_half) if ed.k_half is not None else None
        if auto_rescale_k_half and not is_all:
            if src in sensor_set:
                sc = max(float(sensor_scales.get(src, 100.0)), 1.0)
                frac_s = 0.45 if jitter_scale == 0.0 else float(rng.uniform(0.20, 0.80))
                k_val = frac_s * sc
            else:
                ni_src = node_idx[src]
                gamma_h = 60.0 * np.log(2.0) / max(tau_est[ni_src], 1e-3)
                c_ss = am_est[ni_src] / max(gamma_h + float(mu_max), 1e-3)
                frac_c = 0.35 if jitter_scale == 0.0 else float(rng.uniform(0.15, 0.70))
                k_val = max(1e-3, frac_c * c_ss)
            k_jit = 0.0
        else:
            k_jit = jit

        if k_val is not None:
            lk = float(np.log(max(k_val, 1e-6)))
            if mode == "activate":
                raw_lkp[si, di] = _to_logit(lk, lk_lo[si], lk_hi[si], k_jit)
            else:
                raw_lkm[si, di] = _to_logit(lk, lk_lo[si], lk_hi[si], k_jit)

        if ed.hill_n is not None:
            if mode == "activate":
                raw_np[si, di] = _to_logit(float(ed.hill_n), hn_lo[si], hn_hi[si], jit)
            else:
                raw_nm[si, di] = _to_logit(float(ed.hill_n), hn_lo[si], hn_hi[si], jit)

    for sq in getattr(seed, "sequestration", []) or []:
        sa = str(getattr(sq, "species_a", None) or getattr(sq, "node_a", ""))
        sb = str(getattr(sq, "species_b", None) or getattr(sq, "node_b", ""))
        ia, ib = node_idx[sa], node_idx[sb]
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        is_all = str(getattr(sq, "lock", "topology")) == "all"
        jit = 0.0 if is_all else float(jitter_scale)
        k_seq_v = float(sq.k_seq) if sq.k_seq is not None else 0.1 * topo.k_seq_max
        raw_ks[lo, hi] = _to_logit(k_seq_v, 0.0, topo.k_seq_max, jit)

    return RawSupergraphParams(
        raw_tau=jnp.asarray(raw_tau, dtype=jnp.float64),
        raw_alpha_0=jnp.asarray(raw_a0, dtype=jnp.float64),
        raw_alpha_max=jnp.asarray(raw_am, dtype=jnp.float64),
        logit_w_plus=jnp.asarray(logit_wp, dtype=jnp.float64),
        logit_w_minus=jnp.asarray(logit_wm, dtype=jnp.float64),
        srna_null_logit=jnp.asarray(srna_null, dtype=jnp.float64),
        raw_log_k_plus=jnp.asarray(raw_lkp, dtype=jnp.float64),
        raw_log_k_minus=jnp.asarray(raw_lkm, dtype=jnp.float64),
        raw_n_plus=jnp.asarray(raw_np, dtype=jnp.float64),
        raw_n_minus=jnp.asarray(raw_nm, dtype=jnp.float64),
        raw_k_seq=jnp.asarray(raw_ks, dtype=jnp.float64),
    )


# =============================================================================
# 4. UNPACKING, NEUTRAL GATES, SOFT SNAP & DIFFERENTIABLE CLOSED-LOOP SOLVER
# =============================================================================

def unpack_params(
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    srna_temp: jnp.ndarray | float = 1.0,
    fixed_masks: Optional[FixedTopologyMasks] = None,
    constraints: Optional[SupergraphConstraints] = None,
) -> Dict[str, jnp.ndarray]:
    tau_min = topo.tau_lo + (topo.tau_hi - topo.tau_lo) * jax.nn.sigmoid(raw.raw_tau)
    alpha_0 = topo.a0_lo + (topo.a0_hi - topo.a0_lo) * jax.nn.sigmoid(raw.raw_alpha_0)
    alpha_max = topo.am_lo + (topo.am_hi - topo.am_lo) * jax.nn.sigmoid(raw.raw_alpha_max)

    log_k_plus = topo.log_k_lo + (topo.log_k_hi - topo.log_k_lo) * jax.nn.sigmoid(raw.raw_log_k_plus)
    log_k_minus = topo.log_k_lo + (topo.log_k_hi - topo.log_k_lo) * jax.nn.sigmoid(raw.raw_log_k_minus)
    n_plus = topo.hill_n_lo + (topo.hill_n_hi - topo.hill_n_lo) * jax.nn.sigmoid(raw.raw_n_plus)
    n_minus = topo.hill_n_lo + (topo.hill_n_hi - topo.hill_n_lo) * jax.nn.sigmoid(raw.raw_n_minus)

    if constraints is not None:
        tau_min = jnp.where(constraints.lock_tau > 0.5, constraints.val_tau, tau_min)
        alpha_0 = jnp.where(constraints.lock_alpha_0 > 0.5, constraints.val_alpha_0, alpha_0)
        alpha_max = jnp.where(constraints.lock_alpha_max > 0.5, constraints.val_alpha_max, alpha_max)
        log_k_plus = jnp.where(constraints.lock_log_k_plus > 0.5, constraints.val_log_k_plus, log_k_plus)
        log_k_minus = jnp.where(constraints.lock_log_k_minus > 0.5, constraints.val_log_k_minus, log_k_minus)
        n_plus = jnp.where(constraints.lock_n_plus > 0.5, constraints.val_n_plus, n_plus)
        n_minus = jnp.where(constraints.lock_n_minus > 0.5, constraints.val_n_minus, n_minus)

    if fixed_masks is not None:
        w_plus = fixed_masks.w_plus * topo.M_plus
        w_minus = fixed_masks.w_minus * topo.M_minus
        k_seq_tilde = jax.nn.sigmoid(raw.raw_k_seq) * fixed_masks.k_seq_mask * topo.M_seq_upper
        node_alive = fixed_masks.node_alive
        alpha_0 = alpha_0 * node_alive
        alpha_max = alpha_max * node_alive
    else:
        w_plus = jax.nn.sigmoid(raw.logit_w_plus) * topo.M_plus
        w_minus = jax.nn.sigmoid(raw.logit_w_minus) * topo.M_minus

        # Smoothly enforce sRNA out-degree <= 1 via softmax + learnable null channel
        temp = jnp.maximum(jnp.asarray(srna_temp, dtype=jnp.float64), 0.1)
        n_s = topo.n_sensors
        n_dst = topo.n_dst
        for ni in topo.srna_indices:
            s_idx = n_s + ni
            valid_np = np.concatenate([topo.masks.M_plus[s_idx], topo.masks.M_minus[s_idx]])
            if np.sum(valid_np) <= 0.0:
                continue
            valid = jnp.asarray(valid_np, dtype=jnp.float64)
            row_logits = jnp.concatenate([raw.logit_w_plus[s_idx], raw.logit_w_minus[s_idx]])
            masked = jnp.where(valid > 0.5, row_logits, -1e9)
            null_l = raw.srna_null_logit[ni : ni + 1]
            probs = jax.nn.softmax(jnp.concatenate([masked, null_l], axis=0) / temp)
            wp_row = probs[:n_dst] * topo.M_plus[s_idx]
            wm_row = probs[n_dst : 2 * n_dst] * topo.M_minus[s_idx]
            if constraints is not None:
                srna_locked = (
                    jnp.sum(constraints.lock_w_plus[s_idx]) + jnp.sum(constraints.lock_w_minus[s_idx])
                ) > 0.5
                wp_row = jnp.where(srna_locked, constraints.lock_w_plus[s_idx] * topo.M_plus[s_idx], wp_row)
                wm_row = jnp.where(srna_locked, constraints.lock_w_minus[s_idx] * topo.M_minus[s_idx], wm_row)
            w_plus = w_plus.at[s_idx].set(wp_row)
            w_minus = w_minus.at[s_idx].set(wm_row)

        if constraints is not None:
            w_plus = jnp.where(
                constraints.lock_w_plus > 0.5,
                topo.M_plus,
                jnp.where(constraints.lock_w_minus > 0.5, 0.0, w_plus),
            )
            w_minus = jnp.where(
                constraints.lock_w_minus > 0.5,
                topo.M_minus,
                jnp.where(constraints.lock_w_plus > 0.5, 0.0, w_minus),
            )
            for ia, ir in topo.masks.dual_act_pairs:
                da = topo.n_nodes + ia
                dr = topo.n_nodes + ir
                w_plus = w_plus.at[:, dr].set(
                    jnp.where(constraints.lock_w_plus[:, da] > 0.5, 0.0, w_plus[:, dr])
                )
                w_plus = w_plus.at[:, da].set(
                    jnp.where(constraints.lock_w_plus[:, dr] > 0.5, 0.0, w_plus[:, da])
                )

        k_seq_tilde = jax.nn.sigmoid(raw.raw_k_seq) * topo.M_seq_upper
        node_alive = jnp.ones((topo.n_nodes,), dtype=jnp.float64)

    k_seq_upper = topo.k_seq_max * k_seq_tilde
    if constraints is not None:
        k_seq_upper = jnp.where(constraints.lock_k_seq > 0.5, constraints.val_k_seq, k_seq_upper)
        if fixed_masks is not None:
            k_seq_upper = k_seq_upper * fixed_masks.k_seq_mask
        k_seq_upper = k_seq_upper * topo.M_seq_upper
        k_seq_tilde = jnp.where(
            constraints.lock_k_seq > 0.5,
            jnp.clip(constraints.val_k_seq / max(topo.k_seq_max, 1e-12), 0.0, 1.0),
            k_seq_tilde,
        )
    k_seq_sym_tilde = k_seq_tilde + k_seq_tilde.T
    k_seq_mat = k_seq_upper + k_seq_upper.T

    return {
        "tau_min": tau_min,
        "alpha_0": alpha_0,
        "alpha_max": alpha_max,
        "log_k_plus": log_k_plus,
        "log_k_minus": log_k_minus,
        "n_plus": n_plus,
        "n_minus": n_minus,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "k_seq_tilde": k_seq_tilde,
        "k_seq_sym_tilde": k_seq_sym_tilde,
        "k_seq_mat": k_seq_mat,
        "node_alive": node_alive,
    }


def _softmin_sq_dist(
    vals: jnp.ndarray,
    table: jnp.ndarray,
    scales: jnp.ndarray,
    temp: jnp.ndarray,
) -> jnp.ndarray:
    """Smooth, strictly non-negative soft-minimum squared distance to discrete library parts."""
    diff = (vals[..., None, :] - table) / scales
    d2 = jnp.sum(diff ** 2, axis=-1)
    t_safe = jnp.maximum(temp, 1e-3)
    w = jax.nn.softmax(-d2 / t_safe, axis=-1)
    return jnp.sum(w * d2, axis=-1)


def _compute_part_snap_loss(
    topo: SupergraphTopology,
    p: Dict[str, jnp.ndarray],
    constraints: Optional[SupergraphConstraints],
    snap_temp: jnp.ndarray | float = 0.25,
) -> jnp.ndarray:
    """
    Pulls active controller nodes and edges toward real discrete rows of the user's
    library table (avoiding unreachable 'empty corners' of the min/max bounding box).
    """
    temp = jnp.asarray(snap_temp, dtype=jnp.float64)
    loss = jnp.asarray(0.0, dtype=jnp.float64)
    n_s = topo.n_sensors

    w_plus = p["w_plus"]
    w_minus = p["w_minus"]
    alive = p["node_alive"]

    # Soft node activity so idle nodes pruned away by GroupLasso aren't needlessly dragged
    if topo.n_nodes > 0:
        out_w_sq = (
            jnp.sum(w_plus[n_s:, :] ** 2, axis=1)
            + jnp.sum(w_minus[n_s:, :] ** 2, axis=1)
            + jnp.sum(p["k_seq_sym_tilde"] ** 2, axis=1)
        )
        node_act = alive * jnp.clip(jnp.sqrt(out_w_sq + 1e-8), 0.0, 1.0)
        if constraints is not None:
            node_all_locked = constraints.lock_tau * constraints.lock_alpha_0 * constraints.lock_alpha_max
        else:
            node_all_locked = jnp.zeros((topo.n_nodes,), dtype=jnp.float64)
        node_feats = jnp.stack(
            [
                jnp.log(jnp.maximum(p["tau_min"], 1e-8)),
                jnp.log(jnp.maximum(p["alpha_0"], 0.0) + 1e-3),
                jnp.log(jnp.maximum(p["alpha_max"], 1e-8)),
            ],
            axis=-1,
        )

        if topo.protein_indices and topo.node_part_table_prot is not None and topo.node_part_scales_prot is not None:
            idx_p = jnp.asarray(topo.protein_indices, dtype=jnp.int32)
            d_p = _softmin_sq_dist(node_feats[idx_p], topo.node_part_table_prot, topo.node_part_scales_prot, temp)
            loss = loss + jnp.sum(node_act[idx_p] * (1.0 - node_all_locked[idx_p]) * d_p)

        if topo.srna_indices and topo.node_part_table_srna is not None and topo.node_part_scales_srna is not None:
            idx_s = jnp.asarray(topo.srna_indices, dtype=jnp.int32)
            d_s = _softmin_sq_dist(node_feats[idx_s], topo.node_part_table_srna, topo.node_part_scales_srna, temp)
            loss = loss + jnp.sum(node_act[idx_s] * (1.0 - node_all_locked[idx_s]) * d_s)

    ep_locked = (
        (constraints.lock_log_k_plus * constraints.lock_n_plus)
        if constraints is not None
        else jnp.zeros_like(w_plus)
    )
    em_locked = (
        (constraints.lock_log_k_minus * constraints.lock_n_minus)
        if constraints is not None
        else jnp.zeros_like(w_minus)
    )

    def _edge_group_snap(rows: jnp.ndarray, table: jnp.ndarray, scales: jnp.ndarray) -> jnp.ndarray:
        vp = jnp.stack([p["log_k_plus"][rows, :], p["n_plus"][rows, :]], axis=-1)
        vm = jnp.stack([p["log_k_minus"][rows, :], p["n_minus"][rows, :]], axis=-1)
        dp = _softmin_sq_dist(vp, table, scales, temp)
        dm = _softmin_sq_dist(vm, table, scales, temp)
        return jnp.sum(w_plus[rows, :] * (1.0 - ep_locked[rows, :]) * dp) + jnp.sum(
            w_minus[rows, :] * (1.0 - em_locked[rows, :]) * dm
        )

    if topo.protein_indices and topo.iface_table_prot is not None and topo.iface_scales_prot is not None:
        prot_rows = jnp.asarray([n_s + i for i in topo.protein_indices], dtype=jnp.int32)
        loss = loss + _edge_group_snap(prot_rows, topo.iface_table_prot, topo.iface_scales_prot)

    if topo.srna_indices and topo.iface_table_srna is not None and topo.iface_scales_srna is not None:
        srna_rows = jnp.asarray([n_s + i for i in topo.srna_indices], dtype=jnp.int32)
        loss = loss + _edge_group_snap(srna_rows, topo.iface_table_srna, topo.iface_scales_srna)

    if n_s > 0 and topo.sensor_iface_table is not None and topo.sensor_iface_scales is not None:
        s_rows = jnp.arange(n_s, dtype=jnp.int32)
        loss = loss + _edge_group_snap(s_rows, topo.sensor_iface_table, topo.sensor_iface_scales)

    if topo.n_nodes > 0 and topo.seq_k_table is not None and topo.seq_k_scale is not None:
        ks_locked = constraints.lock_k_seq if constraints is not None else jnp.zeros_like(p["k_seq_tilde"])
        log_ks = jnp.log(jnp.maximum(p["k_seq_tilde"] * topo.k_seq_max, 1e-12))[..., None]
        d_ks = _softmin_sq_dist(log_ks, topo.seq_k_table[:, None], topo.seq_k_scale, temp)
        loss = loss + jnp.sum(p["k_seq_tilde"] * (1.0 - ks_locked) * d_ks)

    return loss


def _compute_ctrl_rhs_and_actuators(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    p: Dict[str, jnp.ndarray],
    x_plant: jnp.ndarray,
    c_nodes: jnp.ndarray,
    phi_tx: jnp.ndarray,
    phi_tl: jnp.ndarray,
    mu_h: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    n_n = topo.n_nodes
    n_a = topo.n_actuators
    src_vals = jnp.concatenate([x_plant[topo.sensor_species_idx], c_nodes], axis=0)
    log_src = jnp.log(jnp.maximum(src_vals, 0.0) + 1e-8)[:, None]

    # Log-sigmoid Hill: exact match to (x/K)^n/(1+(x/K)^n), zero overflow / NaN at x=0
    z_plus = jnp.clip(p["n_plus"] * (log_src - p["log_k_plus"]), -50.0, 50.0)
    z_minus = jnp.clip(p["n_minus"] * (log_src - p["log_k_minus"]), -50.0, 50.0)
    h_plus = jax.nn.sigmoid(z_plus)
    h_minus = jax.nn.sigmoid(-z_minus)

    if n_a > 0:
        g_act = 1.0 - p["w_plus"][:, n_n:] * h_plus[:, n_n:]
        u_act = 1.0 - jnp.prod(g_act, axis=0)
    else:
        u_act = jnp.zeros((0,), dtype=jnp.float64)

    if n_n > 0:
        f_plus = 1.0 - p["w_plus"][:, :n_n] + p["w_plus"][:, :n_n] * h_plus[:, :n_n]
        f_minus = 1.0 - p["w_minus"][:, :n_n] + p["w_minus"][:, :n_n] * h_minus[:, :n_n]
        drives = jnp.prod(f_plus, axis=0) * jnp.prod(f_minus, axis=0)

        is_srna = topo.is_srna_mask
        syn_res = phi_tx * (is_srna + (1.0 - is_srna) * phi_tl)
        syn_h = (p["alpha_0"] + p["alpha_max"] * drives) * syn_res
        gamma_h = 60.0 * jnp.log(2.0) / p["tau_min"]
        srna_sum = jnp.sum(is_srna * p["node_alive"] * c_nodes)
        rnase_sat = 1.0 + srna_sum / jnp.maximum(plant.k_rnase_saturation, 1e-6)
        deg_factor = is_srna * (gamma_h / rnase_sat + mu_h) + (1.0 - is_srna) * (gamma_h + mu_h)
        seq_h = c_nodes * (p["k_seq_mat"] @ c_nodes)
        dc_h = syn_h - deg_factor * c_nodes - seq_h
    else:
        dc_h = jnp.zeros((0,), dtype=jnp.float64)

    return dc_h, u_act


def _warmstart_ctrl_x0(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    p: Dict[str, jnp.ndarray],
    n_iter: int = 12,
) -> jnp.ndarray:
    """Damped fixed-point pre-equilibration of controller nodes at plant.x0."""
    n_n = topo.n_nodes
    if n_n == 0:
        return jnp.zeros((0,), dtype=jnp.float64)

    x0_p = jnp.maximum(plant.x0, 0.0)
    is_srna = topo.is_srna_mask
    alive = p["node_alive"]
    w_tx_eff = topo.w_tx_ctrl * alive
    w_tl_eff = topo.w_tl_ctrl * alive
    gamma_h = 60.0 * jnp.log(2.0) / p["tau_min"]
    c_cap = float(topo.c_clip_max)

    def body(_k: int, c_cur: jnp.ndarray) -> jnp.ndarray:
        c_pos = jnp.maximum(c_cur, 0.0)
        phi_tx, phi_tl, mu_h = plant.compute_host_bus(x0_p, c_pos, w_tx_eff, w_tl_eff)
        src_vals = jnp.concatenate([x0_p[topo.sensor_species_idx], c_pos], axis=0)
        log_src = jnp.log(src_vals + 1e-8)[:, None]
        h_plus = jax.nn.sigmoid(jnp.clip(p["n_plus"][:, :n_n] * (log_src - p["log_k_plus"][:, :n_n]), -50.0, 50.0))
        h_minus = jax.nn.sigmoid(jnp.clip(-p["n_minus"][:, :n_n] * (log_src - p["log_k_minus"][:, :n_n]), -50.0, 50.0))
        drives = jnp.prod(1.0 - p["w_plus"][:, :n_n] + p["w_plus"][:, :n_n] * h_plus, axis=0) * jnp.prod(
            1.0 - p["w_minus"][:, :n_n] + p["w_minus"][:, :n_n] * h_minus, axis=0
        )
        syn_res = phi_tx * (is_srna + (1.0 - is_srna) * phi_tl)
        syn_h = (p["alpha_0"] + p["alpha_max"] * drives) * syn_res
        rnase_sat = 1.0 + jnp.sum(is_srna * alive * c_pos) / jnp.maximum(plant.k_rnase_saturation, 1e-6)
        deg_eff = (
            is_srna * (gamma_h / rnase_sat + mu_h)
            + (1.0 - is_srna) * (gamma_h + mu_h)
            + (p["k_seq_mat"] @ c_pos)
        )
        c_next = jnp.clip(syn_h / jnp.maximum(deg_eff, 1e-6), 0.0, c_cap)
        return 0.5 * c_pos + 0.5 * c_next

    return jax.lax.fori_loop(0, n_iter, body, jnp.zeros((n_n,), dtype=jnp.float64))


def simulate_supergraph_ode(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    t_grid_min: jnp.ndarray,
    dtmax: float,
    srna_temp: jnp.ndarray | float = 1.0,
    fixed_masks: Optional[FixedTopologyMasks] = None,
    constraints: Optional[SupergraphConstraints] = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 4096,
    warmstart_x0: bool = True,
) -> Dict[str, Any]:
    """Differentiable closed-loop ODE solve using Diffrax Kvaerno5."""
    p = unpack_params(topo, raw, srna_temp=srna_temp, fixed_masks=fixed_masks, constraints=constraints)
    w_tx_eff = topo.w_tx_ctrl * p["node_alive"]
    w_tl_eff = topo.w_tl_ctrl * p["node_alive"]
    n_sp = plant.n_species
    n_rxn = plant.n_reactions

    c0 = _warmstart_ctrl_x0(plant, topo, p) if warmstart_x0 else jnp.zeros((topo.n_nodes,), dtype=jnp.float64)
    y0 = jnp.concatenate([plant.x0, c0], axis=0)

    def rhs(t: jnp.ndarray, y: jnp.ndarray, _args: Any) -> jnp.ndarray:
        y_pos = jnp.maximum(y, 0.0)
        x_p = y_pos[:n_sp]
        c_n = y_pos[n_sp:]

        phi_tx, phi_tl, mu_h = plant.compute_host_bus(x_p, c_n, w_tx_eff, w_tl_eff)
        dc_h, u_act = _compute_ctrl_rhs_and_actuators(plant, topo, p, x_p, c_n, phi_tx, phi_tl, mu_h)

        rates_h = plant.eval_rxn_rates_per_h(t, x_p, phi_tx, phi_tl, mu_h)
        act_mult = jnp.ones((n_rxn,), dtype=jnp.float64)
        rep_mult = jnp.ones((n_rxn,), dtype=jnp.float64)
        for ai, act in enumerate(topo.actuators):
            if act["mode"] == "activate":
                act_mult = act_mult.at[act["rxn_idx"]].add(topo.activate_gain * u_act[ai])
            elif act["mode"] == "repress":
                rep_mult = rep_mult.at[act["rxn_idx"]].multiply(jnp.clip(1.0 - u_act[ai], 0.0, 1.0))

        dx_h = plant.stoich_t @ (rates_h * act_mult * rep_mult)
        for ai, act in enumerate(topo.actuators):
            if act["mode"] == "srna_degrade":
                sp_i = act["sp_idx"]
                dx_h = dx_h.at[sp_i].add(-topo.srna_deg_rate * u_act[ai] * x_p[sp_i])

        return DT_MIN_TO_H * jnp.concatenate([dx_h, dc_h], axis=0)

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Kvaerno5(),
        t0=t_grid_min[0],
        t1=t_grid_min[-1],
        dt0=min(0.25, dtmax),
        y0=y0,
        saveat=diffrax.SaveAt(ts=t_grid_min),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax),
        max_steps=max_steps,
        throw=False,
    )

    ok = (sol.result == diffrax.RESULTS.successful) & jnp.all(jnp.isfinite(sol.ys))
    # Double-where sanitizer prevents NaN gradients when a trajectory hits instability/max_steps
    safe_ys = jnp.where(jnp.isfinite(sol.ys), jnp.clip(sol.ys, 0.0, 1e6), 0.0)
    x_traj = safe_ys[:, :n_sp]
    c_traj = safe_ys[:, n_sp:] * p["node_alive"]
    phi_tx, phi_tl, mu_h = plant.compute_host_bus(x_traj, c_traj, w_tx_eff, w_tl_eff)
    return {
        "x_traj": x_traj,
        "c_traj": c_traj,
        "phi_tx": phi_tx,
        "phi_tl": phi_tl,
        "mu_h": mu_h,
        "ok": ok,
        "params": p,
    }


def compute_supergraph_loss(
    plant: CompiledPlant,
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    t_grid_min: jnp.ndarray,
    track_refs: Dict[str, jnp.ndarray],
    ref_scales: Dict[str, jnp.ndarray],
    dtmax: float,
    lambda_burden: jnp.ndarray | float,
    lambda_node: jnp.ndarray | float = 0.0,
    lambda_sparse: jnp.ndarray | float = 0.0,
    lambda_safety: jnp.ndarray | float = 2.0,
    lambda_mutex: jnp.ndarray | float = 0.25,
    reg_ramp: jnp.ndarray | float = 1.0,
    srna_temp: jnp.ndarray | float = 1.0,
    fixed_masks: Optional[FixedTopologyMasks] = None,
    constraints: Optional[SupergraphConstraints] = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 4096,
    lambda_part_snap: jnp.ndarray | float = 0.0,
    part_snap_temp: jnp.ndarray | float = 0.25,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """
    Smooth ODE loss aligned with lib/metrics.py (NO corridor deadzone):
      L = tracking_mse_norm + lambda_burden * mean(1 - Phi_TL) + lambda_safety * safety_loss
          + reg_ramp * (lambda_sparse * L1_edges + lambda_node * GroupLasso_nodes
                        + lambda_mutex * mutex + lambda_part_snap * softmin_library_dist)
    """
    sim = simulate_supergraph_ode(
        plant=plant,
        topo=topo,
        raw=raw,
        t_grid_min=t_grid_min,
        dtmax=dtmax,
        srna_temp=srna_temp,
        fixed_masks=fixed_masks,
        constraints=constraints,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
    )
    obs = plant.eval_observables_traj(t_grid_min, sim["x_traj"], sim["phi_tx"], sim["phi_tl"], sim["mu_h"])

    loss_track = jnp.asarray(0.0, dtype=jnp.float64)
    for name in plant.target_names:
        w = plant.target_weights[name]
        err = (obs[name] - track_refs[name]) / ref_scales[name]
        loss_track = loss_track + w * jnp.mean(err ** 2)

    loss_burden = jnp.mean(1.0 - sim["phi_tl"])

    loss_safety = jnp.asarray(0.0, dtype=jnp.float64)
    for sp_idx, ceil_val in plant.safety_ceilings:
        exc = jnp.maximum(0.0, (sim["x_traj"][:, sp_idx] - ceil_val) / max(ceil_val, 1.0))
        loss_safety = loss_safety + jnp.mean(exc ** 2)
    if plant.min_free_ribosomes > 0.0:
        rib_exc = jnp.maximum(0.0, (plant.min_free_ribosomes - sim["phi_tl"]) / plant.min_free_ribosomes)
        loss_safety = loss_safety + jnp.mean(rib_exc ** 2)

    p = sim["params"]
    w_plus = p["w_plus"]
    w_minus = p["w_minus"]
    k_seq_tilde = p["k_seq_tilde"]

    if fixed_masks is None:
        if constraints is not None:
            free_wp = w_plus * (1.0 - constraints.lock_w_plus)
            free_wm = w_minus * (1.0 - constraints.lock_w_minus)
            free_ks = k_seq_tilde * (1.0 - constraints.lock_seq_topo)
            loss_l1 = jnp.sum(free_wp) + jnp.sum(free_wm) + jnp.sum(free_ks)
        else:
            loss_l1 = jnp.sum(w_plus) + jnp.sum(w_minus) + jnp.sum(k_seq_tilde)
        if topo.n_nodes > 0:
            n_s = topo.n_sensors
            out_w_sq = (
                jnp.sum(w_plus[n_s:, :] ** 2, axis=1)
                + jnp.sum(w_minus[n_s:, :] ** 2, axis=1)
                + jnp.sum(p["k_seq_sym_tilde"] ** 2, axis=1)
            )
            node_pen = jnp.sqrt(out_w_sq + 1e-8)
            if constraints is not None:
                node_pen = node_pen * (1.0 - constraints.lock_node_topo)
            loss_node = jnp.sum(node_pen)
        else:
            loss_node = jnp.asarray(0.0, dtype=jnp.float64)

        loss_mutex = jnp.sum(w_plus * w_minus)
        for ia, ir in topo.masks.dual_act_pairs:
            loss_mutex = loss_mutex + jnp.sum(
                w_plus[:, topo.n_nodes + ia] * w_plus[:, topo.n_nodes + ir]
            )
        reg = reg_ramp * (
            lambda_sparse * loss_l1 + lambda_node * loss_node + lambda_mutex * loss_mutex
        )
    else:
        loss_l1 = jnp.asarray(0.0, dtype=jnp.float64)
        loss_node = jnp.asarray(0.0, dtype=jnp.float64)
        loss_mutex = jnp.asarray(0.0, dtype=jnp.float64)
        reg = jnp.asarray(0.0, dtype=jnp.float64)

    if isinstance(lambda_part_snap, (int, float)) and float(lambda_part_snap) == 0.0:
        loss_part_snap = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        loss_part_snap = _compute_part_snap_loss(topo, p, constraints=constraints, snap_temp=part_snap_temp)
        reg = reg + reg_ramp * lambda_part_snap * loss_part_snap

    raw_total = loss_track + lambda_burden * loss_burden + lambda_safety * loss_safety + reg
    total = jnp.where(sim["ok"], raw_total, 1e3)
    aux = {
        "total": total,
        "loss_track": jnp.where(sim["ok"], loss_track, 1e3),
        "loss_burden": jnp.where(sim["ok"], loss_burden, 1.0),
        "loss_safety": jnp.where(sim["ok"], loss_safety, 1e2),
        "loss_l1": loss_l1,
        "loss_node": loss_node,
        "loss_mutex": loss_mutex,
        "loss_part_snap": loss_part_snap,
        "ok": sim["ok"],
    }
    return total, aux


# =============================================================================
# 5. PRUNE, REACHABILITY (WITH SEQUESTRATION BRIDGES) & ISOMORPHISM HASH
# =============================================================================

def _filter_reachable_circuit(
    sensors: Sequence[str],
    nodes_keep: List[Dict[str, Any]],
    edges_keep: List[Dict[str, Any]],
    seq_keep: List[Dict[str, Any]],
    direct_sensor_actuation: bool,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]]:
    act_targets = {e["target"] for e in edges_keep if e["target"].startswith("act:")}
    if not act_targets:
        return None

    # 1. Backward BFS from act:*; treat sequestration symmetrically so antithetic partners survive
    rev_adj: Dict[str, List[str]] = {}
    for e in edges_keep:
        rev_adj.setdefault(e["target"], []).append(e["source"])
    for sq in seq_keep:
        a, b = sq["node_a"], sq["node_b"]
        rev_adj.setdefault(a, []).append(b)
        rev_adj.setdefault(b, []).append(a)

    visited_back = set(act_targets)
    q: deque[str] = deque(act_targets)
    while q:
        cur = q.popleft()
        for prev in rev_adj.get(cur, []):
            if prev not in visited_back:
                visited_back.add(prev)
                q.append(prev)

    alive_ids = {nd["id"] for nd in nodes_keep if nd["id"] in visited_back}
    if not direct_sensor_actuation and len(alive_ids) == 0:
        return None

    nodes_out = [nd for nd in nodes_keep if nd["id"] in alive_ids]
    valid_ep = set(sensors) | alive_ids | act_targets
    edges_out = [e for e in edges_keep if e["source"] in valid_ep and e["target"] in valid_ep]
    seq_out = [sq for sq in seq_keep if sq["node_a"] in alive_ids and sq["node_b"] in alive_ids]

    if not any(e["target"].startswith("act:") for e in edges_out):
        return None

    # 2. Forward BFS from sensors (allowing sequestration bridges for antithetic feedback)
    fwd_adj: Dict[str, List[str]] = {}
    for e in edges_out:
        fwd_adj.setdefault(e["source"], []).append(e["target"])
    for sq in seq_out:
        a, b = sq["node_a"], sq["node_b"]
        fwd_adj.setdefault(a, []).append(b)
        fwd_adj.setdefault(b, []).append(a)

    visited_fwd = set(sensors)
    fq: deque[str] = deque(sensors)
    while fq:
        cur = fq.popleft()
        for nxt in fwd_adj.get(cur, []):
            if nxt not in visited_fwd:
                visited_fwd.add(nxt)
                fq.append(nxt)

    if not any(ep.startswith("act:") for ep in visited_fwd):
        return None

    return nodes_out, edges_out, seq_out


def _binary_masks_from_discrete(
    topo: SupergraphTopology,
    node_ids_alive: Set[str],
    edges: Sequence[Dict[str, Any]],
    sequestration: Sequence[Dict[str, Any]],
) -> FixedTopologyMasks:
    src_idx = {s: i for i, s in enumerate(topo.masks.sources)}
    dst_idx = {d: i for i, d in enumerate(topo.masks.targets)}
    node_idx = {n.id: i for i, n in enumerate(topo.nodes)}

    wp = np.zeros((topo.n_src, topo.n_dst), dtype=np.float64)
    wm = np.zeros((topo.n_src, topo.n_dst), dtype=np.float64)
    ks = np.zeros((topo.n_nodes, topo.n_nodes), dtype=np.float64)

    for e in edges:
        si = src_idx[e["source"]]
        di = dst_idx[e["target"]]
        if e["mode"] == "activate":
            wp[si, di] = 1.0
        else:
            wm[si, di] = 1.0

    for sq in sequestration:
        i, j = node_idx[sq["node_a"]], node_idx[sq["node_b"]]
        if i > j:
            i, j = j, i
        if sq["node_a"] in node_ids_alive and sq["node_b"] in node_ids_alive:
            ks[i, j] = 1.0

    alive = np.array(
        [1.0 if nd.id in node_ids_alive else 0.0 for nd in topo.nodes],
        dtype=np.float64,
    )

    return FixedTopologyMasks(
        w_plus=jnp.asarray(wp, dtype=jnp.float64),
        w_minus=jnp.asarray(wm, dtype=jnp.float64),
        k_seq_mask=jnp.asarray(ks, dtype=jnp.float64),
        node_alive=jnp.asarray(alive, dtype=jnp.float64),
    )


def prune_supergraph(
    topo: SupergraphTopology,
    raw: RawSupergraphParams,
    prune_threshold: float,
    direct_sensor_actuation: bool,
    seq_threshold: float = 0.03,
    drop_node_id: Optional[str] = None,
    fixed_masks_override: Optional[FixedTopologyMasks] = None,
    constraints: Optional[SupergraphConstraints] = None,
    seed_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Dict[str, Any], FixedTopologyMasks]]:
    """
    Prunes a relaxed supergraph to a valid discrete ControllerCircuit dict
    (preserving layer_id, locked node IDs, and part_id/lock metadata) and its
    corresponding padded FixedTopologyMasks for Refit.
    """
    p = unpack_params(
        topo, raw, srna_temp=0.25, fixed_masks=fixed_masks_override, constraints=constraints
    )
    wp = np.asarray(p["w_plus"]).copy()
    wm = np.asarray(p["w_minus"]).copy()
    kp = np.exp(np.asarray(p["log_k_plus"]))
    km = np.exp(np.asarray(p["log_k_minus"]))
    np_arr = np.asarray(p["n_plus"])
    nm_arr = np.asarray(p["n_minus"])
    k_seq_t = np.asarray(p["k_seq_tilde"]).copy()
    k_seq_abs = np.asarray(p["k_seq_mat"]).copy()
    tau = np.asarray(p["tau_min"])
    a0 = np.asarray(p["alpha_0"])
    am = np.asarray(p["alpha_max"])
    w_tx = np.asarray(topo.w_tx_ctrl)
    w_tl = np.asarray(topo.w_tl_ctrl)

    # Zero out node being tested in Leave-One-Node-Out ablation
    if drop_node_id is not None:
        for ni, nd in enumerate(topo.nodes):
            if nd.id == drop_node_id:
                wp[topo.n_sensors + ni, :] = 0.0
                wm[topo.n_sensors + ni, :] = 0.0
                wp[:, ni] = 0.0
                wm[:, ni] = 0.0
                k_seq_t[ni, :] = 0.0
                k_seq_t[:, ni] = 0.0

    # 0. Enforce mandatory scaffold locks before conflict resolution
    l_wp = np.asarray(constraints.lock_w_plus) if constraints is not None else None
    l_wm = np.asarray(constraints.lock_w_minus) if constraints is not None else None
    l_ks = np.asarray(constraints.lock_seq_topo) if constraints is not None else None
    l_nd = np.asarray(constraints.lock_node_topo) if constraints is not None else None
    if constraints is not None and fixed_masks_override is None:
        wp = np.where(l_wp > 0.5, 1.0, np.where(l_wm > 0.5, 0.0, wp))
        wm = np.where(l_wm > 0.5, 1.0, np.where(l_wp > 0.5, 0.0, wm))
        k_seq_t = np.where(l_ks > 0.5, np.maximum(k_seq_t, max(seq_threshold, 0.5)), k_seq_t)

    # 1. Resolve +/- sign conflict per (src, dst) pair
    for si in range(topo.n_src):
        for di in range(topo.n_dst):
            if wp[si, di] >= prune_threshold and wm[si, di] >= prune_threshold:
                if wp[si, di] >= wm[si, di]:
                    wm[si, di] = 0.0
                else:
                    wp[si, di] = 0.0

    # 2. Enforce sRNA out-degree <= 1 strictly (argmax, respecting locked outgoing edge)
    for ni in topo.srna_indices:
        s_idx = topo.n_sensors + ni
        if l_wp is not None and (np.sum(l_wp[s_idx]) + np.sum(l_wm[s_idx])) > 0.5:
            wp[s_idx, :] = l_wp[s_idx]
            wm[s_idx, :] = l_wm[s_idx]
            continue
        combined = np.concatenate([wp[s_idx], wm[s_idx]])
        best_i = int(np.argmax(combined))
        best_v = float(combined[best_i])
        wp[s_idx, :] = 0.0
        wm[s_idx, :] = 0.0
        if best_v >= prune_threshold:
            if best_i < topo.n_dst:
                wp[s_idx, best_i] = best_v
            else:
                wm[s_idx, best_i - topo.n_dst] = best_v

    # 3. Prevent dual-actuation (same source both activating and repressing same reaction)
    for ia, ir in topo.masks.dual_act_pairs:
        da = topo.n_nodes + ia
        dr = topo.n_nodes + ir
        for si in range(topo.n_src):
            if wp[si, da] >= prune_threshold and wp[si, dr] >= prune_threshold:
                if wp[si, da] >= wp[si, dr]:
                    wp[si, dr] = 0.0
                else:
                    wp[si, da] = 0.0

    # 4. Collect thresholded elements
    nodes_cand = [
        {
            "id": nd.id,
            "family": nd.family,
            "layer_id": int(nd.layer_id),
            "tau_min": float(tau[i]),
            "alpha_0": float(a0[i]),
            "alpha_max": float(am[i]),
            "w_tx": float(w_tx[i]),
            "w_tl": float(w_tl[i]),
        }
        for i, nd in enumerate(topo.nodes)
        if nd.id != drop_node_id
    ]

    edges_cand: List[Dict[str, Any]] = []
    for si, src_name in enumerate(topo.masks.sources):
        for di, dst_name in enumerate(topo.masks.targets):
            if wp[si, di] >= prune_threshold:
                edges_cand.append(
                    {
                        "source": src_name,
                        "target": dst_name,
                        "mode": "activate",
                        "k_half": float(kp[si, di]),
                        "hill_n": float(np_arr[si, di]),
                    }
                )
            elif wm[si, di] >= prune_threshold:
                edges_cand.append(
                    {
                        "source": src_name,
                        "target": dst_name,
                        "mode": "repress",
                        "k_half": float(km[si, di]),
                        "hill_n": float(nm_arr[si, di]),
                    }
                )

    seq_cand: List[Dict[str, Any]] = []
    for i in range(topo.n_nodes):
        for j in range(i + 1, topo.n_nodes):
            if k_seq_t[i, j] >= seq_threshold:
                seq_cand.append(
                    {
                        "node_a": topo.nodes[i].id,
                        "node_b": topo.nodes[j].id,
                        "k_seq": float(k_seq_abs[i, j]),
                    }
                )

    filtered = _filter_reachable_circuit(
        sensors=topo.sensors,
        nodes_keep=nodes_cand,
        edges_keep=edges_cand,
        seq_keep=seq_cand,
        direct_sensor_actuation=direct_sensor_actuation,
    )
    if filtered is None:
        return None
    nodes_alive, edges_alive, seq_alive = filtered
    alive_ids = {nd["id"] for nd in nodes_alive}

    # Verify all mandatory scaffold elements survived reachability filtering
    if constraints is not None:
        for ni, nd_cfg in enumerate(topo.nodes):
            if l_nd[ni] > 0.5 and nd_cfg.id not in alive_ids:
                return None
        edge_set = {(e["source"], e["target"], e["mode"]) for e in edges_alive}
        for si, s_name in enumerate(topo.masks.sources):
            for di, d_name in enumerate(topo.masks.targets):
                if l_wp[si, di] > 0.5 and (s_name, d_name, "activate") not in edge_set:
                    return None
                if l_wm[si, di] > 0.5 and (s_name, d_name, "repress") not in edge_set:
                    return None
        seq_set = {tuple(sorted((s["node_a"], s["node_b"]))) for s in seq_alive}
        for i in range(topo.n_nodes):
            for j in range(i + 1, topo.n_nodes):
                if l_ks[i, j] > 0.5:
                    pair = tuple(sorted((topo.nodes[i].id, topo.nodes[j].id)))
                    if pair not in seq_set:
                        return None

    fixed_masks = _binary_masks_from_discrete(topo, alive_ids, edges_alive, seq_alive)

    # Preserve locked/seed node IDs; re-index free surviving nodes cleanly to non-colliding Ck
    preserve_ids = set(seed_meta.get("preserve_ids", ())) if seed_meta else set()
    remap: Dict[str, str] = {}
    used_out = set(nid for nid in preserve_ids if nid in alive_ids)
    for nd in nodes_alive:
        oid = nd["id"]
        if oid in preserve_ids:
            remap[oid] = oid
    free_k = 0
    for nd in nodes_alive:
        oid = nd["id"]
        if oid in remap:
            continue
        while f"C{free_k}" in used_out:
            free_k += 1
        remap[oid] = f"C{free_k}"
        used_out.add(f"C{free_k}")
        free_k += 1

    meta_nodes = (seed_meta or {}).get("nodes", {})
    meta_edges = (seed_meta or {}).get("edges", {})
    meta_seqs = (seed_meta or {}).get("sequestration", {})

    exp_nodes: List[Dict[str, Any]] = []
    for nd in nodes_alive:
        oid = nd["id"]
        item = {**nd, "id": remap[oid]}
        if oid in meta_nodes:
            item.update(meta_nodes[oid])
        exp_nodes.append(item)

    exp_edges: List[Dict[str, Any]] = []
    for e in edges_alive:
        key = (e["source"], e["target"], e["mode"])
        item = {
            **e,
            "source": remap.get(e["source"], e["source"]),
            "target": remap.get(e["target"], e["target"]),
        }
        if key in meta_edges:
            item.update(meta_edges[key])
        exp_edges.append(item)

    exp_seq: List[Dict[str, Any]] = []
    for s in seq_alive:
        key = tuple(sorted((s["node_a"], s["node_b"])))
        item = {"node_a": remap[s["node_a"]], "node_b": remap[s["node_b"]], "k_seq": s["k_seq"]}
        if key in meta_seqs:
            item.update(meta_seqs[key])
        exp_seq.append(item)

    circuit_dict = {"nodes": exp_nodes, "edges": exp_edges, "sequestration": exp_seq}
    return circuit_dict, fixed_masks


def canonical_topology_hash(circuit_dict: Dict[str, Any]) -> str:
    """Isomorphism-invariant SHA-256 hash over node permutations within each (family, layer_id)."""
    nodes = circuit_dict.get("nodes") or []
    edges = circuit_dict.get("edges") or []
    seqs = circuit_dict.get("sequestration") or []

    groups: Dict[Tuple[str, int], List[str]] = {}
    for nd in nodes:
        key = (str(nd["family"]), int(nd.get("layer_id", 0)))
        groups.setdefault(key, []).append(str(nd["id"]))
    group_keys = sorted(groups.keys())

    if len(nodes) <= 5:
        perm_lists = [list(itertools.permutations(groups[k])) for k in group_keys]
        combos = itertools.product(*perm_lists)
    else:
        combos = [tuple(tuple(groups[k]) for k in group_keys)]

    best_repr: Optional[str] = None
    for combo in combos:
        mapping: Dict[str, str] = {}
        c_idx = 0
        for grp_perm in combo:
            for orig_id in grp_perm:
                mapping[orig_id] = f"N{c_idx}"
                c_idx += 1
        norm_nodes = sorted(
            (mapping[nd["id"]], nd["family"], int(nd.get("layer_id", 0))) for nd in nodes
        )
        norm_edges = sorted(
            (
                mapping.get(e["source"], e["source"]),
                mapping.get(e["target"], e["target"]),
                e["mode"],
            )
            for e in edges
        )
        norm_seq = sorted(
            tuple(sorted((mapping[s["node_a"]], mapping[s["node_b"]]))) for s in seqs
        )
        rep = json.dumps({"n": norm_nodes, "e": norm_edges, "s": norm_seq}, sort_keys=True)
        if best_repr is None or rep < best_repr:
            best_repr = rep

    return hashlib.sha256((best_repr or "").encode("utf-8")).hexdigest()[:16]
