"""
TRISMEGISTUS — Shared Biological Parts Library & Cognate-Aware Part Matcher.

Supports:
- Base + user overlay library merging by `part_id` (--extra-parts / extra_parts_lib),
  or full replacement of the base library (`replace_base=True` / `base_path=None`).
- Dynamic derivation of all biophysical optimization bounds (`LibraryBounds` and
  `EdgeParamBounds`) strictly from the filtered user parts library — with zero
  hardcoded part names or iGEM-specific limits.
- Optional user-library extensions:
  * `modes` / `role` on `protein_parts` (e.g., ["repress"], ["activate"]).
  * `sensor_interfaces` (optional per-sensor promoter bounds & matching).
  * `sequestration_parts` (optional stoichiometric pair rates; explicit [] disables).
- Declarative TF-promoter cognate pairing (`tf_family` <-> `cognate_tf`) with
  `pairing_mode` in {"prefer", "strict", "off"} and graceful [FALLBACK] reporting.
- Explicit user `pin_parts` and `exclude_parts` constraints.
- Full backward compatibility with Stage 4 (`build_supergraph_log_k_bounds`).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


VALID_PAIRING_MODES = ("prefer", "strict", "off")
VALID_REG_MODES = ("activate", "repress")

_LIST_KEYS = (
    "srna_parts",
    "protein_parts",
    "tf_promoter_interfaces",
    "srna_target_interfaces",
    "regulatory_interfaces",
    "sensor_interfaces",
    "sequestration_parts",
)


# =============================================================================
# 1. DATA STRUCTURES FOR LIBRARY-DERIVED OPTIMIZATION BOUNDS
# =============================================================================

@dataclass(frozen=True)
class LibraryBounds:
    """
    All biophysical parameter bounds derived strictly from a filtered user library.
    Consumed by Stage 3 (`lib/supergraph.py` and `train_supergraph.py`).
    """
    library_version: str
    available_families: Tuple[str, ...]
    family_bounds: Dict[str, Dict[str, Tuple[float, float]]]
    family_host_load: Dict[str, Tuple[float, float]]
    family_host_load_bounds: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]
    family_allowed_modes: Dict[str, Tuple[str, ...]]
    interface_k_bounds: Dict[str, Tuple[float, float]]
    interface_n_bounds: Dict[str, Tuple[float, float]]
    sensor_k_bounds_by_name: Dict[str, Tuple[float, float]]
    sensor_n_bounds_by_name: Dict[str, Tuple[float, float]]
    has_sensor_interfaces: bool
    sequestration_allowed: bool
    k_seq_bounds: Optional[Tuple[float, float]]
    # Compact numeric tables for optional soft-attraction toward real parts:
    #   node_part_tables[fam]:  (N_parts, 5) -> [tau_min, alpha_0, alpha_max, w_tx, w_tl]
    #   iface_part_tables[fam]: (N_ifaces, 2) -> [k_half, hill_n]
    node_part_tables: Dict[str, np.ndarray]
    iface_part_tables: Dict[str, np.ndarray]
    sensor_iface_tables_by_name: Dict[str, np.ndarray]
    tf_k_bounds: Dict[str, Tuple[float, float]]
    tf_n_bounds: Dict[str, Tuple[float, float]]
    tf_iface_tables: Dict[str, np.ndarray]
    pairing_mode: str = "prefer"
    excluded_parts: Tuple[str, ...] = ()
    has_library: bool = True

    def supports_family(self, family: str) -> bool:
        return family in self.available_families

    def supports_mode(self, family: str, mode: str) -> bool:
        return mode in self.family_allowed_modes.get(family, ())

    def max_node_steady_state(self, family: str, mu_max: float = 0.0) -> float:
        bounds = self.family_bounds.get(family)
        if not bounds:
            return 2000.0
        tau_hi = max(bounds["tau_min"][1], 1e-3)
        a_hi = max(bounds["alpha_0"][1] + bounds["alpha_max"][1], 1.0)
        gamma_min = 60.0 * math.log(2.0) / tau_hi
        return float(a_hi / max(gamma_min + float(mu_max), 1e-3))


@dataclass(frozen=True)
class EdgeParamBounds:
    """Per-edge (n_src, n_dst) log(K_1/2) and Hill n bounds for both signs."""
    log_k_lo_plus: np.ndarray
    log_k_hi_plus: np.ndarray
    log_k_lo_minus: np.ndarray
    log_k_hi_minus: np.ndarray
    hill_n_lo_plus: np.ndarray
    hill_n_hi_plus: np.ndarray
    hill_n_lo_minus: np.ndarray
    hill_n_hi_minus: np.ndarray
    has_k_bound_plus: np.ndarray
    has_k_bound_minus: np.ndarray
    has_n_bound_plus: np.ndarray
    has_n_bound_minus: np.ndarray


# =============================================================================
# 2. VALIDATION, NORMALIZATION & LIBRARY LOADING
# =============================================================================

def _validate_positive_float(val: Any, field_name: str, part_id: str) -> float:
    if val is None:
        raise ValueError(f"Part '{part_id}' is missing required positive field '{field_name}'.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(
            f"Part '{part_id}' field '{field_name}' must be finite and > 0, got {val!r}."
        )
    return fval


def _validate_nonneg_float(val: Any, field_name: str, part_id: str, default: float = 0.0) -> float:
    if val is None:
        return float(default)
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(
            f"Part '{part_id}' field '{field_name}' must be finite and >= 0, got {val!r}."
        )
    return fval


def _parse_sequestration_bounds(part: Dict[str, Any]) -> Tuple[float, float]:
    pid = str(part.get("part_id", "<unnamed_seq>"))
    if part.get("k_seq_min") is not None or part.get("k_seq_max") is not None:
        lo = _validate_nonneg_float(part.get("k_seq_min", part.get("k_seq")), "k_seq_min", pid, 0.0)
        hi = _validate_nonneg_float(part.get("k_seq_max", part.get("k_seq")), "k_seq_max", pid, lo)
        if lo > hi:
            raise ValueError(f"Sequestration part '{pid}' has k_seq_min ({lo}) > k_seq_max ({hi}).")
        return lo, hi
    if part.get("k_seq") is not None:
        v = _validate_nonneg_float(part["k_seq"], "k_seq", pid)
        return v, v
    raise ValueError(
        f"Sequestration part '{pid}' must specify 'k_seq' or 'k_seq_min'/'k_seq_max'."
    )


def get_part_modes(part: Dict[str, Any], family: str) -> Tuple[str, ...]:
    """
    Returns biophysically allowed regulatory modes for a node part.
      - sRNA parts are always ('repress',) (actuator 'srna_degrade' uses M_plus port).
      - Protein parts default to ('activate', 'repress') unless 'modes' or 'role' is set.
    """
    if family == "srna":
        return ("repress",)

    pid = str(part.get("part_id", "<unnamed_part>"))
    raw_modes = part.get("modes")
    if raw_modes is not None:
        if isinstance(raw_modes, str):
            raw_list = [raw_modes]
        else:
            raw_list = [str(m) for m in raw_modes]
        modes = tuple(dict.fromkeys(m.strip().lower() for m in raw_list if m.strip()))
        invalid = [m for m in modes if m not in VALID_REG_MODES]
        if not modes or invalid:
            raise ValueError(
                f"Part '{pid}' has invalid modes={raw_modes!r}. Expected subset of {VALID_REG_MODES}."
            )
        return modes

    raw_role = part.get("role")
    if raw_role is not None:
        role = str(raw_role).strip().lower()
        if role in ("activator", "activate"):
            return ("activate",)
        if role in ("repressor", "repress"):
            return ("repress",)
        if role in ("dual", "regulator", "both", "any"):
            return ("activate", "repress")
        raise ValueError(
            f"Part '{pid}' has unsupported role={raw_role!r}. "
            "Use 'activator', 'repressor', 'dual', or explicit 'modes'."
        )

    return ("activate", "repress")


def _load_structured_file(path: Path) -> Dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(raw_text) or {}
    else:
        data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Parts library file '{path}' must contain a JSON/YAML object at top level.")
    return data


def _merge_part_lists(
    base_items: List[Dict[str, Any]],
    overlay_items: List[Dict[str, Any]],
    key: str = "part_id",
) -> List[Dict[str, Any]]:
    """Merges two part lists by `key`; overlay entries override matching base entries."""
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    for item in base_items:
        pid = str(item[key])
        merged[pid] = copy.deepcopy(item)
        order.append(pid)

    for item in overlay_items:
        pid = str(item[key])
        if pid in merged:
            updated = copy.deepcopy(merged[pid])
            updated.update(copy.deepcopy(item))
            merged[pid] = updated
        else:
            merged[pid] = copy.deepcopy(item)
            order.append(pid)

    return [merged[pid] for pid in order]


def load_parts_library(
    base_path: Optional[Union[str, Path]] = None,
    extra_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    replace_base: bool = False,
) -> Dict[str, Any]:
    """
    Loads a biological parts library from base JSON/YAML and optional overlay file(s).

    When `replace_base=True` (or `base_path is None`), the base file is ignored and
    only `extra_paths` are loaded — ensuring the optimizer is strictly restricted to
    the user-supplied library.
    """
    if isinstance(extra_paths, (str, Path)):
        overlays = [Path(extra_paths)]
    elif extra_paths:
        overlays = [Path(p) for p in extra_paths if p]
    else:
        overlays = []

    use_base = (base_path is not None) and (not replace_base)
    if not use_base and not overlays:
        raise ValueError("Provide a base parts library path or at least one file in extra_paths.")

    lib: Dict[str, Any] = _load_structured_file(Path(base_path)) if use_base else {}
    if replace_base and overlays:
        lib["library_mode"] = "replace"

    versions: List[str] = []
    if lib.get("library_version"):
        versions.append(str(lib["library_version"]))

    for ov_path in overlays:
        ov_data = _load_structured_file(ov_path)
        if ov_data.get("library_version"):
            ver = str(ov_data["library_version"])
            if ver not in versions:
                versions.append(ver)
        elif not use_base:
            versions.append(ov_path.stem)

        if "description" in ov_data and not lib.get("description"):
            lib["description"] = ov_data["description"]

        for k in _LIST_KEYS:
            if k not in ov_data or ov_data[k] is None:
                continue
            ov_list = list(ov_data[k])
            if ov_list:
                lib[k] = _merge_part_lists(lib.get(k) or [], ov_list, key="part_id")
            elif k not in lib:
                # Preserve explicit empty list (e.g. `"sequestration_parts": []`).
                lib[k] = []

        if ov_data.get("data_sources"):
            lib["data_sources"] = _merge_part_lists(
                lib.get("data_sources") or [], ov_data["data_sources"], key="name"
            )

    if versions:
        lib["library_version"] = "+".join(versions)

    return lib


# =============================================================================
# 3. CATALOG & LOOKUP
# =============================================================================

class PartsCatalog:
    """Indexed view of a biological parts library for fast lookup and filtering."""

    def __init__(
        self,
        parts_lib: Dict[str, Any],
        exclude_parts: Optional[Iterable[str]] = None,
    ):
        self.raw = parts_lib
        self.excluded = {str(p) for p in (exclude_parts or [])}

        self.srna_parts: List[Dict[str, Any]] = [
            p for p in (parts_lib.get("srna_parts") or [])
            if str(p["part_id"]) not in self.excluded
        ]
        self.protein_parts: List[Dict[str, Any]] = [
            p for p in (parts_lib.get("protein_parts") or [])
            if str(p["part_id"]) not in self.excluded
        ]
        fallback_ifaces = [
            p for p in (parts_lib.get("regulatory_interfaces") or [])
            if str(p["part_id"]) not in self.excluded
        ]

        raw_tf = parts_lib.get("tf_promoter_interfaces")
        if raw_tf is None:
            self.tf_interfaces: List[Dict[str, Any]] = list(fallback_ifaces)
        else:
            self.tf_interfaces = [
                p for p in raw_tf if str(p["part_id"]) not in self.excluded
            ]

        raw_srna_if = parts_lib.get("srna_target_interfaces")
        if raw_srna_if is None:
            self.srna_interfaces: List[Dict[str, Any]] = list(fallback_ifaces)
        else:
            self.srna_interfaces = [
                p for p in raw_srna_if if str(p["part_id"]) not in self.excluded
            ]

        raw_sensor_if = parts_lib.get("sensor_interfaces")
        self.sensor_interfaces: List[Dict[str, Any]] = [
            p for p in (raw_sensor_if or []) if str(p["part_id"]) not in self.excluded
        ]
        self.has_sensor_interfaces: bool = bool(self.sensor_interfaces)

        self.has_sequestration_section: bool = (
            "sequestration_parts" in parts_lib and parts_lib["sequestration_parts"] is not None
        )
        self.sequestration_parts: List[Dict[str, Any]] = [
            p for p in (parts_lib.get("sequestration_parts") or [])
            if str(p["part_id"]) not in self.excluded
        ]

        # Full index (including excluded parts so explicitly pinned/locked IDs still resolve)
        self._node_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for p in (parts_lib.get("srna_parts") or []):
            self._node_by_id[str(p["part_id"])] = ("srna", p)
        for p in (parts_lib.get("protein_parts") or []):
            self._node_by_id[str(p["part_id"])] = ("protein", p)

        self._iface_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for p in (parts_lib.get("regulatory_interfaces") or []):
            self._iface_by_id[str(p["part_id"])] = ("generic", p)
        for p in (parts_lib.get("sensor_interfaces") or []):
            self._iface_by_id[str(p["part_id"])] = ("sensor", p)
        for p in (parts_lib.get("tf_promoter_interfaces") or []):
            self._iface_by_id[str(p["part_id"])] = ("tf", p)
        for p in (parts_lib.get("srna_target_interfaces") or []):
            self._iface_by_id[str(p["part_id"])] = ("srna", p)

        self._seq_by_id: Dict[str, Dict[str, Any]] = {
            str(p["part_id"]): p for p in (parts_lib.get("sequestration_parts") or [])
        }

    def get_node_part(self, part_id: str) -> Tuple[str, Dict[str, Any]]:
        pid = str(part_id)
        if pid not in self._node_by_id:
            raise KeyError(f"Node part_id '{pid}' not found in parts library.")
        return self._node_by_id[pid]

    def get_interface_part(self, part_id: str) -> Tuple[str, Dict[str, Any]]:
        pid = str(part_id)
        if pid not in self._iface_by_id:
            raise KeyError(f"Regulatory interface part_id '{pid}' not found in parts library.")
        return self._iface_by_id[pid]

    def get_sequestration_part(self, part_id: str) -> Dict[str, Any]:
        pid = str(part_id)
        if pid not in self._seq_by_id:
            raise KeyError(f"Sequestration part_id '{pid}' not found in parts library.")
        return self._seq_by_id[pid]

    def get_sensor_interfaces(self, sensor_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Filters `sensor_interfaces` optionally scoped by `sensor` or `sensors` field."""
        if not self.sensor_interfaces:
            return []
        if not sensor_name:
            return list(self.sensor_interfaces)
        s_low = sensor_name.strip().lower()
        out: List[Dict[str, Any]] = []
        for iface in self.sensor_interfaces:
            raw_s = iface.get("sensors")
            if raw_s is None:
                raw_s = iface.get("sensor")
            if not raw_s:
                out.append(iface)
                continue
            s_list = [raw_s] if isinstance(raw_s, str) else [str(x) for x in raw_s]
            low_set = {x.strip().lower() for x in s_list}
            if "*" in low_set or s_low in low_set:
                out.append(iface)
        return out

    def resolve_controller_spec(self, controller_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fills missing biophysical parameters in a user-provided controller spec
        from `part_id` entries, preserving explicit numeric overrides and `lock` tags.
        """
        resolved = copy.deepcopy(controller_dict)

        for nd in resolved.get("nodes", []):
            pid = nd.get("part_id")
            if pid:
                part_family, part = self.get_node_part(pid)
                if not nd.get("family"):
                    nd["family"] = part_family
                if nd["family"] != part_family:
                    raise ValueError(
                        f"Node '{nd.get('id')}' has family='{nd['family']}', "
                        f"but part_id '{pid}' belongs to family='{part_family}'."
                    )
                if nd.get("tau_min") is None:
                    nd["tau_min"] = _validate_positive_float(part.get("tau_min"), "tau_min", pid)
                if nd.get("alpha_max") is None:
                    nd["alpha_max"] = _validate_positive_float(part.get("alpha_max"), "alpha_max", pid)
                for field in ("alpha_0", "w_tx", "w_tl"):
                    if nd.get(field) is None:
                        nd[field] = _validate_nonneg_float(part.get(field), field, pid, 0.0)
                if nd.get("tf_family") is None and part.get("tf_family") is not None:
                    nd["tf_family"] = part["tf_family"]

        for ed in resolved.get("edges", []):
            pid = ed.get("part_id")
            if pid:
                _, iface = self.get_interface_part(pid)
                if ed.get("k_half") is None:
                    ed["k_half"] = _validate_positive_float(iface.get("k_half"), "k_half", pid)
                if ed.get("hill_n") is None:
                    ed["hill_n"] = _validate_positive_float(iface.get("hill_n"), "hill_n", pid)

        for sq in resolved.get("sequestration", []) or []:
            pid = sq.get("part_id")
            if pid and sq.get("k_seq") is None:
                lo, hi = _parse_sequestration_bounds(self.get_sequestration_part(pid))
                sq["k_seq"] = float(0.5 * (lo + hi))

        return resolved


# =============================================================================
# 4. PART MATCHER, BOUNDS DERIVATION & QUANTIZATION
# =============================================================================

def _intersect_bounds(
    lib_bounds: Tuple[float, float],
    spec_bounds: Optional[Tuple[float, float]],
    label: str,
) -> Tuple[float, float]:
    if spec_bounds is None:
        return lib_bounds
    lo = max(float(lib_bounds[0]), float(spec_bounds[0]))
    hi = min(float(lib_bounds[1]), float(spec_bounds[1]))
    if lo > hi:
        raise ValueError(
            f"Library {label} range {lib_bounds} does not intersect spec bounds {tuple(spec_bounds)}."
        )
    return (lo, hi)


class PartMatcher:
    """
    Quantizes continuous controller nodes, regulatory edges, and optional
    sequestration pairs onto characterized bio-parts, and derives exact
    optimization bounds directly from the filtered user library.
    """

    def __init__(
        self,
        parts_lib: Dict[str, Any],
        pairing_mode: str = "prefer",
        pin_parts: Optional[Dict[str, str]] = None,
        exclude_parts: Optional[Iterable[str]] = None,
        non_cognate_penalty: float = 0.85,
    ):
        if pairing_mode == "free":
            pairing_mode = "off"
        if pairing_mode not in VALID_PAIRING_MODES:
            raise ValueError(
                f"Invalid pairing_mode '{pairing_mode}'. Expected one of {VALID_PAIRING_MODES}."
            )
        self.catalog = PartsCatalog(parts_lib, exclude_parts=exclude_parts)
        self.pairing_mode = pairing_mode
        self.pin_parts: Dict[str, str] = {str(k): str(v) for k, v in (pin_parts or {}).items()}
        self.non_cognate_penalty = float(non_cognate_penalty)

    @staticmethod
    def _is_cognate(src_tf_family: Optional[str], iface: Dict[str, Any]) -> Tuple[bool, bool]:
        """
        Returns (is_compatible, is_exact_cognate).
        Missing/empty `cognate_tf` or wildcard '*' counts as compatible generic template.
        """
        cognate_raw = iface.get("cognate_tf")
        if not cognate_raw:
            return True, False
        cognate_list = [cognate_raw] if isinstance(cognate_raw, str) else [str(c) for c in cognate_raw]
        lowered = {c.strip().lower() for c in cognate_list}
        if "*" in lowered:
            return True, False
        if not src_tf_family:
            return True, False
        if src_tf_family.strip().lower() in lowered:
            return True, True
        return False, False

    def _lookup_edge_pin(self, edge_dict: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """
        Returns (explicit_pin, inline_part_id).
        Checks pin_parts for full edge label, 'src->dst', and (safely) target
        without colliding with node pins on controller node IDs.
        """
        src = str(edge_dict["source"])
        dst = str(edge_dict["target"])
        mode = str(edge_dict["mode"])
        edge_label = f"{src} --({mode})--> {dst}"

        explicit_pin: Optional[str] = None
        for key in (edge_label, f"{src}->{dst}"):
            if key in self.pin_parts:
                explicit_pin = str(self.pin_parts[key])
                break
        if explicit_pin is None and dst in self.pin_parts:
            cand_pin = str(self.pin_parts[dst])
            if dst.startswith("act:") or cand_pin in self.catalog._iface_by_id:
                explicit_pin = cand_pin

        inline_raw = edge_dict.get("part_id")
        inline_id = str(inline_raw) if inline_raw else None
        return explicit_pin, inline_id

    def _is_edge_pinned(self, edge_dict: Dict[str, Any]) -> bool:
        explicit_pin, inline_id = self._lookup_edge_pin(edge_dict)
        return bool(explicit_pin or inline_id)

    def _resolve_iface_pool(
        self,
        src_family: str,
        src_tf_family: Optional[str] = None,
        use_cognate_if_strict: bool = True,
        include_sensors: bool = False,
        sensor_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if src_family == "sensor":
            if self.catalog.has_sensor_interfaces:
                return self.catalog.get_sensor_interfaces(sensor_name)
            if not include_sensors:
                return []
            return self.catalog.tf_interfaces or self.catalog.srna_interfaces

        pool = self.catalog.srna_interfaces if src_family == "srna" else self.catalog.tf_interfaces
        if not pool:
            return []

        if (
            use_cognate_if_strict
            and src_family == "protein"
            and self.pairing_mode == "strict"
            and src_tf_family
        ):
            strict_pool = [ifc for ifc in pool if self._is_cognate(src_tf_family, ifc)[0]]
            if strict_pool:
                return strict_pool
            return []
        return list(pool)

    def get_edge_k_half_bounds(
        self,
        src_family: str,
        src_tf_family: Optional[str] = None,
        use_cognate_if_strict: bool = True,
        include_sensors: bool = False,
        sensor_name: Optional[str] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns realizable (k_min, k_max) for an edge whose source has family in
        {'protein', 'srna', 'sensor'}. Sensor edges stay unbounded unless
        `sensor_interfaces` exist in the user library or `include_sensors=True`.
        """
        pool = self._resolve_iface_pool(
            src_family=src_family,
            src_tf_family=src_tf_family,
            use_cognate_if_strict=use_cognate_if_strict,
            include_sensors=include_sensors,
            sensor_name=sensor_name,
        )
        ks = [
            _validate_positive_float(ifc.get("k_half"), "k_half", str(ifc.get("part_id", "<iface>")))
            for ifc in pool
            if ifc.get("k_half") is not None
        ]
        return (min(ks), max(ks)) if ks else (None, None)

    def get_edge_hill_n_bounds(
        self,
        src_family: str,
        src_tf_family: Optional[str] = None,
        use_cognate_if_strict: bool = True,
        include_sensors: bool = False,
        sensor_name: Optional[str] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Returns realizable (hill_n_min, hill_n_max) for an edge source."""
        pool = self._resolve_iface_pool(
            src_family=src_family,
            src_tf_family=src_tf_family,
            use_cognate_if_strict=use_cognate_if_strict,
            include_sensors=include_sensors,
            sensor_name=sensor_name,
        )
        ns = [
            _validate_positive_float(ifc.get("hill_n"), "hill_n", str(ifc.get("part_id", "<iface>")))
            for ifc in pool
            if ifc.get("hill_n") is not None
        ]
        return (min(ns), max(ns)) if ns else (None, None)

    def get_node_part_bounds(
        self,
        family: str,
        pinned_part_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns exact parameter intervals for a node family or a pinned `part_id`."""
        if pinned_part_id:
            part_fam, part = self.catalog.get_node_part(pinned_part_id)
            if part_fam != family:
                raise ValueError(
                    f"Pinned part '{pinned_part_id}' ({part_fam}) does not match family '{family}'."
                )
            tau = _validate_positive_float(part.get("tau_min"), "tau_min", pinned_part_id)
            a0 = _validate_nonneg_float(part.get("alpha_0"), "alpha_0", pinned_part_id, 0.0)
            am = _validate_positive_float(part.get("alpha_max"), "alpha_max", pinned_part_id)
            w_tx = _validate_nonneg_float(part.get("w_tx"), "w_tx", pinned_part_id, 0.0)
            w_tl = _validate_nonneg_float(part.get("w_tl"), "w_tl", pinned_part_id, 0.0)
            return {
                "tau_min": (tau, tau),
                "alpha_0": (a0, a0),
                "alpha_max": (am, am),
                "w_tx": w_tx,
                "w_tl": w_tl,
                "tf_family": part.get("tf_family"),
                "modes": get_part_modes(part, family),
            }

        pool = self.catalog.srna_parts if family == "srna" else self.catalog.protein_parts
        if not pool:
            raise ValueError(f"Filtered library contains no parts for family '{family}'.")
        taus = [_validate_positive_float(p.get("tau_min"), "tau_min", str(p["part_id"])) for p in pool]
        a0s = [_validate_nonneg_float(p.get("alpha_0"), "alpha_0", str(p["part_id"]), 0.0) for p in pool]
        ams = [_validate_positive_float(p.get("alpha_max"), "alpha_max", str(p["part_id"])) for p in pool]
        w_txs = [_validate_nonneg_float(p.get("w_tx"), "w_tx", str(p["part_id"]), 0.0) for p in pool]
        w_tls = [_validate_nonneg_float(p.get("w_tl"), "w_tl", str(p["part_id"]), 0.0) for p in pool]
        modes: List[str] = []
        for p in pool:
            for m in get_part_modes(p, family):
                if m not in modes:
                    modes.append(m)
        return {
            "tau_min": (min(taus), max(taus)),
            "alpha_0": (min(a0s), max(a0s)),
            "alpha_max": (min(ams), max(ams)),
            "w_tx": float(np.median(w_txs)),
            "w_tl": float(np.median(w_tls)),
            "modes": tuple(modes),
        }

    def derive_library_bounds(
        self,
        spec_hill_n_bounds: Optional[Tuple[float, float]] = None,
        sensor_names: Optional[Sequence[str]] = None,
        allow_empty_nodes: bool = False,
        intersect_spec_hill_n: bool = True,
    ) -> LibraryBounds:
        """
        Builds a `LibraryBounds` snapshot strictly reflecting the filtered user library,
        `pairing_mode`, and `exclude_parts`.
        """
        eff_spec_n = tuple(float(x) for x in spec_hill_n_bounds) if spec_hill_n_bounds is not None else None

        # Precompute interface pools and tables
        iface_k_bounds: Dict[str, Tuple[float, float]] = {}
        iface_n_bounds: Dict[str, Tuple[float, float]] = {}
        iface_tables: Dict[str, np.ndarray] = {}

        for fam, pool in (
            ("protein", self.catalog.tf_interfaces),
            ("srna", self.catalog.srna_interfaces),
        ):
            if not pool:
                continue
            rows = [
                (
                    _validate_positive_float(ifc.get("k_half"), "k_half", str(ifc["part_id"])),
                    _validate_positive_float(ifc.get("hill_n"), "hill_n", str(ifc["part_id"])),
                )
                for ifc in pool
            ]
            arr = np.asarray(rows, dtype=np.float64)
            iface_k_bounds[fam] = (float(np.min(arr[:, 0])), float(np.max(arr[:, 0])))
            n_rng = (float(np.min(arr[:, 1])), float(np.max(arr[:, 1])))
            if intersect_spec_hill_n and eff_spec_n is not None:
                n_rng = _intersect_bounds(n_rng, eff_spec_n, f"{fam} hill_n")
            iface_n_bounds[fam] = n_rng
            iface_tables[fam] = arr

        # Cognate TF promoter subsets (used in strict pairing and bounds tightening)
        tf_k_bounds: Dict[str, Tuple[float, float]] = {}
        tf_n_bounds: Dict[str, Tuple[float, float]] = {}
        tf_iface_tables: Dict[str, np.ndarray] = {}
        seen_tfs: Dict[str, str] = {}
        for p in self.catalog.protein_parts:
            tf = p.get("tf_family")
            if tf:
                seen_tfs[str(tf).strip().lower()] = str(tf).strip()
        for tf_low, tf_orig in seen_tfs.items():
            compat_pool = [
                ifc for ifc in self.catalog.tf_interfaces if self._is_cognate(tf_orig, ifc)[0]
            ]
            if not compat_pool:
                continue
            rows = [
                (
                    _validate_positive_float(ifc.get("k_half"), "k_half", str(ifc["part_id"])),
                    _validate_positive_float(ifc.get("hill_n"), "hill_n", str(ifc["part_id"])),
                )
                for ifc in compat_pool
            ]
            arr = np.asarray(rows, dtype=np.float64)
            tf_k_bounds[tf_low] = (float(np.min(arr[:, 0])), float(np.max(arr[:, 0])))
            n_rng = (float(np.min(arr[:, 1])), float(np.max(arr[:, 1])))
            if intersect_spec_hill_n and eff_spec_n is not None:
                try:
                    n_rng = _intersect_bounds(n_rng, eff_spec_n, f"tf:{tf_orig} hill_n")
                except ValueError:
                    # Keep the TF's true library hill_n range if one subset misses spec_n;
                    # global family range is already validated above.
                    pass
            tf_n_bounds[tf_low] = n_rng
            tf_iface_tables[tf_low] = arr

        # Node families (a family is only usable if both node parts AND interfaces exist)
        family_bounds: Dict[str, Dict[str, Tuple[float, float]]] = {}
        family_host_load: Dict[str, Tuple[float, float]] = {}
        family_host_load_bounds: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
        family_allowed_modes: Dict[str, Tuple[str, ...]] = {}
        node_tables: Dict[str, np.ndarray] = {}
        available: List[str] = []

        for fam, raw_pool in (
            ("protein", self.catalog.protein_parts),
            ("srna", self.catalog.srna_parts),
        ):
            if not raw_pool or fam not in iface_k_bounds:
                continue

            if fam == "protein" and self.pairing_mode == "strict":
                usable_pool = [
                    p for p in raw_pool
                    if (not p.get("tf_family")) or (str(p["tf_family"]).strip().lower() in tf_k_bounds)
                ]
                if not usable_pool:
                    raise ValueError(
                        "Strict pairing failed: no protein_parts have a compatible cognate "
                        "promoter in tf_promoter_interfaces."
                    )
            else:
                usable_pool = list(raw_pool)

            rows_n = [
                (
                    _validate_positive_float(p.get("tau_min"), "tau_min", str(p["part_id"])),
                    _validate_nonneg_float(p.get("alpha_0"), "alpha_0", str(p["part_id"]), 0.0),
                    _validate_positive_float(p.get("alpha_max"), "alpha_max", str(p["part_id"])),
                    _validate_nonneg_float(p.get("w_tx"), "w_tx", str(p["part_id"]), 0.0),
                    _validate_nonneg_float(p.get("w_tl"), "w_tl", str(p["part_id"]), 0.0),
                )
                for p in usable_pool
            ]
            arr_n = np.asarray(rows_n, dtype=np.float64)
            node_tables[fam] = arr_n
            family_bounds[fam] = {
                "tau_min": (float(np.min(arr_n[:, 0])), float(np.max(arr_n[:, 0]))),
                "alpha_0": (float(np.min(arr_n[:, 1])), float(np.max(arr_n[:, 1]))),
                "alpha_max": (float(np.min(arr_n[:, 2])), float(np.max(arr_n[:, 2]))),
            }
            family_host_load[fam] = (float(np.median(arr_n[:, 3])), float(np.median(arr_n[:, 4])))
            family_host_load_bounds[fam] = (
                (float(np.min(arr_n[:, 3])), float(np.max(arr_n[:, 3]))),
                (float(np.min(arr_n[:, 4])), float(np.max(arr_n[:, 4]))),
            )
            modes: List[str] = []
            for p in usable_pool:
                for m in get_part_modes(p, fam):
                    if m not in modes:
                        modes.append(m)
            family_allowed_modes[fam] = tuple(modes)
            available.append(fam)

        if not available and not allow_empty_nodes:
            raise ValueError(
                "Filtered parts library has no usable (node + interface) family "
                "(check srna_parts/protein_parts, interface lists, and exclude_parts)."
            )

        # Optional sensor interfaces
        sensor_k_by_name: Dict[str, Tuple[float, float]] = {}
        sensor_n_by_name: Dict[str, Tuple[float, float]] = {}
        sensor_tables_by_name: Dict[str, np.ndarray] = {}
        if self.catalog.has_sensor_interfaces:
            all_s_rows = [
                (
                    _validate_positive_float(ifc.get("k_half"), "k_half", str(ifc["part_id"])),
                    _validate_positive_float(ifc.get("hill_n"), "hill_n", str(ifc["part_id"])),
                )
                for ifc in self.catalog.sensor_interfaces
            ]
            s_arr = np.asarray(all_s_rows, dtype=np.float64)
            iface_k_bounds["sensor"] = (float(np.min(s_arr[:, 0])), float(np.max(s_arr[:, 0])))
            sn_rng = (float(np.min(s_arr[:, 1])), float(np.max(s_arr[:, 1])))
            if intersect_spec_hill_n and eff_spec_n is not None:
                sn_rng = _intersect_bounds(sn_rng, eff_spec_n, "sensor hill_n")
            iface_n_bounds["sensor"] = sn_rng
            iface_tables["sensor"] = s_arr

            for s_name in (sensor_names or ()):
                sp = self.catalog.get_sensor_interfaces(s_name)
                if not sp:
                    continue
                sr = np.asarray(
                    [
                        (
                            _validate_positive_float(ifc.get("k_half"), "k_half", str(ifc["part_id"])),
                            _validate_positive_float(ifc.get("hill_n"), "hill_n", str(ifc["part_id"])),
                        )
                        for ifc in sp
                    ],
                    dtype=np.float64,
                )
                sensor_k_by_name[s_name] = (float(np.min(sr[:, 0])), float(np.max(sr[:, 0])))
                sn_i = (float(np.min(sr[:, 1])), float(np.max(sr[:, 1])))
                if intersect_spec_hill_n and eff_spec_n is not None:
                    sn_i = _intersect_bounds(sn_i, eff_spec_n, f"sensor:{s_name} hill_n")
                sensor_n_by_name[s_name] = sn_i
                sensor_tables_by_name[s_name] = sr

        # Optional sequestration section:
        #   key absent => keep caller default (sequestration_allowed=True, k_seq_bounds=None)
        #   key present & [] => disable sequestration explicitly
        #   key present & non-empty => restrict k_seq to library range
        if self.catalog.has_sequestration_section:
            if not self.catalog.sequestration_parts:
                seq_allowed = False
                k_seq_bounds: Optional[Tuple[float, float]] = (0.0, 0.0)
            else:
                seq_rngs = [_parse_sequestration_bounds(p) for p in self.catalog.sequestration_parts]
                seq_allowed = True
                k_seq_bounds = (
                    min(r[0] for r in seq_rngs),
                    max(r[1] for r in seq_rngs),
                )
        else:
            seq_allowed = True
            k_seq_bounds = None

        return LibraryBounds(
            library_version=str(self.catalog.raw.get("library_version", "custom")),
            available_families=tuple(available),
            family_bounds=family_bounds,
            family_host_load=family_host_load,
            family_host_load_bounds=family_host_load_bounds,
            family_allowed_modes=family_allowed_modes,
            interface_k_bounds=iface_k_bounds,
            interface_n_bounds=iface_n_bounds,
            sensor_k_bounds_by_name=sensor_k_by_name,
            sensor_n_bounds_by_name=sensor_n_by_name,
            has_sensor_interfaces=self.catalog.has_sensor_interfaces,
            sequestration_allowed=seq_allowed,
            k_seq_bounds=k_seq_bounds,
            node_part_tables=node_tables,
            iface_part_tables=iface_tables,
            sensor_iface_tables_by_name=sensor_tables_by_name,
            tf_k_bounds=tf_k_bounds,
            tf_n_bounds=tf_n_bounds,
            tf_iface_tables=tf_iface_tables,
            pairing_mode=self.pairing_mode,
            excluded_parts=tuple(sorted(self.catalog.excluded)),
            has_library=True,
        )

    def edge_k_half_penalty(
        self,
        k_half: float,
        src_family: str,
        src_tf_family: Optional[str] = None,
        k_low_weight: float = 1.0,
        k_high_weight: float = 0.0,
        log_margin: float = 0.0,
        include_sensors: bool = False,
        sensor_name: Optional[str] = None,
    ) -> float:
        """Smooth quadratic log-hinge penalty when k_half falls outside library bounds."""
        k_min, k_max = self.get_edge_k_half_bounds(
            src_family=src_family,
            src_tf_family=src_tf_family,
            include_sensors=include_sensors,
            sensor_name=sensor_name,
        )
        k_val = max(float(k_half), 1e-3)
        pen = 0.0
        if k_min is not None and k_low_weight > 0.0:
            k_lo = max(k_min * math.exp(-float(log_margin)), 1e-3)
            if k_val < k_lo:
                pen += float(k_low_weight) * (math.log(k_lo / k_val) ** 2)
        if k_max is not None and k_high_weight > 0.0:
            k_hi = k_max * math.exp(float(log_margin))
            if k_val > k_hi:
                pen += float(k_high_weight) * (math.log(k_val / k_hi) ** 2)
        return float(pen)

    def circuit_k_half_penalty(
        self,
        circuit_dict: Dict[str, Any],
        k_low_weight: float = 1.0,
        k_high_weight: float = 0.0,
        log_margin: float = 0.0,
        include_sensors: bool = False,
    ) -> float:
        """Total k_half log-barrier penalty over all unlocked, unpinned edges."""
        node_fam = {nd["id"]: nd.get("family", "protein") for nd in circuit_dict.get("nodes", [])}
        node_tf = {nd["id"]: nd.get("tf_family") for nd in circuit_dict.get("nodes", [])}
        total = 0.0
        for ed in circuit_dict.get("edges", []):
            if ed.get("lock") == "all" or self._is_edge_pinned(ed):
                continue
            src = str(ed["source"])
            src_fam = node_fam.get(src, "sensor")
            total += self.edge_k_half_penalty(
                k_half=float(ed["k_half"]),
                src_family=src_fam,
                src_tf_family=node_tf.get(src),
                k_low_weight=k_low_weight,
                k_high_weight=k_high_weight,
                log_margin=log_margin,
                include_sensors=include_sensors,
                sensor_name=src if src_fam == "sensor" else None,
            )
        return float(total)

    def build_supergraph_log_k_bounds(
        self,
        topo: Any,
        fixed_masks: Any = None,
        constraints: Any = None,
        include_sensors: bool = False,
        log_margin: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Backward-compatible Stage 4 (LNA) & Stage 3 helper returning
        (log_k_lo, active_plus_mask, active_minus_mask) of shape (n_src, n_dst).
        """
        shape = (int(topo.n_src), int(topo.n_dst))
        n_s = int(getattr(topo, "n_sensors", shape[0] - int(topo.n_nodes)))
        log_k_lo = np.zeros(shape, dtype=np.float64)
        has_bound = np.zeros(shape, dtype=np.float64)

        sensors = list(getattr(topo, "sensors", []))
        for s_idx in range(shape[0]):
            if s_idx < n_s:
                src_fam, src_tf = "sensor", None
                s_name = sensors[s_idx] if s_idx < len(sensors) else None
            else:
                nd = topo.nodes[s_idx - n_s]
                src_fam = nd.family
                src_tf = getattr(nd, "tf_family", None)
                if not src_tf and getattr(nd, "id", None) in self.pin_parts:
                    try:
                        _, p_meta = self.catalog.get_node_part(self.pin_parts[nd.id])
                        src_tf = p_meta.get("tf_family")
                    except KeyError:
                        src_tf = None
                s_name = None

            k_min, _ = self.get_edge_k_half_bounds(
                src_family=src_fam,
                src_tf_family=src_tf,
                include_sensors=include_sensors,
                sensor_name=s_name,
            )
            if k_min is not None:
                log_k_lo[s_idx, :] = math.log(max(k_min * math.exp(-float(log_margin)), 1e-3))
                has_bound[s_idx, :] = 1.0

        if fixed_masks is not None:
            mask_p = np.asarray(fixed_masks.w_plus, dtype=np.float64) * has_bound
            mask_m = np.asarray(fixed_masks.w_minus, dtype=np.float64) * has_bound
        else:
            m_p = getattr(topo, "M_plus", None)
            if m_p is None and hasattr(topo, "masks"):
                m_p = getattr(topo.masks, "M_plus", None)
            m_m = getattr(topo, "M_minus", None)
            if m_m is None and hasattr(topo, "masks"):
                m_m = getattr(topo.masks, "M_minus", None)
            mask_p = (
                np.asarray(m_p, dtype=np.float64) if m_p is not None else np.ones(shape, dtype=np.float64)
            ) * has_bound
            mask_m = (
                np.asarray(m_m, dtype=np.float64) if m_m is not None else np.ones(shape, dtype=np.float64)
            ) * has_bound

        if constraints is not None:
            for attr in ("lock_log_k_plus", "lock_k_plus", "lock_kp", "lock_edge_plus"):
                if hasattr(constraints, attr):
                    mask_p = mask_p * (np.asarray(getattr(constraints, attr), dtype=np.float64) <= 0.5)
                    break
            for attr in ("lock_log_k_minus", "lock_k_minus", "lock_km", "lock_edge_minus"):
                if hasattr(constraints, attr):
                    mask_m = mask_m * (np.asarray(getattr(constraints, attr), dtype=np.float64) <= 0.5)
                    break

        if self.pin_parts and hasattr(topo, "masks"):
            sources = list(getattr(topo.masks, "sources", []))
            targets = list(getattr(topo.masks, "targets", []))
            if len(sources) == shape[0] and len(targets) == shape[1]:
                for si, s_name in enumerate(sources):
                    for di, d_name in enumerate(targets):
                        if mask_p[si, di] > 0.5 and self._lookup_edge_pin(
                            {"source": s_name, "target": d_name, "mode": "activate"}
                        )[0]:
                            mask_p[si, di] = 0.0
                        if mask_m[si, di] > 0.5 and self._lookup_edge_pin(
                            {"source": s_name, "target": d_name, "mode": "repress"}
                        )[0]:
                            mask_m[si, di] = 0.0

        return log_k_lo, mask_p, mask_m

    def build_supergraph_edge_bounds(
        self,
        sources: Sequence[str],
        targets: Sequence[str],
        sensors: Sequence[str],
        nodes: Sequence[Any],
        sensor_scales: Optional[Dict[str, float]] = None,
        spec_hill_n_bounds: Optional[Tuple[float, float]] = None,
        include_sensors: bool = False,
        m_plus: Optional[np.ndarray] = None,
        m_minus: Optional[np.ndarray] = None,
    ) -> EdgeParamBounds:
        """
        Builds per-edge (n_src, n_dst) bounds for both `log(k_half)` and `hill_n`,
        respecting user library families, cognate TF subsets in strict mode,
        optional `sensor_interfaces`, and explicit `pin_parts` overrides.
        """
        n_src = len(sources)
        n_dst = len(targets)
        n_s = len(sensors)
        eff_spec_n = tuple(float(x) for x in spec_hill_n_bounds) if spec_hill_n_bounds is not None else None
        fallback_n = eff_spec_n if eff_spec_n is not None else (1.0, 4.0)

        lk_lo_p = np.zeros((n_src, n_dst), dtype=np.float64)
        lk_hi_p = np.zeros((n_src, n_dst), dtype=np.float64)
        lk_lo_m = np.zeros((n_src, n_dst), dtype=np.float64)
        lk_hi_m = np.zeros((n_src, n_dst), dtype=np.float64)
        hn_lo_p = np.full((n_src, n_dst), fallback_n[0], dtype=np.float64)
        hn_hi_p = np.full((n_src, n_dst), fallback_n[1], dtype=np.float64)
        hn_lo_m = np.full((n_src, n_dst), fallback_n[0], dtype=np.float64)
        hn_hi_m = np.full((n_src, n_dst), fallback_n[1], dtype=np.float64)
        has_k_p = np.zeros((n_src, n_dst), dtype=np.float64)
        has_k_m = np.zeros((n_src, n_dst), dtype=np.float64)
        has_n_p = np.zeros((n_src, n_dst), dtype=np.float64)
        has_n_m = np.zeros((n_src, n_dst), dtype=np.float64)

        for si, s_name in enumerate(sources):
            if si < n_s:
                src_fam = "sensor"
                src_tf: Optional[str] = None
                kb = self.get_edge_k_half_bounds(
                    "sensor", include_sensors=include_sensors, sensor_name=s_name
                )
                if kb[0] is not None and kb[1] is not None:
                    base_lk = (math.log(max(kb[0], 1e-6)), math.log(max(kb[1], 1e-6)))
                    has_k = 1.0
                else:
                    sc = float((sensor_scales or {}).get(s_name, 100.0))
                    base_lk = (0.0, math.log(max(5.0 * sc, 50.0)))
                    has_k = 0.0

                nb = self.get_edge_hill_n_bounds(
                    "sensor", include_sensors=True, sensor_name=s_name
                )
                if nb[0] is not None and nb[1] is not None:
                    base_n = _intersect_bounds((nb[0], nb[1]), eff_spec_n, f"sensor:{s_name} hill_n")
                    has_n = 1.0
                else:
                    base_n = fallback_n
                    has_n = 0.0
            else:
                nd = nodes[si - n_s]
                src_fam = str(nd.family)
                src_tf = getattr(nd, "tf_family", None)
                nd_id = str(getattr(nd, "id", ""))
                if not src_tf and nd_id in self.pin_parts:
                    try:
                        _, p_meta = self.catalog.get_node_part(self.pin_parts[nd_id])
                        src_tf = p_meta.get("tf_family")
                    except KeyError:
                        src_tf = None

                kb = self.get_edge_k_half_bounds(src_fam, src_tf_family=src_tf)
                if kb[0] is not None and kb[1] is not None:
                    base_lk = (math.log(max(kb[0], 1e-6)), math.log(max(kb[1], 1e-6)))
                    has_k = 1.0
                else:
                    base_lk = (0.0, math.log(1200.0 if src_fam == "srna" else 600.0))
                    has_k = 0.0

                nb = self.get_edge_hill_n_bounds(src_fam, src_tf_family=src_tf)
                if nb[0] is not None and nb[1] is not None:
                    base_n = _intersect_bounds((nb[0], nb[1]), eff_spec_n, f"{src_fam} hill_n")
                    has_n = 1.0
                else:
                    base_n = fallback_n
                    has_n = 0.0

            lk_lo_p[si, :] = base_lk[0]
            lk_hi_p[si, :] = base_lk[1]
            lk_lo_m[si, :] = base_lk[0]
            lk_hi_m[si, :] = base_lk[1]
            hn_lo_p[si, :] = base_n[0]
            hn_hi_p[si, :] = base_n[1]
            hn_lo_m[si, :] = base_n[0]
            hn_hi_m[si, :] = base_n[1]
            has_k_p[si, :] = has_k
            has_k_m[si, :] = has_k
            has_n_p[si, :] = has_n
            has_n_m[si, :] = has_n

            if self.pin_parts:
                for di, d_name in enumerate(targets):
                    allow_p = True if m_plus is None else bool(m_plus[si, di] > 0.5)
                    allow_m = True if m_minus is None else bool(m_minus[si, di] > 0.5)
                    if allow_p:
                        pin_p, _ = self._lookup_edge_pin(
                            {"source": s_name, "target": d_name, "mode": "activate"}
                        )
                        if pin_p:
                            _, iface = self.catalog.get_interface_part(pin_p)
                            kv = math.log(max(_validate_positive_float(iface["k_half"], "k_half", pin_p), 1e-6))
                            nv = _validate_positive_float(iface["hill_n"], "hill_n", pin_p)
                            lk_lo_p[si, di] = lk_hi_p[si, di] = kv
                            hn_lo_p[si, di] = hn_hi_p[si, di] = nv
                            has_k_p[si, di] = has_n_p[si, di] = 1.0
                    if allow_m:
                        pin_m, _ = self._lookup_edge_pin(
                            {"source": s_name, "target": d_name, "mode": "repress"}
                        )
                        if pin_m:
                            _, iface = self.catalog.get_interface_part(pin_m)
                            kv = math.log(max(_validate_positive_float(iface["k_half"], "k_half", pin_m), 1e-6))
                            nv = _validate_positive_float(iface["hill_n"], "hill_n", pin_m)
                            lk_lo_m[si, di] = lk_hi_m[si, di] = kv
                            hn_lo_m[si, di] = hn_hi_m[si, di] = nv
                            has_k_m[si, di] = has_n_m[si, di] = 1.0

        return EdgeParamBounds(
            log_k_lo_plus=lk_lo_p,
            log_k_hi_plus=lk_hi_p,
            log_k_lo_minus=lk_lo_m,
            log_k_hi_minus=lk_hi_m,
            hill_n_lo_plus=hn_lo_p,
            hill_n_hi_plus=hn_hi_p,
            hill_n_lo_minus=hn_lo_m,
            hill_n_hi_minus=hn_hi_m,
            has_k_bound_plus=has_k_p,
            has_k_bound_minus=has_k_m,
            has_n_bound_plus=has_n_p,
            has_n_bound_minus=has_n_m,
        )

    def _match_node(
        self,
        node_dict: Dict[str, Any],
        required_modes: Optional[Iterable[str]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], float, Optional[str]]:
        node_id = str(node_dict["id"])
        family = str(node_dict["family"])
        explicit_pin = self.pin_parts.get(node_id)
        inline_id = node_dict.get("part_id")
        req_set = set(required_modes or ())

        # Preserve exact parameters for lock="all" unless explicitly overridden via pin_parts/--pin
        if node_dict.get("lock") == "all" and not explicit_pin:
            resolved_pid = str(inline_id) if inline_id else "CUSTOM_LOCKED"
            part_meta: Optional[Dict[str, Any]] = None
            if inline_id:
                try:
                    part_fam, part_meta = self.catalog.get_node_part(resolved_pid)
                    if part_fam != family:
                        raise ValueError(
                            f"Locked part '{resolved_pid}' ({part_fam}) is incompatible with "
                            f"node '{node_id}' ({family})."
                        )
                except KeyError:
                    part_meta = None

            tf_fam = (part_meta.get("tf_family") if part_meta else None) or node_dict.get("tf_family")
            quantized_node = {
                "id": node_id,
                "family": family,
                "tau_min": float(node_dict["tau_min"]),
                "alpha_0": float(node_dict.get("alpha_0", 0.0)),
                "alpha_max": float(node_dict["alpha_max"]),
                "w_tx": float(node_dict.get("w_tx", 0.0)),
                "w_tl": float(node_dict.get("w_tl", 0.0)),
                "lock": "all",
                "part_id": str(inline_id) if inline_id else None,
                "layer_id": int(node_dict.get("layer_id") or 0),
            }
            bom_entry = {
                "node_id": node_id,
                "family": family,
                "part_id": resolved_pid,
                "part_name": part_meta["name"] if part_meta else f"User-locked continuous {family} node",
                "tf_family": tf_fam,
                "source_db": part_meta.get("source_db", "Curated") if part_meta else "User Spec",
                "citation": part_meta.get("citation", "") if part_meta else "",
                "match_status": "locked_part" if part_meta else "locked_custom",
                "continuous_tau_min": round(float(node_dict["tau_min"]), 2),
                "matched_tau_min": round(float(node_dict["tau_min"]), 2),
                "continuous_alpha_max": round(float(node_dict["alpha_max"]), 1),
                "matched_alpha_max": round(float(node_dict["alpha_max"]), 1),
            }
            return quantized_node, bom_entry, 0.0, tf_fam

        pinned_id = explicit_pin or (str(inline_id) if inline_id else None)
        if pinned_id:
            part_fam, best_part = self.catalog.get_node_part(pinned_id)
            if part_fam != family:
                raise ValueError(
                    f"Pinned part '{pinned_id}' ({part_fam}) is incompatible with "
                    f"node '{node_id}' ({family})."
                )
            best_dist = 0.0
            match_status = "pinned"
        else:
            pool = self.catalog.srna_parts if family == "srna" else self.catalog.protein_parts
            if not pool:
                raise ValueError(
                    f"Parts library contains no available entries for node family '{family}' "
                    f"(check exclude_parts)."
                )
            search_pool = pool
            match_status = "matched"
            if req_set and family == "protein":
                compat_mode_pool = [
                    p for p in pool if req_set.issubset(set(get_part_modes(p, family)))
                ]
                if compat_mode_pool:
                    search_pool = compat_mode_pool
                elif self.pairing_mode == "strict":
                    raise ValueError(
                        f"Strict mode failed for protein node '{node_id}': no part in library "
                        f"supports required modes {sorted(req_set)}."
                    )
                else:
                    match_status = "mode_fallback"

            best_part = search_pool[0]
            best_dist = float("inf")
            cont_tau = max(float(node_dict["tau_min"]), 0.1)
            cont_am = max(float(node_dict["alpha_max"]), 0.1)
            cont_a0 = max(float(node_dict.get("alpha_0", 0.0)), 0.05)
            for part in search_pool:
                p_tau = max(float(part["tau_min"]), 0.1)
                p_am = max(float(part["alpha_max"]), 0.1)
                p_a0 = max(float(part.get("alpha_0", 0.0)), 0.05)
                d_tau = abs(math.log(cont_tau / p_tau))
                d_alpha = abs(math.log(cont_am / p_am))
                d_a0 = abs(math.log(cont_a0 / p_a0))
                dist = 0.55 * d_tau + 0.35 * d_alpha + 0.10 * d_a0
                if dist < best_dist:
                    best_dist = dist
                    best_part = part

        tf_family = best_part.get("tf_family")
        quantized_node = {
            "id": node_id,
            "family": family,
            "tau_min": float(best_part["tau_min"]),
            "alpha_0": float(best_part.get("alpha_0", 0.0)),
            "alpha_max": float(best_part["alpha_max"]),
            "w_tx": float(best_part.get("w_tx", 0.0)),
            "w_tl": float(best_part.get("w_tl", 0.0)),
            "lock": node_dict.get("lock", "none"),
            "part_id": str(best_part["part_id"]),
            "layer_id": int(node_dict.get("layer_id") or 0),
        }
        bom_entry = {
            "node_id": node_id,
            "family": family,
            "part_id": str(best_part["part_id"]),
            "part_name": str(best_part.get("name", best_part["part_id"])),
            "tf_family": tf_family,
            "source_db": best_part.get("source_db", "Curated"),
            "citation": best_part.get("citation", ""),
            "match_status": match_status,
            "continuous_tau_min": round(float(node_dict["tau_min"]), 2),
            "matched_tau_min": float(best_part["tau_min"]),
            "continuous_alpha_max": round(float(node_dict["alpha_max"]), 1),
            "matched_alpha_max": float(best_part["alpha_max"]),
        }
        return quantized_node, bom_entry, float(best_dist), tf_family

    def _match_edge(
        self,
        edge_dict: Dict[str, Any],
        src_family: str,
        src_tf_family: Optional[str],
        n_bounds: Optional[Tuple[float, float]] = None,
        clip_to_n_bounds: bool = False,
        sensor_name: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
        src = str(edge_dict["source"])
        dst = str(edge_dict["target"])
        mode = str(edge_dict["mode"])
        edge_label = f"{src} --({mode})--> {dst}"
        if src_family == "srna":
            itype = "sRNA-mRNA seed"
        elif src_family == "sensor" and self.catalog.has_sensor_interfaces:
            itype = "sensor-promoter"
        else:
            itype = "TF-promoter/operator"

        explicit_pin, inline_id = self._lookup_edge_pin(edge_dict)

        # Preserve exact parameters for lock="all" unless explicitly overridden via pin_parts/--pin
        if edge_dict.get("lock") == "all" and not explicit_pin:
            resolved_pid = str(inline_id) if inline_id else "CUSTOM_LOCKED"
            iface_meta: Optional[Dict[str, Any]] = None
            if inline_id:
                try:
                    _, iface_meta = self.catalog.get_interface_part(resolved_pid)
                except KeyError:
                    iface_meta = None

            matched_n = float(edge_dict["hill_n"])
            if iface_meta is not None:
                compat, _ = self._is_cognate(src_tf_family, iface_meta)
                pairing_status = "locked_part" if compat else "pinned_mismatch"
                pairing_note = (
                    ""
                    if compat or not src_tf_family
                    else f"Locked interface does not list '{src_tf_family}' in cognate_tf"
                )
            else:
                pairing_status = "locked_custom"
                pairing_note = ""

            quantized_edge = {
                "source": src,
                "target": dst,
                "mode": mode,
                "k_half": float(edge_dict["k_half"]),
                "hill_n": matched_n,
                "lock": "all",
                "part_id": str(inline_id) if inline_id else None,
            }
            bom_entry = {
                "edge": edge_label,
                "interface_type": itype,
                "part_id": resolved_pid,
                "part_name": iface_meta["name"] if iface_meta else "User-locked continuous regulatory interface",
                "source_db": iface_meta.get("source_db", "Curated") if iface_meta else "User Spec",
                "citation": iface_meta.get("citation", "") if iface_meta else "",
                "pairing_status": pairing_status,
                "pairing_note": pairing_note,
                "continuous_k_half": round(float(edge_dict["k_half"]), 1),
                "matched_k_half": round(float(edge_dict["k_half"]), 1),
                "continuous_hill_n": round(float(edge_dict["hill_n"]), 2),
                "matched_hill_n": round(matched_n, 2),
            }
            return quantized_edge, bom_entry, 0.0

        pinned_id = explicit_pin or (str(inline_id) if inline_id else None)
        if pinned_id:
            _, best_iface = self.catalog.get_interface_part(pinned_id)
            best_biophys_dist = 0.0
            compat, _ = self._is_cognate(src_tf_family, best_iface)
            pairing_status = "pinned" if compat else "pinned_mismatch"
            pairing_note = (
                ""
                if compat or not src_tf_family
                else f"Pinned interface does not list '{src_tf_family}' in cognate_tf"
            )
        else:
            if src_family == "sensor":
                pool = (
                    self.catalog.get_sensor_interfaces(sensor_name)
                    if self.catalog.has_sensor_interfaces
                    else (self.catalog.tf_interfaces or self.catalog.srna_interfaces)
                )
            elif src_family == "srna":
                pool = self.catalog.srna_interfaces
            else:
                pool = self.catalog.tf_interfaces

            if not pool:
                raise ValueError(
                    f"Parts library contains no available regulatory interfaces for source family '{src_family}'."
                )

            check_cognate = (src_family == "protein") and (self.pairing_mode != "off") and bool(src_tf_family)
            if check_cognate and self.pairing_mode == "strict":
                strict_pool = [ifc for ifc in pool if self._is_cognate(src_tf_family, ifc)[0]]
                if not strict_pool:
                    raise ValueError(
                        f"Strict pairing failed for edge '{edge_label}': no promoter/operator in library "
                        f"matches tf_family='{src_tf_family}'. Add one via --extra-parts or use pairing_mode='prefer'."
                    )
                search_pool = strict_pool
            else:
                search_pool = pool

            best_iface = search_pool[0]
            best_score = float("inf")
            best_biophys_dist = float("inf")
            best_compat = True

            cont_k_safe = max(float(edge_dict["k_half"]), 0.1)
            cont_n = float(edge_dict["hill_n"])
            for iface in search_pool:
                d_k = abs(math.log(cont_k_safe / max(float(iface["k_half"]), 0.1)))
                d_n = abs(cont_n - float(iface["hill_n"])) / 2.0
                biophys_dist = 0.7 * d_k + 0.3 * d_n

                compat = True
                score = biophys_dist
                if check_cognate:
                    compat, _ = self._is_cognate(src_tf_family, iface)
                    if not compat:
                        score += self.non_cognate_penalty

                if score < best_score:
                    best_score = score
                    best_biophys_dist = biophys_dist
                    best_iface = iface
                    best_compat = compat

            if not check_cognate:
                pairing_status = "generic"
                pairing_note = ""
            elif best_compat:
                pairing_status = "cognate"
                pairing_note = ""
            else:
                pairing_status = "fallback"
                pairing_note = f"FALLBACK: swap operator to cognate for {src_tf_family}"

        raw_n = float(best_iface["hill_n"])
        out_of_range_n = bool(
            n_bounds is not None and (raw_n < float(n_bounds[0]) or raw_n > float(n_bounds[1]))
        )
        matched_n = (
            float(np.clip(raw_n, n_bounds[0], n_bounds[1]))
            if (clip_to_n_bounds and n_bounds is not None)
            else raw_n
        )

        quantized_edge = {
            "source": src,
            "target": dst,
            "mode": mode,
            "k_half": float(best_iface["k_half"]),
            "hill_n": matched_n,
            "lock": edge_dict.get("lock", "none"),
            "part_id": str(best_iface["part_id"]),
        }
        pool_k_min, pool_k_max = self.get_edge_k_half_bounds(
            src_family, src_tf_family, include_sensors=True, sensor_name=sensor_name
        )
        cont_k = float(edge_dict["k_half"])
        matched_k = float(best_iface["k_half"])
        bom_entry = {
            "edge": edge_label,
            "interface_type": itype,
            "part_id": str(best_iface["part_id"]),
            "part_name": str(best_iface.get("name", best_iface["part_id"])),
            "source_db": best_iface.get("source_db", "Curated"),
            "citation": best_iface.get("citation", ""),
            "pairing_status": pairing_status,
            "pairing_note": pairing_note,
            "continuous_k_half": round(cont_k, 1),
            "matched_k_half": matched_k,
            "continuous_hill_n": round(float(edge_dict["hill_n"]), 2),
            "matched_hill_n": matched_n,
            "k_half_pool_min": pool_k_min,
            "k_half_pool_max": pool_k_max,
            "k_half_ratio": round(matched_k / max(cont_k, 1e-6), 2),
            "out_of_range_k_half": bool(
                (pool_k_min is not None and cont_k < pool_k_min)
                or (pool_k_max is not None and cont_k > pool_k_max)
            ),
            "out_of_range_hill_n": out_of_range_n,
        }
        return quantized_edge, bom_entry, float(best_biophys_dist)

    def _match_sequestration(
        self, seq_dict: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], float]:
        na = seq_dict.get("node_a") or seq_dict.get("species_a")
        nb = seq_dict.get("node_b") or seq_dict.get("species_b")
        if not na or not nb:
            return None, None, 0.0
        sp_a, sp_b = str(na), str(nb)
        k_seq = float(seq_dict.get("k_seq") or 0.0)
        if k_seq <= 0.0:
            return None, None, 0.0

        inline_pid = seq_dict.get("part_id")
        is_locked = seq_dict.get("lock") == "all"

        if is_locked or not self.catalog.has_sequestration_section:
            out = {
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": k_seq,
                "lock": seq_dict.get("lock", "none"),
            }
            if inline_pid:
                out["part_id"] = str(inline_pid)
            bom = {
                "pair": f"{sp_a} + {sp_b} -> null",
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": round(k_seq, 6),
                "mechanism": "stoichiometric_sequestration",
            }
            if inline_pid:
                bom["part_id"] = str(inline_pid)
            return out, bom, 0.0

        if not self.catalog.sequestration_parts:
            if self.pairing_mode == "strict":
                raise ValueError(
                    f"Strict pairing failed for sequestration ({sp_a}, {sp_b}): "
                    "user library explicitly defines an empty sequestration_parts list."
                )
            bom = {
                "pair": f"{sp_a} + {sp_b} -> null",
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": round(k_seq, 6),
                "mechanism": "stoichiometric_sequestration",
                "match_status": "fallback_missing_part",
            }
            out = {
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": k_seq,
                "lock": seq_dict.get("lock", "none"),
            }
            return out, bom, 0.0

        if inline_pid:
            part = self.catalog.get_sequestration_part(str(inline_pid))
            lo, hi = _parse_sequestration_bounds(part)
            matched_k = float(np.clip(k_seq, lo, hi))
            best_dist = 0.0
            status = "pinned"
        else:
            best_part = self.catalog.sequestration_parts[0]
            best_dist = float("inf")
            matched_k = k_seq
            for p in self.catalog.sequestration_parts:
                lo, hi = _parse_sequestration_bounds(p)
                clamped = float(np.clip(k_seq, lo, hi))
                d = abs(math.log(max(k_seq, 1e-8) / max(clamped, 1e-8)))
                if d < best_dist:
                    best_dist = d
                    best_part = p
                    matched_k = clamped
            part = best_part
            status = "matched"

        out = {
            "node_a": sp_a,
            "node_b": sp_b,
            "species_a": sp_a,
            "species_b": sp_b,
            "k_seq": matched_k,
            "lock": seq_dict.get("lock", "none"),
            "part_id": str(part["part_id"]),
        }
        bom = {
            "pair": f"{sp_a} + {sp_b} -> null",
            "node_a": sp_a,
            "node_b": sp_b,
            "species_a": sp_a,
            "species_b": sp_b,
            "part_id": str(part["part_id"]),
            "source_db": part.get("source_db", "Curated"),
            "citation": part.get("citation", ""),
            "match_status": status,
            "continuous_k_seq": round(k_seq, 6),
            "k_seq": round(matched_k, 6),
            "mechanism": "stoichiometric_sequestration",
        }
        return out, bom, float(best_dist)

    def quantize_circuit_dict(
        self,
        circuit_dict: Dict[str, Any],
        n_bounds: Optional[Tuple[float, float]] = None,
        clip_to_n_bounds: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        """
        Quantizes a serialized ControllerCircuit dict into:
          - quantized_circuit_dict (nodes + edges + sequestration matched to parts)
          - bom_summary (Wet-Lab Bill of Materials + drift + fallback count)
          - canonical deduplication signature
        """
        # Infer required regulatory modes per node from node->node edges only.
        # Actuator targets ('act:*') always use mode='activate' as a port convention.
        required_modes: Dict[str, set] = {}
        for ed in circuit_dict.get("edges", []):
            dst = str(ed["target"])
            if dst.startswith("act:"):
                continue
            required_modes.setdefault(str(ed["source"]), set()).add(str(ed["mode"]))

        q_nodes: List[Dict[str, Any]] = []
        node_bom: List[Dict[str, Any]] = []
        dists: List[float] = []
        node_family_map: Dict[str, str] = {}
        node_tf_map: Dict[str, Optional[str]] = {}

        for nd in circuit_dict.get("nodes", []):
            nid = str(nd["id"])
            node_family_map[nid] = str(nd["family"])
            qn, bom, d, tf_fam = self._match_node(nd, required_modes=required_modes.get(nid))
            q_nodes.append(qn)
            node_bom.append(bom)
            node_tf_map[nid] = tf_fam
            dists.append(d)

        q_edges: List[Dict[str, Any]] = []
        edge_bom: List[Dict[str, Any]] = []
        fallback_count = 0

        for ed in circuit_dict.get("edges", []):
            src = str(ed["source"])
            src_family = node_family_map.get(src, "sensor")
            src_tf_family = node_tf_map.get(src) if src in node_tf_map else None
            qe, bom, d = self._match_edge(
                ed,
                src_family=src_family,
                src_tf_family=src_tf_family,
                n_bounds=n_bounds,
                clip_to_n_bounds=clip_to_n_bounds,
                sensor_name=src if src_family == "sensor" else None,
            )
            q_edges.append(qe)
            edge_bom.append(bom)
            dists.append(d)
            if bom["pairing_status"] == "fallback":
                fallback_count += 1

        q_seq: List[Dict[str, Any]] = []
        seq_bom: List[Dict[str, Any]] = []
        for sq in circuit_dict.get("sequestration", []) or []:
            qs, sb, d = self._match_sequestration(sq)
            if qs is not None and sb is not None:
                q_seq.append(qs)
                seq_bom.append(sb)
                dists.append(d)

        sig_nodes = tuple(
            (b["node_id"], b["part_id"], b["matched_tau_min"], b["matched_alpha_max"])
            for b in node_bom
        )
        sig_edges = tuple(
            (b["edge"], b["part_id"], b["matched_k_half"], b["matched_hill_n"])
            for b in edge_bom
        )
        sig_seq = tuple(
            (
                min(s["species_a"], s["species_b"]),
                max(s["species_a"], s["species_b"]),
                s.get("part_id", ""),
                round(s["k_seq"], 4),
            )
            for s in q_seq
        )
        signature = json.dumps(
            {"nodes": sig_nodes, "edges": sig_edges, "sequestration": sig_seq}, sort_keys=True
        )

        bom_summary = {
            "pairing_mode": self.pairing_mode,
            "library_version": str(self.catalog.raw.get("library_version", "custom")),
            "nodes": node_bom,
            "edges": edge_bom,
            "sequestration": seq_bom,
            "fallback_count": fallback_count,
            "mean_quantization_drift": round(float(np.mean(dists)) if dists else 0.0, 4),
        }
        return {"nodes": q_nodes, "edges": q_edges, "sequestration": q_seq}, bom_summary, signature


def derive_library_bounds(
    parts_lib: Dict[str, Any],
    pairing_mode: str = "prefer",
    pin_parts: Optional[Dict[str, str]] = None,
    exclude_parts: Optional[Iterable[str]] = None,
    spec_hill_n_bounds: Optional[Tuple[float, float]] = None,
    sensor_names: Optional[Sequence[str]] = None,
    allow_empty_nodes: bool = False,
    intersect_spec_hill_n: bool = True,
) -> LibraryBounds:
    """Convenience wrapper building `LibraryBounds` directly from a loaded parts library dict."""
    matcher = PartMatcher(
        parts_lib=parts_lib,
        pairing_mode=pairing_mode,
        pin_parts=pin_parts,
        exclude_parts=exclude_parts,
    )
    return matcher.derive_library_bounds(
        spec_hill_n_bounds=spec_hill_n_bounds,
        sensor_names=sensor_names,
        allow_empty_nodes=allow_empty_nodes,
        intersect_spec_hill_n=intersect_spec_hill_n,
    )
