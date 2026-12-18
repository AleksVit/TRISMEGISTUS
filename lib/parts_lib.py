"""
TRISMEGISTUS — Shared Biological Parts Library & Cognate-Aware Part Matcher.

Supports:
- Base + user overlay library merging by `part_id` (--extra-parts / extra_parts_lib).
- Lookup of characterized part parameters by `part_id` (for scaffold/evaluate specs).
- Declarative TF-promoter cognate pairing (`tf_family` <-> `cognate_tf`) with
  `pairing_mode` in {"prefer", "strict", "off"} and graceful [FALLBACK] reporting.
- Explicit user `pin_parts` and `exclude_parts` constraints.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


VALID_PAIRING_MODES = ("prefer", "strict", "off")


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
    base_path: Union[str, Path],
    extra_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
) -> Dict[str, Any]:
    """Loads base JSON parts library and merges optional user overlay JSON file(s)."""
    base_file = Path(base_path)
    lib: Dict[str, Any] = json.loads(base_file.read_text(encoding="utf-8"))

    if not extra_paths:
        return lib

    if isinstance(extra_paths, (str, Path)):
        overlays = [Path(extra_paths)]
    else:
        overlays = [Path(p) for p in extra_paths if p]

    list_keys = (
        "srna_parts",
        "protein_parts",
        "tf_promoter_interfaces",
        "srna_target_interfaces",
        "regulatory_interfaces",
    )

    for ov_path in overlays:
        raw_text = ov_path.read_text(encoding="utf-8")
        if ov_path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            ov_data = yaml.safe_load(raw_text) or {}
        else:
            ov_data = json.loads(raw_text)
        for k in list_keys:
            if k in ov_data and ov_data[k]:
                lib[k] = _merge_part_lists(lib.get(k, []), ov_data[k], key="part_id")
        if "data_sources" in ov_data and ov_data["data_sources"]:
            lib["data_sources"] = _merge_part_lists(
                lib.get("data_sources", []), ov_data["data_sources"], key="name"
            )

    return lib


class PartsCatalog:
    """Indexed view of a biological parts library for fast lookup and filtering."""

    def __init__(
        self,
        parts_lib: Dict[str, Any],
        exclude_parts: Optional[Iterable[str]] = None,
    ):
        self.raw = parts_lib
        self.excluded = set(exclude_parts or [])

        self.srna_parts: List[Dict[str, Any]] = [
            p for p in parts_lib.get("srna_parts", []) if p["part_id"] not in self.excluded
        ]
        self.protein_parts: List[Dict[str, Any]] = [
            p for p in parts_lib.get("protein_parts", []) if p["part_id"] not in self.excluded
        ]
        fallback_ifaces = [
            p for p in parts_lib.get("regulatory_interfaces", []) if p["part_id"] not in self.excluded
        ]
        self.tf_interfaces: List[Dict[str, Any]] = [
            p for p in parts_lib.get("tf_promoter_interfaces", fallback_ifaces)
            if p["part_id"] not in self.excluded
        ]
        self.srna_interfaces: List[Dict[str, Any]] = [
            p for p in parts_lib.get("srna_target_interfaces", fallback_ifaces)
            if p["part_id"] not in self.excluded
        ]

        # Full index (including excluded parts so explicitly pinned/locked IDs still resolve)
        self._node_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for p in parts_lib.get("srna_parts", []):
            self._node_by_id[p["part_id"]] = ("srna", p)
        for p in parts_lib.get("protein_parts", []):
            self._node_by_id[p["part_id"]] = ("protein", p)

        self._iface_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for p in parts_lib.get("regulatory_interfaces", []):
            self._iface_by_id[p["part_id"]] = ("generic", p)
        for p in parts_lib.get("tf_promoter_interfaces", []):
            self._iface_by_id[p["part_id"]] = ("tf", p)
        for p in parts_lib.get("srna_target_interfaces", []):
            self._iface_by_id[p["part_id"]] = ("srna", p)

    def get_node_part(self, part_id: str) -> Tuple[str, Dict[str, Any]]:
        if part_id not in self._node_by_id:
            raise KeyError(f"Node part_id '{part_id}' not found in parts library.")
        return self._node_by_id[part_id]

    def get_interface_part(self, part_id: str) -> Tuple[str, Dict[str, Any]]:
        if part_id not in self._iface_by_id:
            raise KeyError(f"Regulatory interface part_id '{part_id}' not found in parts library.")
        return self._iface_by_id[part_id]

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
                for field in ("tau_min", "alpha_0", "alpha_max", "w_tx", "w_tl"):
                    if nd.get(field) is None:
                        nd[field] = float(part[field])
                if nd.get("tf_family") is None and part.get("tf_family") is not None:
                    nd["tf_family"] = part["tf_family"]

        for ed in resolved.get("edges", []):
            pid = ed.get("part_id")
            if pid:
                _, iface = self.get_interface_part(pid)
                if ed.get("k_half") is None:
                    ed["k_half"] = float(iface["k_half"])
                if ed.get("hill_n") is None:
                    ed["hill_n"] = float(iface["hill_n"])

        return resolved


class PartMatcher:
    """
    Quantizes continuous controller nodes and regulatory edges to characterized bio-parts
    with optional TF-promoter cognate matching, pinning, and graceful fallback reporting.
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
        self.pin_parts: Dict[str, str] = dict(pin_parts or {})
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
        if isinstance(cognate_raw, str):
            cognate_list = [cognate_raw]
        else:
            cognate_list = [str(c) for c in cognate_raw]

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
        src = edge_dict["source"]
        dst = edge_dict["target"]
        mode = edge_dict["mode"]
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

    def get_edge_k_half_bounds(
        self,
        src_family: str,
        src_tf_family: Optional[str] = None,
        use_cognate_if_strict: bool = True,
        include_sensors: bool = False,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns realizable (k_min, k_max) in molecules for an edge whose source has
        family in {'protein', 'srna', 'sensor'}. Sensor edges are unbounded by default.
        """
        if src_family == "sensor" and not include_sensors:
            return (None, None)

        pool = self.catalog.srna_interfaces if src_family == "srna" else self.catalog.tf_interfaces
        if not pool:
            return (None, None)

        search_pool = pool
        if (
            use_cognate_if_strict
            and src_family == "protein"
            and self.pairing_mode == "strict"
            and src_tf_family
        ):
            strict_pool = [ifc for ifc in pool if self._is_cognate(src_tf_family, ifc)[0]]
            if strict_pool:
                search_pool = strict_pool

        ks = [
            float(ifc["k_half"])
            for ifc in search_pool
            if ifc.get("k_half") is not None and float(ifc["k_half"]) > 0.0
        ]
        return (min(ks), max(ks)) if ks else (None, None)

    def edge_k_half_penalty(
        self,
        k_half: float,
        src_family: str,
        src_tf_family: Optional[str] = None,
        k_low_weight: float = 1.0,
        k_high_weight: float = 0.0,
        log_margin: float = 0.0,
        include_sensors: bool = False,
    ) -> float:
        """Smooth quadratic log-hinge penalty when k_half falls outside library bounds."""
        k_min, k_max = self.get_edge_k_half_bounds(
            src_family=src_family,
            src_tf_family=src_tf_family,
            include_sensors=include_sensors,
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
            src = ed["source"]
            src_fam = node_fam.get(src, "sensor")
            total += self.edge_k_half_penalty(
                k_half=float(ed["k_half"]),
                src_family=src_fam,
                src_tf_family=node_tf.get(src),
                k_low_weight=k_low_weight,
                k_high_weight=k_high_weight,
                log_margin=log_margin,
                include_sensors=include_sensors,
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
        Builds (log_k_lo, active_plus_mask, active_minus_mask) of shape (n_src, n_dst)
        for differentiable JAX penalties in Stage 4 (LNA) and Stage 3 (supergraph).
        """
        shape = (int(topo.n_src), int(topo.n_dst))
        n_s = int(getattr(topo, "n_sensors", shape[0] - int(topo.n_nodes)))
        log_k_lo = np.zeros(shape, dtype=np.float64)
        has_bound = np.zeros(shape, dtype=np.float64)

        for s_idx in range(shape[0]):
            if s_idx < n_s:
                src_fam, src_tf = "sensor", None
            else:
                nd = topo.nodes[s_idx - n_s]
                src_fam = nd.family
                src_tf = getattr(nd, "tf_family", None)
            k_min, _ = self.get_edge_k_half_bounds(
                src_family=src_fam,
                src_tf_family=src_tf,
                include_sensors=include_sensors,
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

    def _match_node(
        self, node_dict: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any], float, Optional[str]]:
        node_id = node_dict["id"]
        family = node_dict["family"]
        explicit_pin = self.pin_parts.get(node_id)
        inline_id = node_dict.get("part_id")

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

        pinned_id = explicit_pin or inline_id
        if pinned_id:
            part_fam, best_part = self.catalog.get_node_part(str(pinned_id))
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
            best_part = pool[0]
            best_dist = float("inf")
            for part in pool:
                d_tau = abs(np.log(max(float(node_dict["tau_min"]), 0.1) / max(float(part["tau_min"]), 0.1)))
                d_alpha = abs(np.log(max(float(node_dict["alpha_max"]), 0.1) / max(float(part["alpha_max"]), 0.1)))
                dist = 0.6 * d_tau + 0.4 * d_alpha
                if dist < best_dist:
                    best_dist = dist
                    best_part = part
            match_status = "matched"

        tf_family = best_part.get("tf_family")
        quantized_node = {
            "id": node_id,
            "family": family,
            "tau_min": float(best_part["tau_min"]),
            "alpha_0": float(best_part["alpha_0"]),
            "alpha_max": float(best_part["alpha_max"]),
            "w_tx": float(best_part["w_tx"]),
            "w_tl": float(best_part["w_tl"]),
            "lock": node_dict.get("lock", "none"),
            "part_id": best_part["part_id"],
            "layer_id": int(node_dict.get("layer_id") or 0),
        }
        bom_entry = {
            "node_id": node_id,
            "family": family,
            "part_id": best_part["part_id"],
            "part_name": best_part["name"],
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
        n_bounds: Tuple[float, float],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
        src = edge_dict["source"]
        dst = edge_dict["target"]
        mode = edge_dict["mode"]
        edge_label = f"{src} --({mode})--> {dst}"
        itype = "sRNA-mRNA seed" if src_family == "srna" else "TF-promoter/operator"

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
            pool = self.catalog.srna_interfaces if src_family == "srna" else self.catalog.tf_interfaces
            if not pool:
                raise ValueError(
                    f"Parts library contains no available regulatory interfaces for source family '{src_family}'."
                )

            check_cognate = (src_family != "srna") and (self.pairing_mode != "off") and bool(src_tf_family)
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

            for iface in search_pool:
                d_k = abs(np.log(max(float(edge_dict["k_half"]), 0.1) / max(float(iface["k_half"]), 0.1)))
                d_n = abs(float(edge_dict["hill_n"]) - float(iface["hill_n"])) / 2.0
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

        matched_n = float(np.clip(float(best_iface["hill_n"]), n_bounds[0], n_bounds[1]))
        quantized_edge = {
            "source": src,
            "target": dst,
            "mode": mode,
            "k_half": float(best_iface["k_half"]),
            "hill_n": matched_n,
            "lock": edge_dict.get("lock", "none"),
            "part_id": best_iface["part_id"],
        }
        pool_k_min, pool_k_max = self.get_edge_k_half_bounds(src_family, src_tf_family)
        cont_k = float(edge_dict["k_half"])
        matched_k = float(best_iface["k_half"])
        bom_entry = {
            "edge": edge_label,
            "interface_type": itype,
            "part_id": best_iface["part_id"],
            "part_name": best_iface["name"],
            "source_db": best_iface.get("source_db", "Curated"),
            "citation": best_iface.get("citation", ""),
            "pairing_status": pairing_status,
            "pairing_note": pairing_note,
            "continuous_k_half": round(cont_k, 1),
            "matched_k_half": matched_k,
            "continuous_hill_n": round(float(edge_dict["hill_n"]), 2),
            "matched_hill_n": matched_n,
            "k_half_pool_min": pool_k_min,
            "k_half_ratio": round(matched_k / max(cont_k, 1e-6), 2),
            "out_of_range_k_half": bool(
                (pool_k_min is not None and cont_k < pool_k_min)
                or (pool_k_max is not None and cont_k > pool_k_max)
            ),
        }
        return quantized_edge, bom_entry, float(best_biophys_dist)

    def quantize_circuit_dict(
        self, circuit_dict: Dict[str, Any], n_bounds: Tuple[float, float]
    ) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        """
        Quantizes a serialized ControllerCircuit dict into:
          - quantized_circuit_dict (nodes + edges with part-matched parameters)
          - bom_summary (Wet-Lab Bill of Materials + drift + fallback count)
          - canonical deduplication signature
        """
        q_nodes: List[Dict[str, Any]] = []
        node_bom: List[Dict[str, Any]] = []
        dists: List[float] = []
        node_family_map: Dict[str, str] = {}
        node_tf_map: Dict[str, Optional[str]] = {}

        for nd in circuit_dict.get("nodes", []):
            node_family_map[nd["id"]] = nd["family"]
            qn, bom, d, tf_fam = self._match_node(nd)
            q_nodes.append(qn)
            node_bom.append(bom)
            node_tf_map[nd["id"]] = tf_fam
            dists.append(d)

        q_edges: List[Dict[str, Any]] = []
        edge_bom: List[Dict[str, Any]] = []
        fallback_count = 0

        for ed in circuit_dict.get("edges", []):
            src = ed["source"]
            src_family = node_family_map.get(src, "sensor")
            src_tf_family = node_tf_map.get(src) if src in node_tf_map else None
            qe, bom, d = self._match_edge(ed, src_family, src_tf_family, n_bounds)
            q_edges.append(qe)
            edge_bom.append(bom)
            dists.append(d)
            if bom["pairing_status"] == "fallback":
                fallback_count += 1

        q_seq: List[Dict[str, Any]] = []
        seq_bom: List[Dict[str, Any]] = []
        for sq in circuit_dict.get("sequestration", []) or []:
            na = sq.get("node_a") or sq.get("species_a")
            nb = sq.get("node_b") or sq.get("species_b")
            if not na or not nb:
                continue
            sp_a = str(na)
            sp_b = str(nb)
            k_seq = float(sq.get("k_seq") or 0.0)
            if k_seq <= 0.0:
                continue
            q_seq.append({
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": k_seq,
                "lock": sq.get("lock", "none"),
            })
            seq_bom.append({
                "pair": f"{sp_a} + {sp_b} -> null",
                "node_a": sp_a,
                "node_b": sp_b,
                "species_a": sp_a,
                "species_b": sp_b,
                "k_seq": round(k_seq, 6),
                "mechanism": "stoichiometric_sequestration",
            })

        sig_nodes = tuple(
            (b["node_id"], b["part_id"], b["matched_tau_min"], b["matched_alpha_max"])
            for b in node_bom
        )
        sig_edges = tuple(
            (b["edge"], b["part_id"], b["matched_k_half"], b["matched_hill_n"])
            for b in edge_bom
        )
        sig_seq = tuple(
            (min(s["species_a"], s["species_b"]), max(s["species_a"], s["species_b"]), round(s["k_seq"], 4))
            for s in q_seq
        )
        signature = json.dumps({"nodes": sig_nodes, "edges": sig_edges, "sequestration": sig_seq}, sort_keys=True)

        bom_summary = {
            "pairing_mode": self.pairing_mode,
            "nodes": node_bom,
            "edges": edge_bom,
            "sequestration": seq_bom,
            "fallback_count": fallback_count,
            "mean_quantization_drift": round(float(np.mean(dists)) if dists else 0.0, 4),
        }
        return {"nodes": q_nodes, "edges": q_edges, "sequestration": q_seq}, bom_summary, signature
