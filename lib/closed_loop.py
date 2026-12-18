"""
TRISMEGISTUS — Unified Closed-Loop ODE & Windowed CRN-tRSSA Simulator.

Shared physics engine for Stage 4 (bin/denoise_controller.py) and Stage 5
(bin/pareto_audit.py, bin/plot_results.py). Matches lib/supergraph.py
semantics identically:
  - Neutral AND gates on controller nodes (zero incoming edges => drive = 1.0)
  - Neutral OR gates on actuator ports (u_act = 1 - prod(1 - h_plus))
  - Host resource bus (phi_tx, phi_tl, mu = mu_max * phi_tl)
  - RNase E saturation on the total sRNA pool
  - Bimolecular sequestration reactions (C_a + C_b -> 0)
  - Windowed tRSSA with auto-refined input fronts & Common Random Numbers (CRN)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from lib.sim_kernels import PlantSimulator, _WindowCache
from lib.spec import ProblemSpec

FAMILY_HOST_LOAD: Dict[str, Tuple[float, float]] = {
    "srna": (0.002, 0.0),
    "protein": (0.004, 0.012),
}


@dataclass
class ClosedLoopTrajectorySet:
    """Duck-type compatible with SimulationTrajectorySet + controller states."""
    t_grid_min: np.ndarray
    species: np.ndarray              # (n_cells, n_grid, n_plant_species)
    phi_tx: np.ndarray               # (n_cells, n_grid)
    phi_tl: np.ndarray               # (n_cells, n_grid)
    mu_per_h: np.ndarray             # (n_cells, n_grid)
    ctrl_species: np.ndarray         # (n_cells, n_grid, n_ctrl_nodes)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def meta(self) -> Dict[str, Any]:
        return self.metadata


@dataclass
class CompiledController:
    n_nodes: int
    n_seq: int
    node_ids: Tuple[str, ...]
    is_srna: np.ndarray              # (n_nodes,) bool
    tau_min: np.ndarray              # (n_nodes,) float64
    gamma_per_h: np.ndarray          # (n_nodes,) float64
    alpha_0_per_h: np.ndarray        # (n_nodes,) float64
    alpha_max_per_h: np.ndarray      # (n_nodes,) float64
    w_tx_ext: np.ndarray             # (n_plant + n_nodes,) float64
    w_tl_ext: np.ndarray             # (n_plant + n_nodes,) float64
    # node_in_edges[i] = list of (src_ext_idx, is_activate, k_half, hill_n)
    node_in_edges: List[List[Tuple[int, bool, float, float]]]
    # act_in_edges[a] = list of (src_ext_idx, k_half, hill_n)
    act_in_edges: List[List[Tuple[int, float, float]]]
    # seq_pairs[s] = (node_i, node_j, k_seq_per_h)
    seq_pairs: List[Tuple[int, int, float]]
    # Stoichiometry for extended reaction set
    stoich_nz: List[List[Tuple[int, float]]]
    total_rxns: int


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_float(val: Any, default: float) -> float:
    return float(val) if val is not None else float(default)


def _as_int(val: Any, default: int) -> int:
    return int(val) if val is not None else int(default)


def normalize_circuit_dict(circuit: Any) -> Dict[str, Any]:
    """Converts either a Stage 3 dict or legacy ControllerCircuit object to canonical dict."""
    if circuit is None:
        return {"nodes": [], "edges": [], "sequestration": []}
    if isinstance(circuit, dict):
        nodes = [dict(n) for n in (circuit.get("nodes") or [])]
        edges = [dict(e) for e in (circuit.get("edges") or [])]
        seqs = []
        for s in (circuit.get("sequestration") or []):
            sd = dict(s)
            na = sd.get("node_a") or sd.get("species_a")
            nb = sd.get("node_b") or sd.get("species_b")
            if na and nb:
                seqs.append(
                    {
                        **sd,
                        "node_a": str(na),
                        "node_b": str(nb),
                        "species_a": str(na),
                        "species_b": str(nb),
                    }
                )
        return {"nodes": nodes, "edges": edges, "sequestration": seqs}

    nodes = []
    for n in (_get_field(circuit, "nodes", []) or []):
        fam = str(_get_field(n, "family", "protein") or "protein").lower()
        d_tx, d_tl = FAMILY_HOST_LOAD.get(fam, (0.004, 0.012))
        nodes.append(
            {
                "id": str(_get_field(n, "id")),
                "family": fam,
                "layer_id": _as_int(_get_field(n, "layer_id", 0), 0),
                "tau_min": _as_float(_get_field(n, "tau_min", 30.0), 30.0),
                "alpha_0": _as_float(_get_field(n, "alpha_0", 0.5), 0.5),
                "alpha_max": _as_float(_get_field(n, "alpha_max", 100.0), 100.0),
                "w_tx": _as_float(_get_field(n, "w_tx", d_tx), d_tx),
                "w_tl": _as_float(_get_field(n, "w_tl", d_tl), d_tl),
                "part_id": _get_field(n, "part_id", None),
                "lock": _get_field(n, "lock", None),
            }
        )
    edges = []
    for e in (_get_field(circuit, "edges", []) or []):
        edges.append(
            {
                "source": str(_get_field(e, "source")),
                "target": str(_get_field(e, "target")),
                "mode": str(_get_field(e, "mode", "activate") or "activate").lower(),
                "k_half": _as_float(_get_field(e, "k_half", 50.0), 50.0),
                "hill_n": _as_float(_get_field(e, "hill_n", 2.0), 2.0),
                "part_id": _get_field(e, "part_id", None),
                "lock": _get_field(e, "lock", None),
            }
        )
    seqs = []
    for s in (_get_field(circuit, "sequestration", []) or []):
        na = _get_field(s, "node_a") or _get_field(s, "species_a")
        nb = _get_field(s, "node_b") or _get_field(s, "species_b")
        if na and nb:
            seqs.append(
                {
                    "node_a": str(na),
                    "node_b": str(nb),
                    "species_a": str(na),
                    "species_b": str(nb),
                    "k_seq": _as_float(_get_field(s, "k_seq", 0.0), 0.0),
                    "lock": _get_field(s, "lock", None),
                }
            )
    return {"nodes": nodes, "edges": edges, "sequestration": seqs}


def _hill_act(x: float, k_half: float, hill_n: float) -> float:
    if x <= 0.0:
        return 0.0
    z = hill_n * (math.log(x + 1e-8) - math.log(max(k_half, 1e-8)))
    if z >= 50.0:
        return 1.0
    if z <= -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _hill_rep(x: float, k_half: float, hill_n: float) -> float:
    if x <= 0.0:
        return 1.0
    z = hill_n * (math.log(x + 1e-8) - math.log(max(k_half, 1e-8)))
    if z >= 50.0:
        return 0.0
    if z <= -50.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


class ClosedLoopSimulator:
    """
    Coupled Plant + Controller ODE and windowed CRN-tRSSA simulator.
    """

    def __init__(
        self,
        spec: ProblemSpec,
        plant_sim: Optional[PlantSimulator] = None,
        activate_gain: float = 20.0,
        srna_deg_rate: Optional[float] = None,
    ):
        self.spec = spec
        self.plant = plant_sim if plant_sim is not None else PlantSimulator(spec)
        self.n_plant = self.plant.n_species
        self.n_plant_rxns = self.plant.n_plant_rxns
        self.n_actuators = self.plant.n_actuators
        self.sp_idx = spec.species_index()
        self.mu_max_per_h = float(spec.host.mu_max)
        k_rn = spec.host.k_rnase_saturation
        self.k_rnase = float(k_rn) if (k_rn is not None and float(k_rn) > 0.0) else 0.0

        self.activate_gain = float(activate_gain)
        # Override sRNA actuator max degradation rate (1/min) if srna_deg_rate (1/h) is given
        self.srna_actuators: List[Tuple[int, int, float]] = []
        for act_idx, sp_i, k_default_min in self.plant.srna_actuators:
            k_min = (float(srna_deg_rate) / 60.0) if srna_deg_rate is not None else float(k_default_min)
            self.srna_actuators.append((act_idx, sp_i, k_min))
        self.n_srna_acts = len(self.srna_actuators)
        self.n_base_rxns = self.n_plant_rxns + self.n_srna_acts

    def _compile_circuit(self, circuit: Any) -> CompiledController:
        cd = normalize_circuit_dict(circuit)
        nodes = cd["nodes"]
        edges = cd["edges"]
        seqs = cd["sequestration"]

        n_nodes = len(nodes)
        node_ids = tuple(str(n["id"]) for n in nodes)
        node_idx = {nid: i for i, nid in enumerate(node_ids)}

        is_srna = np.zeros(n_nodes, dtype=bool)
        tau_min = np.zeros(n_nodes, dtype=np.float64)
        gamma_per_h = np.zeros(n_nodes, dtype=np.float64)
        alpha_0_per_h = np.zeros(n_nodes, dtype=np.float64)
        alpha_max_per_h = np.zeros(n_nodes, dtype=np.float64)
        w_tx_ctrl = np.zeros(n_nodes, dtype=np.float64)
        w_tl_ctrl = np.zeros(n_nodes, dtype=np.float64)

        for i, nd in enumerate(nodes):
            fam = str(nd.get("family") or "protein").lower()
            is_srna[i] = fam == "srna"
            tau = max(_as_float(nd.get("tau_min"), 30.0), 1e-3)
            tau_min[i] = tau
            gamma_per_h[i] = 60.0 * math.log(2.0) / tau
            alpha_0_per_h[i] = max(_as_float(nd.get("alpha_0"), 0.0), 0.0)
            alpha_max_per_h[i] = max(_as_float(nd.get("alpha_max"), 0.0), 0.0)
            d_tx, d_tl = FAMILY_HOST_LOAD.get(fam, (0.004, 0.012))
            w_tx_ctrl[i] = _as_float(nd.get("w_tx"), d_tx)
            w_tl_ctrl[i] = _as_float(nd.get("w_tl"), d_tl)

        w_tx_ext = np.concatenate([self.plant.w_tx, w_tx_ctrl])
        w_tl_ext = np.concatenate([self.plant.w_tl, w_tl_ctrl])

        node_in_edges: List[List[Tuple[int, bool, float, float]]] = [[] for _ in range(n_nodes)]
        act_in_edges: List[List[Tuple[int, float, float]]] = [[] for _ in range(self.n_actuators)]

        for e in edges:
            src = str(e["source"])
            tgt = str(e["target"])
            mode = str(e.get("mode") or "activate").lower()
            k_half = max(_as_float(e.get("k_half"), 50.0), 1e-6)
            hill_n = max(_as_float(e.get("hill_n"), 2.0), 0.5)

            if src in self.sp_idx:
                src_ext = self.sp_idx[src]
            elif src in node_idx:
                src_ext = self.n_plant + node_idx[src]
            else:
                continue

            if tgt.startswith("act:"):
                a_i = int(tgt.split(":")[1])
                if 0 <= a_i < self.n_actuators:
                    act_in_edges[a_i].append((src_ext, k_half, hill_n))
            elif tgt in node_idx:
                dst_i = node_idx[tgt]
                node_in_edges[dst_i].append((src_ext, mode == "activate", k_half, hill_n))

        seq_pairs: List[Tuple[int, int, float]] = []
        for s in seqs:
            na = str(s.get("node_a") or s.get("species_a") or "")
            nb = str(s.get("node_b") or s.get("species_b") or "")
            k_seq = max(_as_float(s.get("k_seq"), 0.0), 0.0)
            if na in node_idx and nb in node_idx and na != nb and k_seq > 0.0:
                seq_pairs.append((node_idx[na], node_idx[nb], k_seq))

        # Extended stoichiometry list (plant + srna_act + ctrl_syn + ctrl_deg + seq)
        stoich_nz: List[List[Tuple[int, float]]] = [list(col) for col in self.plant._stoich_nz]
        for i in range(n_nodes):
            stoich_nz.append([(self.n_plant + i, 1.0)])   # synthesis
        for i in range(n_nodes):
            stoich_nz.append([(self.n_plant + i, -1.0)])  # degradation + dilution
        for na_i, nb_i, _ in seq_pairs:
            stoich_nz.append([(self.n_plant + na_i, -1.0), (self.n_plant + nb_i, -1.0)])

        return CompiledController(
            n_nodes=n_nodes,
            n_seq=len(seq_pairs),
            node_ids=node_ids,
            is_srna=is_srna,
            tau_min=tau_min,
            gamma_per_h=gamma_per_h,
            alpha_0_per_h=alpha_0_per_h,
            alpha_max_per_h=alpha_max_per_h,
            w_tx_ext=w_tx_ext,
            w_tl_ext=w_tl_ext,
            node_in_edges=node_in_edges,
            act_in_edges=act_in_edges,
            seq_pairs=seq_pairs,
            stoich_nz=stoich_nz,
            total_rxns=len(stoich_nz),
        )

    def _warmstart_ctrl_x0(self, comp: CompiledController, n_iter: int = 12) -> np.ndarray:
        """Exact mirror of lib/supergraph.py:_warmstart_ctrl_x0."""
        n_n = comp.n_nodes
        if n_n == 0:
            return np.zeros(0, dtype=np.float64)

        x0_p = np.maximum(self.plant.x0, 0.0)
        c_cur = np.zeros(n_n, dtype=np.float64)
        for _ in range(n_iter):
            x_ext = np.concatenate([x0_p, c_cur])
            phi_tx = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x_ext)))
            phi_tl = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x_ext)))
            mu_h = self.mu_max_per_h * phi_tl

            srna_sum = float(np.sum(c_cur[comp.is_srna])) if np.any(comp.is_srna) else 0.0
            rnase_sat = (1.0 + srna_sum / self.k_rnase) if self.k_rnase > 0.0 else 1.0

            seq_load = np.zeros(n_n, dtype=np.float64)
            for ia, ib, k_seq in comp.seq_pairs:
                seq_load[ia] += k_seq * c_cur[ib]
                seq_load[ib] += k_seq * c_cur[ia]

            c_next = np.zeros(n_n, dtype=np.float64)
            for i in range(n_n):
                drive = 1.0
                for src_ext, is_act, kh, hn in comp.node_in_edges[i]:
                    xv = float(x_ext[src_ext])
                    drive *= _hill_act(xv, kh, hn) if is_act else _hill_rep(xv, kh, hn)
                syn_res = phi_tx if comp.is_srna[i] else (phi_tx * phi_tl)
                syn_h = (comp.alpha_0_per_h[i] + comp.alpha_max_per_h[i] * drive) * syn_res
                deg_base = (comp.gamma_per_h[i] / rnase_sat + mu_h) if comp.is_srna[i] else (comp.gamma_per_h[i] + mu_h)
                deg_eff = max(deg_base + seq_load[i], 1e-6)
                c_next[i] = min(max(syn_h / deg_eff, 0.0), 2000.0)
            c_cur = 0.5 * c_cur + 0.5 * c_next
        return c_cur

    def _eval_actuators(self, x_ext: np.ndarray, comp: CompiledController) -> np.ndarray:
        u_act = np.zeros(self.n_actuators, dtype=np.float64)
        for a_i in range(self.n_actuators):
            edges_a = comp.act_in_edges[a_i]
            if not edges_a:
                continue
            prod_comp = 1.0
            for src_ext, kh, hn in edges_a:
                prod_comp *= 1.0 - _hill_act(float(x_ext[src_ext]), kh, hn)
            u_act[a_i] = min(max(1.0 - prod_comp, 0.0), 1.0)
        return u_act

    def _eval_propensities_per_min(
        self,
        x_ext: np.ndarray,
        t_min: float,
        params: Dict[str, float],
        comp: CompiledController,
    ) -> Tuple[np.ndarray, float, float, float]:
        x_pos = np.maximum(x_ext, 0.0)
        x_p = x_pos[:self.n_plant]
        c_n = x_pos[self.n_plant:]

        phi_tx = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x_pos)))
        phi_tl = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x_pos)))
        mu_h = self.mu_max_per_h * phi_tl
        u_act = self._eval_actuators(x_pos, comp)

        props = np.zeros(comp.total_rxns, dtype=np.float64)

        # 1. Plant reactions
        act_mult = np.ones(self.n_plant_rxns, dtype=np.float64)
        rep_mult = np.ones(self.n_plant_rxns, dtype=np.float64)
        for act_idx, mode, r_i in self.plant.rxn_actuators:
            u_val = float(u_act[act_idx])
            if mode == "activate":
                act_mult[r_i] += self.activate_gain * u_val
            elif mode == "repress":
                rep_mult[r_i] *= max(0.0, 1.0 - u_val)

        for j, fn in enumerate(self.plant.rate_fns):
            val_h = float(fn(x_p, t_min, params, phi_tx, phi_tl, mu_h))
            props[j] = max(val_h, 0.0) * act_mult[j] * rep_mult[j] / 60.0

        # 2. sRNA degradation actuators
        for m_idx, (act_idx, sp_i, k_min) in enumerate(self.srna_actuators):
            props[self.n_plant_rxns + m_idx] = k_min * float(u_act[act_idx]) * float(x_p[sp_i])

        # 3. Controller synthesis & degradation
        n_n = comp.n_nodes
        srna_sum = float(np.sum(c_n[comp.is_srna])) if (n_n > 0 and np.any(comp.is_srna)) else 0.0
        rnase_sat = (1.0 + srna_sum / self.k_rnase) if self.k_rnase > 0.0 else 1.0

        off_syn = self.n_base_rxns
        off_deg = self.n_base_rxns + n_n
        for i in range(n_n):
            drive = 1.0
            for src_ext, is_act, kh, hn in comp.node_in_edges[i]:
                xv = float(x_pos[src_ext])
                drive *= _hill_act(xv, kh, hn) if is_act else _hill_rep(xv, kh, hn)
            syn_res = phi_tx if comp.is_srna[i] else (phi_tx * phi_tl)
            props[off_syn + i] = (comp.alpha_0_per_h[i] + comp.alpha_max_per_h[i] * drive) * syn_res / 60.0
            deg_h = (comp.gamma_per_h[i] / rnase_sat + mu_h) if comp.is_srna[i] else (comp.gamma_per_h[i] + mu_h)
            props[off_deg + i] = max(deg_h * float(c_n[i]), 0.0) / 60.0

        # 4. Sequestration
        off_seq = self.n_base_rxns + 2 * n_n
        for s_idx, (ia, ib, k_seq) in enumerate(comp.seq_pairs):
            props[off_seq + s_idx] = k_seq * float(c_n[ia]) * float(c_n[ib]) / 60.0

        return props, phi_tx, phi_tl, mu_h

    def _eval_single_propensity_per_min(
        self,
        rxn_j: int,
        x_pos: np.ndarray,
        t_min: float,
        params: Dict[str, float],
        comp: CompiledController,
        phi_tx: float,
        phi_tl: float,
        mu_h: float,
        u_act: Optional[np.ndarray] = None,
    ) -> float:
        if rxn_j < self.n_plant_rxns:
            x_p = x_pos[:self.n_plant]
            val_h = float(self.plant.rate_fns[rxn_j](x_p, t_min, params, phi_tx, phi_tl, mu_h))
            prop = max(val_h, 0.0) / 60.0
            if rxn_j in self.plant.rxn_act_map:
                u_vec = u_act if u_act is not None else self._eval_actuators(x_pos, comp)
                a_mult = 1.0
                r_mult = 1.0
                for act_idx, mode in self.plant.rxn_act_map[rxn_j]:
                    uv = float(u_vec[act_idx])
                    if mode == "activate":
                        a_mult += self.activate_gain * uv
                    elif mode == "repress":
                        r_mult *= max(0.0, 1.0 - uv)
                prop *= a_mult * r_mult
            return prop

        if rxn_j < self.n_base_rxns:
            m_idx = rxn_j - self.n_plant_rxns
            act_idx, sp_i, k_min = self.srna_actuators[m_idx]
            u_vec = u_act if u_act is not None else self._eval_actuators(x_pos, comp)
            return k_min * float(u_vec[act_idx]) * float(x_pos[sp_i])

        n_n = comp.n_nodes
        idx_rel = rxn_j - self.n_base_rxns
        if idx_rel < n_n:
            i = idx_rel
            drive = 1.0
            for src_ext, is_act, kh, hn in comp.node_in_edges[i]:
                xv = float(x_pos[src_ext])
                drive *= _hill_act(xv, kh, hn) if is_act else _hill_rep(xv, kh, hn)
            syn_res = phi_tx if comp.is_srna[i] else (phi_tx * phi_tl)
            return (comp.alpha_0_per_h[i] + comp.alpha_max_per_h[i] * drive) * syn_res / 60.0

        if idx_rel < 2 * n_n:
            i = idx_rel - n_n
            c_i = float(x_pos[self.n_plant + i])
            if c_i <= 0.0:
                return 0.0
            if comp.is_srna[i]:
                srna_sum = float(np.sum(x_pos[self.n_plant:][comp.is_srna]))
                rnase_sat = (1.0 + srna_sum / self.k_rnase) if self.k_rnase > 0.0 else 1.0
                return (comp.gamma_per_h[i] / rnase_sat + mu_h) * c_i / 60.0
            return (comp.gamma_per_h[i] + mu_h) * c_i / 60.0

        s_idx = idx_rel - 2 * n_n
        ia, ib, k_seq = comp.seq_pairs[s_idx]
        return k_seq * float(x_pos[self.n_plant + ia]) * float(x_pos[self.n_plant + ib]) / 60.0

    def _compute_trssa_upper_bounds(
        self,
        x_low: np.ndarray,
        x_high: np.ndarray,
        t_samples: np.ndarray,
        params: Dict[str, float],
        comp: CompiledController,
    ) -> np.ndarray:
        """Conservative propensity upper bounds on [x_low, x_high] x [t_a, t_b]."""
        phi_tx_hi = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x_low)))
        phi_tl_hi = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x_low)))
        mu_hi = self.mu_max_per_h * phi_tl_hi

        phi_tx_lo = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x_high)))
        phi_tl_lo = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x_high)))
        mu_lo = self.mu_max_per_h * phi_tl_lo

        # Exact monotonic bounds on actuator outputs (all actuator edges are activating)
        u_hi = self._eval_actuators(x_high, comp)
        u_lo = self._eval_actuators(x_low, comp)

        a_upper = np.zeros(comp.total_rxns, dtype=np.float64)
        xp_lo = x_low[:self.n_plant]
        xp_hi = x_high[:self.n_plant]
        x_probe = xp_hi.copy()

        # 1. Plant reactions (exact corner max for <=4 dependent species)
        for j in range(self.n_plant_rxns):
            fn = self.plant.rate_fns[j]
            deps = self.plant.rxn_dep_indices[j]
            t_evals = t_samples if self.plant.rxn_is_t_dep[j] else t_samples[:1]
            bus_pairs = (
                ((phi_tx_hi, phi_tl_hi, mu_hi), (phi_tx_lo, phi_tl_lo, mu_lo))
                if self.plant.rxn_uses_bus[j]
                else ((phi_tx_hi, phi_tl_hi, mu_hi),)
            )

            max_val_h = 0.0
            if len(deps) <= 4:
                for bits in itertools.product((0, 1), repeat=len(deps)):
                    for d_i, b in zip(deps, bits):
                        x_probe[d_i] = xp_hi[d_i] if b else xp_lo[d_i]
                    for tp in t_evals:
                        t_f = float(tp)
                        for ptx, ptl, m_h in bus_pairs:
                            v = float(fn(x_probe, t_f, params, ptx, ptl, m_h))
                            if v > max_val_h:
                                max_val_h = v
            else:
                for cand in (xp_lo, xp_hi, 0.5 * (xp_lo + xp_hi)):
                    for tp in t_evals:
                        t_f = float(tp)
                        for ptx, ptl, m_h in bus_pairs:
                            v = float(fn(cand, t_f, params, ptx, ptl, m_h))
                            if v > max_val_h:
                                max_val_h = v

            prop_hi = max(max_val_h, 0.0) / 60.0
            if j in self.plant.rxn_act_map:
                a_mult = 1.0
                r_mult = 1.0
                for act_idx, mode in self.plant.rxn_act_map[j]:
                    if mode == "activate":
                        a_mult += self.activate_gain * float(u_hi[act_idx])
                    elif mode == "repress":
                        r_mult *= max(0.0, 1.0 - float(u_lo[act_idx]))
                prop_hi *= a_mult * r_mult
            a_upper[j] = 1.02 * prop_hi

        # 2. sRNA degradation actuators
        for m_idx, (act_idx, sp_i, k_min) in enumerate(self.srna_actuators):
            a_upper[self.n_plant_rxns + m_idx] = 1.02 * k_min * float(u_hi[act_idx]) * float(xp_hi[sp_i])

        # 3. Controller synthesis & degradation (exact monotonic bounds)
        n_n = comp.n_nodes
        srna_sum_lo = float(np.sum(x_low[self.n_plant:][comp.is_srna])) if (n_n > 0 and np.any(comp.is_srna)) else 0.0
        rnase_sat_lo = (1.0 + srna_sum_lo / self.k_rnase) if self.k_rnase > 0.0 else 1.0

        off_syn = self.n_base_rxns
        off_deg = self.n_base_rxns + n_n
        for i in range(n_n):
            drive_hi = 1.0
            for src_ext, is_act, kh, hn in comp.node_in_edges[i]:
                if is_act:
                    drive_hi *= _hill_act(float(x_high[src_ext]), kh, hn)
                else:
                    drive_hi *= _hill_rep(float(x_low[src_ext]), kh, hn)
            syn_res_hi = phi_tx_hi if comp.is_srna[i] else (phi_tx_hi * phi_tl_hi)
            a_upper[off_syn + i] = 1.02 * (comp.alpha_0_per_h[i] + comp.alpha_max_per_h[i] * drive_hi) * syn_res_hi / 60.0

            c_hi = float(x_high[self.n_plant + i])
            deg_hi = (comp.gamma_per_h[i] / rnase_sat_lo + mu_hi) if comp.is_srna[i] else (comp.gamma_per_h[i] + mu_hi)
            a_upper[off_deg + i] = 1.02 * deg_hi * c_hi / 60.0

        # 4. Sequestration
        off_seq = self.n_base_rxns + 2 * n_n
        for s_idx, (ia, ib, k_seq) in enumerate(comp.seq_pairs):
            a_upper[off_seq + s_idx] = (
                1.02 * k_seq * float(x_high[self.n_plant + ia]) * float(x_high[self.n_plant + ib]) / 60.0
            )

        return a_upper

    def _perturb_circuit_dict(
        self,
        circuit_dict: Dict[str, Any],
        rng: np.random.Generator,
        ctrl_uncertainty: float,
    ) -> Dict[str, Any]:
        if ctrl_uncertainty <= 0.0:
            return circuit_dict

        def _jitter(val: float, floor: float = 1e-6) -> float:
            factor = float(np.clip(rng.normal(1.0, ctrl_uncertainty), 0.25, 2.5))
            return max(val * factor, floor)

        nodes_out = []
        for nd in circuit_dict["nodes"]:
            n2 = dict(nd)
            n2["tau_min"] = _jitter(_as_float(n2.get("tau_min"), 30.0), 0.5)
            n2["alpha_0"] = _jitter(_as_float(n2.get("alpha_0"), 0.0), 1e-4)
            n2["alpha_max"] = _jitter(_as_float(n2.get("alpha_max"), 0.0), 1e-3)
            nodes_out.append(n2)

        edges_out = []
        for ed in circuit_dict["edges"]:
            e2 = dict(ed)
            e2["k_half"] = _jitter(_as_float(e2.get("k_half"), 50.0), 1e-4)
            e2["hill_n"] = float(np.clip(_jitter(_as_float(e2.get("hill_n"), 2.0), 1.0), 1.0, 5.0))
            edges_out.append(e2)

        seqs_out = []
        for sq in circuit_dict["sequestration"]:
            s2 = dict(sq)
            k_seq_val = _as_float(s2.get("k_seq"), 0.0)
            s2["k_seq"] = _jitter(k_seq_val, 1e-6) if k_seq_val > 0.0 else 0.0
            seqs_out.append(s2)

        return {"nodes": nodes_out, "edges": edges_out, "sequestration": seqs_out}

    def simulate_ode(
        self,
        circuit: Any,
        t_grid_min: np.ndarray,
        param_overrides: Optional[Dict[str, float]] = None,
        warmstart_x0: bool = True,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> ClosedLoopTrajectorySet:
        """Deterministic closed-loop ODE solve (BDF stiff solver)."""
        comp = self._compile_circuit(circuit)
        params = dict(self.spec.parameters)
        if param_overrides:
            params.update(param_overrides)

        c0 = self._warmstart_ctrl_x0(comp) if warmstart_x0 else np.zeros(comp.n_nodes, dtype=np.float64)
        y0 = np.concatenate([self.plant.x0, c0])
        n_ext = len(y0)

        def rhs(t_min: float, y: np.ndarray) -> np.ndarray:
            props, _, _, _ = self._eval_propensities_per_min(y, t_min, params, comp)
            dy = np.zeros(n_ext, dtype=np.float64)
            for r_j, rate in enumerate(props):
                if rate != 0.0:
                    for s_i, coeff in comp.stoich_nz[r_j]:
                        dy[s_i] += coeff * rate
            return dy

        dt_max = min(2.0, float(np.min(np.diff(t_grid_min)))) if len(t_grid_min) > 1 else 1.0
        sol = solve_ivp(
            rhs,
            (float(t_grid_min[0]), float(t_grid_min[-1])),
            y0,
            method="BDF",
            t_eval=t_grid_min,
            max_step=max(dt_max, 0.25),
            rtol=rtol,
            atol=atol,
        )
        y_traj = np.maximum(sol.y.T, 0.0) if sol.success else np.tile(y0, (len(t_grid_min), 1))
        n_grid = len(t_grid_min)
        phi_tx = np.empty(n_grid, dtype=np.float64)
        phi_tl = np.empty(n_grid, dtype=np.float64)
        mu_h = np.empty(n_grid, dtype=np.float64)
        for k in range(n_grid):
            phi_tx[k] = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, y_traj[k])))
            phi_tl[k] = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, y_traj[k])))
            mu_h[k] = self.mu_max_per_h * phi_tl[k]

        return ClosedLoopTrajectorySet(
            t_grid_min=np.asarray(t_grid_min, dtype=np.float64),
            species=y_traj[None, :, :self.n_plant],
            phi_tx=phi_tx[None, :],
            phi_tl=phi_tl[None, :],
            mu_per_h=mu_h[None, :],
            ctrl_species=y_traj[None, :, self.n_plant:],
            metadata={"solver": "BDF", "success": bool(sol.success)},
        )

    def simulate_trssa_single(
        self,
        t_grid_min: np.ndarray,
        rng_time: np.random.Generator,
        rng_rxn: np.random.Generator,
        params: Dict[str, float],
        comp: CompiledController,
        window_cache: _WindowCache,
        warmstart_x0: bool = True,
        delta: float = 0.12,
        max_events: int = 2_000_000,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        n_grid = len(t_grid_min)

        c0 = self._warmstart_ctrl_x0(comp) if warmstart_x0 else np.zeros(comp.n_nodes, dtype=np.float64)
        x = np.round(np.maximum(np.concatenate([self.plant.x0, c0]), 0.0)).astype(np.float64)

        sp_out = np.zeros((n_grid, self.n_plant), dtype=np.float64)
        ctrl_out = np.zeros((n_grid, comp.n_nodes), dtype=np.float64)
        phi_tx_out = np.zeros(n_grid, dtype=np.float64)
        phi_tl_out = np.zeros(n_grid, dtype=np.float64)
        mu_out = np.zeros(n_grid, dtype=np.float64)

        t = float(t_grid_min[0])
        t_end = float(t_grid_min[-1])
        w_bounds = window_cache.bounds
        w_samples = window_cache.t_samples
        n_windows = len(w_bounds) - 1
        w_idx = 0
        while w_idx < n_windows - 1 and w_bounds[w_idx + 1] <= t:
            w_idx += 1

        def _record(grid_k: int) -> None:
            sp_out[grid_k] = x[:self.n_plant]
            ctrl_out[grid_k] = x[self.n_plant:]
            ptx = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x)))
            ptl = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x)))
            phi_tx_out[grid_k] = ptx
            phi_tl_out[grid_k] = ptl
            mu_out[grid_k] = self.mu_max_per_h * ptl

        _record(0)
        next_k = 1

        def _make_box(xv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            lo = np.floor((1.0 - delta) * xv)
            lo = np.where(xv > 0.0, np.maximum(0.0, np.minimum(lo, xv - 1.0)), 0.0)
            hi = np.ceil((1.0 + delta) * xv) + 2.0
            return lo, hi

        x_low, x_high = _make_box(x)
        a_upper = self._compute_trssa_upper_bounds(x_low, x_high, w_samples[w_idx], params, comp)
        a0_upper = float(np.sum(a_upper))
        bound_violations = 0
        events = 0

        while next_k < n_grid and events < max_events:
            t_win_end = float(w_bounds[w_idx + 1])

            if a0_upper <= 1e-15:
                t = t_win_end
                while next_k < n_grid and t_grid_min[next_k] <= t + 1e-12:
                    _record(next_k)
                    next_k += 1
                if t >= t_end - 1e-12:
                    break
                w_idx = min(w_idx + 1, n_windows - 1)
                x_low, x_high = _make_box(x)
                a_upper = self._compute_trssa_upper_bounds(x_low, x_high, w_samples[w_idx], params, comp)
                a0_upper = float(np.sum(a_upper))
                continue

            u1 = max(float(rng_time.random()), 1e-15)
            tau = -math.log(u1) / a0_upper
            t_next = t + tau

            if t_next >= t_win_end:
                t = t_win_end
                while next_k < n_grid and t_grid_min[next_k] <= t + 1e-12:
                    _record(next_k)
                    next_k += 1
                if t >= t_end - 1e-12:
                    break
                w_idx = min(w_idx + 1, n_windows - 1)
                x_low, x_high = _make_box(x)
                a_upper = self._compute_trssa_upper_bounds(x_low, x_high, w_samples[w_idx], params, comp)
                a0_upper = float(np.sum(a_upper))
                continue

            t = t_next
            while next_k < n_grid and t_grid_min[next_k] <= t:
                _record(next_k)
                next_k += 1
            if next_k >= n_grid:
                break

            # Select candidate reaction proportionally to a_upper
            target = float(rng_rxn.random()) * a0_upper
            cumsum = 0.0
            rxn_j = comp.total_rxns - 1
            for j in range(comp.total_rxns):
                cumsum += a_upper[j]
                if cumsum >= target:
                    rxn_j = j
                    break

            ptx = 1.0 / (1.0 + float(np.dot(comp.w_tx_ext, x)))
            ptl = 1.0 / (1.0 + float(np.dot(comp.w_tl_ext, x)))
            mu_h = self.mu_max_per_h * ptl
            a_true = self._eval_single_propensity_per_min(rxn_j, x, t, params, comp, ptx, ptl, mu_h)

            if a_true > a_upper[rxn_j]:
                bound_violations += 1
                a_upper[rxn_j] = 1.25 * a_true
                a0_upper = float(np.sum(a_upper))

            if float(rng_rxn.random()) * a_upper[rxn_j] <= a_true:
                events += 1
                out_of_box = False
                for s_i, coeff in comp.stoich_nz[rxn_j]:
                    nv = x[s_i] + coeff
                    if nv < 0.0:
                        nv = 0.0
                    x[s_i] = nv
                    if nv < x_low[s_i] or nv > x_high[s_i]:
                        out_of_box = True
                if out_of_box:
                    x_low, x_high = _make_box(x)
                    a_upper = self._compute_trssa_upper_bounds(x_low, x_high, w_samples[w_idx], params, comp)
                    a0_upper = float(np.sum(a_upper))

        while next_k < n_grid:
            _record(next_k)
            next_k += 1

        return sp_out, ctrl_out, phi_tx_out, phi_tl_out, mu_out, bound_violations

    def simulate_trssa_ensemble(
        self,
        circuit: Any,
        t_grid_min: np.ndarray,
        n_cells: int = 24,
        seed: int = 42,
        plant_uncertainty: float = 0.0,
        ctrl_uncertainty: float = 0.0,
        use_crn: bool = True,
        warmstart_x0: bool = True,
        max_window_dt_min: Optional[float] = None,
    ) -> ClosedLoopTrajectorySet:
        """
        Windowed CRN-tRSSA ensemble simulation.
        - Stage 4 uses plant_uncertainty=0.0, ctrl_uncertainty=0.0, use_crn=True.
        - Stage 5 uses spec.plant_param_uncertainty and spec.interface.library.ctrl_param_uncertainty.
        """
        t_grid = np.asarray(t_grid_min, dtype=np.float64)
        n_grid = len(t_grid)
        base_dict = normalize_circuit_dict(circuit)
        base_comp = self._compile_circuit(base_dict)

        cell_params = self.plant.sample_cell_parameters(
            n_cells=n_cells,
            seed=seed + 17,
            param_uncertainty=float(plant_uncertainty),
        )
        base_windows = self.plant._build_time_windows(
            t_grid,
            dict(self.spec.parameters),
            u_profile=None,
            max_window_dt_min=max_window_dt_min,
            legacy_single_window=False,
        )

        # Deterministic per-cell split RNG streams for CRN variance reduction
        ss = np.random.SeedSequence(int(seed))
        cell_seeds = ss.spawn(n_cells)
        ctrl_rng = np.random.default_rng(int(seed) + 31)

        sp_all = np.zeros((n_cells, n_grid, self.n_plant), dtype=np.float64)
        ctrl_all = np.zeros((n_cells, n_grid, base_comp.n_nodes), dtype=np.float64)
        phi_tx_all = np.zeros((n_cells, n_grid), dtype=np.float64)
        phi_tl_all = np.zeros((n_cells, n_grid), dtype=np.float64)
        mu_all = np.zeros((n_cells, n_grid), dtype=np.float64)
        total_violations = 0

        for i in range(n_cells):
            if use_crn:
                sub = cell_seeds[i].spawn(2)
                rng_time = np.random.default_rng(sub[0])
                rng_rxn = np.random.default_rng(sub[1])
            else:
                rng_time = np.random.default_rng(cell_seeds[i])
                rng_rxn = rng_time

            if ctrl_uncertainty > 0.0:
                c_dict_i = self._perturb_circuit_dict(base_dict, ctrl_rng, float(ctrl_uncertainty))
                comp_i = self._compile_circuit(c_dict_i)
            else:
                comp_i = base_comp

            sp_i, ct_i, ptx_i, ptl_i, mu_i, viol_i = self.simulate_trssa_single(
                t_grid_min=t_grid,
                rng_time=rng_time,
                rng_rxn=rng_rxn,
                params=cell_params[i],
                comp=comp_i,
                window_cache=base_windows,
                warmstart_x0=warmstart_x0,
            )
            sp_all[i] = sp_i
            ctrl_all[i] = ct_i
            phi_tx_all[i] = ptx_i
            phi_tl_all[i] = ptl_i
            mu_all[i] = mu_i
            total_violations += viol_i

        return ClosedLoopTrajectorySet(
            t_grid_min=t_grid,
            species=sp_all,
            phi_tx=phi_tx_all,
            phi_tl=phi_tl_all,
            mu_per_h=mu_all,
            ctrl_species=ctrl_all,
            metadata={
                "solver": "tRSSA",
                "n_cells": int(n_cells),
                "seed": int(seed),
                "use_crn": bool(use_crn),
                "plant_uncertainty": float(plant_uncertainty),
                "ctrl_uncertainty": float(ctrl_uncertainty),
                "n_windows": len(base_windows.bounds) - 1,
                "bound_violations": int(total_violations),
            },
        )

    # Backward-compatible alias for Stage 5 callers
    def simulate_rssa_ensemble(
        self,
        circuit: Any,
        t_grid_min: np.ndarray,
        n_cells: int = 24,
        seed: int = 42,
        plant_uncertainty: float = 0.0,
        ctrl_uncertainty: float = 0.0,
        use_crn: bool = True,
        warmstart_x0: bool = True,
        max_window_dt_min: Optional[float] = None,
    ) -> ClosedLoopTrajectorySet:
        return self.simulate_trssa_ensemble(
            circuit=circuit,
            t_grid_min=t_grid_min,
            n_cells=n_cells,
            seed=seed,
            plant_uncertainty=plant_uncertainty,
            ctrl_uncertainty=ctrl_uncertainty,
            use_crn=use_crn,
            warmstart_x0=warmstart_x0,
            max_window_dt_min=max_window_dt_min,
        )
