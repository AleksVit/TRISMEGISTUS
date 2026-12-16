#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 3: EVOLVE_ISLAND

Two-level structural + continuous simulated annealing over dual-timescale genetic
controllers (fast sRNA regulators + slow transcription factors) with fractional Hill
cooperativity n in [1.2, 3.8], RNase E / Hfq saturation, strict I/O port rules,
and full support for design_mode in {'synthesize', 'scaffold', 'retune', 'evaluate'}.

Cascade evaluation funnel:
  1. Stage 3.1: Coupled Plant+Controller ODE + finite-difference Jacobian stability check.
  2. Stage 3.2: Fast exact RSSA scouting on K_scout stochastic cells.
  3. Stage 3.3: Robust Monte Carlo audit on K_audit cells with simultaneous plant (±20%)
                and controller (±15%) parameter uncertainty and CVaR_0.25 tail scoring.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.sim_kernels import PlantSimulator, compute_host_bus
from lib.spec import ProblemSpec, SafeFormula


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evolve genetic controller topologies and parameters on an isolated island."
    )
    parser.add_argument("--spec", required=True, help="Path to validated_spec.json.")
    parser.add_argument("--oracle", required=True, help="Path to oracle_profile.json.")
    parser.add_argument("--corridors", required=True, help="Path to calibrated_corridors.json.")
    parser.add_argument(
        "--branch",
        required=True,
        choices=["branch_a_low_burden", "branch_b_strict_noise"],
        help="Optimization branch name.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Island random seed.")
    parser.add_argument("--sa-steps", type=int, default=120, help="Simulated annealing iterations.")
    parser.add_argument("--k-scout", type=int, default=4, help="Stage 3.2 RSSA scout cell count.")
    parser.add_argument("--k-audit", type=int, default=48, help="Stage 3.3 robust RSSA audit cell count.")
    parser.add_argument("--plant-uncertainty", type=float, default=0.20, help="Host/plant parameter spread.")
    parser.add_argument("--ctrl-uncertainty", type=float, default=0.15, help="Controller part parameter spread.")
    parser.add_argument("--out", required=True, help="Output candidate archive JSON path.")
    return parser.parse_args()


# =============================================================================
# 1. CONTROLLER GENOME REPRESENTATION (DUAL-TIMESCALE: sRNA + PROTEINS)
# =============================================================================

@dataclass
class ControllerNode:
    id: str
    family: str                       # 'srna' | 'protein'
    tau_min: float                    # Characteristic lifetime/inertia (min)
    alpha_0: float                    # Basal transcription rate (molecules/h)
    alpha_max: float                  # Maximal regulated transcription rate (molecules/h)
    w_tx: float                       # RNAP load per molecule
    w_tl: float                       # Ribosome load per molecule (0.0 for sRNA)
    lock: str = "none"                # 'none' | 'topology' | 'all'
    part_id: Optional[str] = None
    tf_family: Optional[str] = None


@dataclass
class RegulatoryEdge:
    source: str                       # Plant sensor name (e.g. 'Stress') or controller node id ('C0')
    target: str                       # Controller node id ('C0') or actuator label ('act:0')
    mode: str                         # 'activate' | 'repress'
    k_half: float                     # Half-saturation threshold (molecules)
    hill_n: float                     # Fractional Hill coefficient in [n_min, n_max]
    lock: str = "none"                # 'none' | 'topology' | 'all'
    part_id: Optional[str] = None


@dataclass
class ControllerCircuit:
    nodes: List[ControllerNode]
    edges: List[RegulatoryEdge]

    def clone(self) -> "ControllerCircuit":
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
            "complexity": len(self.nodes) + 0.5 * len(self.edges),
        }


# =============================================================================
# 2. COUPLED PLANT + CONTROLLER SIMULATOR (ODE + EXACT DISCRETE RSSA)
# =============================================================================

class ClosedLoopSimulator:
    """
    Simulates the coupled Plant + Controller system both deterministically (ODE + Jacobian)
    and stochastically (exact discrete RSSA with RNase E saturation on sRNA pools).
    """

    def __init__(self, spec: ProblemSpec, plant_sim: PlantSimulator):
        self.spec = spec
        self.plant = plant_sim
        self.n_plant = plant_sim.n_species
        self.sp_idx = spec.species_index()
        self.sensor_names = list(spec.interface.sensors)
        self.n_actuators = plant_sim.n_actuators
        self.k_rnase = float(spec.host.k_rnase_saturation)
        self.mu_max_per_h = float(spec.host.mu_max)

    def _compile_circuit(self, circuit: ControllerCircuit) -> Dict[str, Any]:
        n_nodes = len(circuit.nodes)
        node_idx = {node.id: self.n_plant + i for i, node in enumerate(circuit.nodes)}

        w_tx_ext = np.concatenate([
            self.plant.w_tx,
            np.array([n.w_tx for n in circuit.nodes], dtype=np.float64),
        ])
        w_tl_ext = np.concatenate([
            self.plant.w_tl,
            np.array([n.w_tl for n in circuit.nodes], dtype=np.float64),
        ])
        x0_ext = np.concatenate([
            self.plant.x0,
            np.array([
                max(0.0, (n.alpha_0 / 60.0) / max(np.log(2.0) / n.tau_min, 1e-4))
                for n in circuit.nodes
            ], dtype=np.float64),
        ])

        is_srna = np.array([n.family == "srna" for n in circuit.nodes], dtype=bool)
        gamma_per_min = np.array([np.log(2.0) / max(n.tau_min, 0.5) for n in circuit.nodes], dtype=np.float64)
        alpha_0_min = np.array([n.alpha_0 / 60.0 for n in circuit.nodes], dtype=np.float64)
        alpha_max_min = np.array([n.alpha_max / 60.0 for n in circuit.nodes], dtype=np.float64)

        node_in_edges: List[List[Tuple[int, str, float, float]]] = [[] for _ in range(n_nodes)]
        act_in_edges: List[List[Tuple[int, str, float, float]]] = [[] for _ in range(self.n_actuators)]

        for edge in circuit.edges:
            if edge.source in self.sp_idx:
                src_i = self.sp_idx[edge.source]
            elif edge.source in node_idx:
                src_i = node_idx[edge.source]
            else:
                continue

            if edge.target.startswith("act:"):
                act_i = int(edge.target.split(":")[1])
                if 0 <= act_i < self.n_actuators:
                    act_in_edges[act_i].append((src_i, edge.mode, edge.k_half, edge.hill_n))
            elif edge.target in node_idx:
                dst_i = node_idx[edge.target] - self.n_plant
                node_in_edges[dst_i].append((src_i, edge.mode, edge.k_half, edge.hill_n))

        return {
            "n_nodes": n_nodes,
            "w_tx": w_tx_ext,
            "w_tl": w_tl_ext,
            "x0": x0_ext,
            "is_srna": is_srna,
            "gamma_min": gamma_per_min,
            "alpha_0_min": alpha_0_min,
            "alpha_max_min": alpha_max_min,
            "node_in_edges": node_in_edges,
            "act_in_edges": act_in_edges,
        }

    def _eval_controller_signals(
        self,
        x_ext: np.ndarray,
        comp: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes:
          - node_drive: multiplicative promoter factor in [0, 1] for each controller node
          - u_vec: actuator command vector in [0, 1]^n_actuators (noisy-OR combination)
        """
        n_nodes = comp["n_nodes"]
        node_drive = np.ones(n_nodes, dtype=np.float64)
        for i in range(n_nodes):
            edges = comp["node_in_edges"][i]
            if not edges:
                node_drive[i] = 0.0
                continue
            prod = 1.0
            for src_i, mode, k_half, hill_n in edges:
                val = max(float(x_ext[src_i]), 0.0)
                ratio = (val / max(k_half, 1e-6)) ** hill_n
                h_act = ratio / (1.0 + ratio)
                prod *= h_act if mode == "activate" else (1.0 - h_act)
            node_drive[i] = prod

        u_vec = np.zeros(self.n_actuators, dtype=np.float64)
        for a in range(self.n_actuators):
            edges = comp["act_in_edges"][a]
            if not edges:
                u_vec[a] = 0.0
                continue
            complement = 1.0
            for src_i, mode, k_half, hill_n in edges:
                val = max(float(x_ext[src_i]), 0.0)
                ratio = (val / max(k_half, 1e-6)) ** hill_n
                h_act = ratio / (1.0 + ratio)
                sig = h_act if mode == "activate" else (1.0 - h_act)
                complement *= 1.0 - sig
            u_vec[a] = float(np.clip(1.0 - complement, 0.0, 1.0))

        return node_drive, u_vec

    def _coupled_rhs(
        self,
        t_min: float,
        x_ext: np.ndarray,
        params: Dict[str, float],
        comp: Dict[str, Any],
    ) -> np.ndarray:
        x_pos = np.maximum(x_ext, 0.0)
        n_nodes = comp["n_nodes"]

        load_tx = float(np.dot(comp["w_tx"], x_pos))
        load_tl = float(np.dot(comp["w_tl"], x_pos))
        phi_tx = 1.0 / (1.0 + load_tx)
        phi_tl = 1.0 / (1.0 + load_tl)
        mu_per_h = self.mu_max_per_h * phi_tl
        mu_per_min = mu_per_h / 60.0

        node_drive, u_vec = self._eval_controller_signals(x_pos, comp)

        plant_props = np.zeros(self.plant.total_rxns, dtype=np.float64)
        x_plant = x_pos[: self.n_plant]
        for j, fn in enumerate(self.plant.rate_fns):
            val_h = float(fn(x_plant, t_min, params, phi_tx, phi_tl, mu_per_h))
            plant_props[j] = max(val_h, 0.0) / 60.0

        for act_idx, mode, r_i in self.plant.rxn_actuators:
            u_val = u_vec[act_idx]
            if mode == "repress":
                plant_props[r_i] *= max(0.0, 1.0 - u_val)
            elif mode == "activate":
                plant_props[r_i] *= 1.0 + self.plant.ACTIVATE_GAIN * u_val

        for m_idx, (act_idx, s_i, k_max_min) in enumerate(self.plant.srna_actuators):
            plant_props[self.plant.n_plant_rxns + m_idx] = k_max_min * u_vec[act_idx] * x_plant[s_i]

        dx_plant = self.plant.stoich @ plant_props

        dx_ctrl = np.zeros(n_nodes, dtype=np.float64)
        if n_nodes > 0:
            x_ctrl = x_pos[self.n_plant :]
            srna_total = float(np.sum(x_ctrl[comp["is_srna"]])) if np.any(comp["is_srna"]) else 0.0
            rnase_sat_denom = 1.0 + srna_total / self.k_rnase

            for i in range(n_nodes):
                rate_tx = comp["alpha_0_min"][i] + (
                    comp["alpha_max_min"][i] - comp["alpha_0_min"][i]
                ) * node_drive[i]
                if comp["is_srna"][i]:
                    prod = rate_tx * phi_tx
                    deg = (comp["gamma_min"][i] / rnase_sat_denom + mu_per_min) * x_ctrl[i]
                else:
                    prod = rate_tx * phi_tx * phi_tl
                    deg = (comp["gamma_min"][i] + mu_per_min) * x_ctrl[i]
                dx_ctrl[i] = prod - deg

        dx = np.concatenate([dx_plant, dx_ctrl])
        dx = np.where((x_ext <= 0.0) & (dx < 0.0), 0.0, dx)
        return dx

    def simulate_ode_with_stability(
        self,
        circuit: ControllerCircuit,
        t_grid_min: np.ndarray,
        params: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, Optional[Dict[str, np.ndarray]]]:
        """
        Stage 3.1: Solves coupled ODE and checks local Jacobian eigenvalue stability
        and boundedness at the end of the trajectory.
        """
        p = dict(self.spec.parameters)
        if params:
            p.update(params)
        comp = self._compile_circuit(circuit)

        try:
            sol = solve_ivp(
                lambda t, x: self._coupled_rhs(t, x, p, comp),
                t_span=(float(t_grid_min[0]), float(t_grid_min[-1])),
                y0=comp["x0"].copy(),
                t_eval=t_grid_min,
                method="LSODA",
                rtol=1e-5,
                atol=1e-7,
            )
        except Exception:
            return False, None

        if not sol.success or not np.all(np.isfinite(sol.y)):
            return False, None

        traj = np.maximum(sol.y.T, 0.0)
        if np.max(traj) > 1e7:
            return False, None

        x_end = traj[-1].copy()
        t_end = float(t_grid_min[-1])
        dim = len(x_end)
        jac = np.zeros((dim, dim), dtype=np.float64)
        f0 = self._coupled_rhs(t_end, x_end, p, comp)
        for j in range(dim):
            eps = 1e-4 * max(abs(x_end[j]), 1.0)
            x_pert = x_end.copy()
            x_pert[j] += eps
            f1 = self._coupled_rhs(t_end, x_pert, p, comp)
            jac[:, j] = (f1 - f0) / eps

        eigvals = np.linalg.eigvals(jac)
        max_real_eig = float(np.max(np.real(eigvals)))
        if max_real_eig > 0.02:
            return False, None

        n_grid = len(t_grid_min)
        phi_tx = np.empty(n_grid, dtype=np.float64)
        phi_tl = np.empty(n_grid, dtype=np.float64)
        for k in range(n_grid):
            ptx, ptl, _ = compute_host_bus(traj[k], comp["w_tx"], comp["w_tl"], self.mu_max_per_h / 60.0)
            phi_tx[k] = ptx
            phi_tl[k] = ptl

        return True, {
            "species": traj[None, :, :],
            "phi_tx": phi_tx[None, :],
            "phi_tl": phi_tl[None, :],
            "max_real_eig": np.array([max_real_eig]),
        }

    def simulate_rssa_ensemble(
        self,
        circuit: ControllerCircuit,
        t_grid_min: np.ndarray,
        n_cells: int,
        seed: int,
        plant_uncertainty: float = 0.0,
        ctrl_uncertainty: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        Stage 3.2 & 3.3: Exact discrete RSSA simulation of coupled Plant + Controller
        with optional per-cell parameter randomization for both host and controller parts.
        """
        rng = np.random.default_rng(seed)
        n_grid = len(t_grid_min)
        n_nodes = len(circuit.nodes)
        total_sp = self.n_plant + n_nodes

        all_species = np.zeros((n_cells, n_grid, total_sp), dtype=np.float64)
        all_phi_tx = np.zeros((n_cells, n_grid), dtype=np.float64)
        all_phi_tl = np.zeros((n_cells, n_grid), dtype=np.float64)

        n_lo, n_hi = self.spec.interface.library.hill_n_bounds

        for c in range(n_cells):
            cell_params = dict(self.spec.parameters)
            if plant_uncertainty > 0.0:
                for k, v in cell_params.items():
                    cell_params[k] = v * float(rng.uniform(1.0 - plant_uncertainty, 1.0 + plant_uncertainty))

            cell_circuit = circuit.clone()
            if ctrl_uncertainty > 0.0:
                for node in cell_circuit.nodes:
                    node.alpha_0 *= float(rng.uniform(1.0 - ctrl_uncertainty, 1.0 + ctrl_uncertainty))
                    node.alpha_max *= float(rng.uniform(1.0 - ctrl_uncertainty, 1.0 + ctrl_uncertainty))
                    node.tau_min *= float(rng.uniform(1.0 - ctrl_uncertainty, 1.0 + ctrl_uncertainty))
                for edge in cell_circuit.edges:
                    edge.k_half *= float(rng.uniform(1.0 - ctrl_uncertainty, 1.0 + ctrl_uncertainty))
                    n_pert = edge.hill_n * float(rng.uniform(1.0 - 0.5 * ctrl_uncertainty, 1.0 + 0.5 * ctrl_uncertainty))
                    edge.hill_n = float(np.clip(n_pert, n_lo, n_hi))

            comp = self._compile_circuit(cell_circuit)
            sp_c, ptx_c, ptl_c = self._simulate_rssa_single_cell(t_grid_min, rng, cell_params, comp)
            all_species[c] = sp_c
            all_phi_tx[c] = ptx_c
            all_phi_tl[c] = ptl_c

        return {
            "species": all_species,
            "phi_tx": all_phi_tx,
            "phi_tl": all_phi_tl,
        }

    def _simulate_rssa_single_cell(
        self,
        t_grid_min: np.ndarray,
        rng: np.random.Generator,
        params: Dict[str, float],
        comp: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_grid = len(t_grid_min)
        n_nodes = comp["n_nodes"]
        total_sp = self.n_plant + n_nodes
        total_rxns = self.plant.total_rxns + 2 * n_nodes

        stoich_ext = np.zeros((total_sp, total_rxns), dtype=np.float64)
        stoich_ext[: self.n_plant, : self.plant.total_rxns] = np.round(self.plant.stoich)
        for i in range(n_nodes):
            stoich_ext[self.n_plant + i, self.plant.total_rxns + 2 * i] = 1.0
            stoich_ext[self.n_plant + i, self.plant.total_rxns + 2 * i + 1] = -1.0

        traj = np.zeros((n_grid, total_sp), dtype=np.float64)
        phi_tx_arr = np.zeros(n_grid, dtype=np.float64)
        phi_tl_arr = np.zeros(n_grid, dtype=np.float64)

        x = np.round(comp["x0"]).astype(np.float64)
        t = float(t_grid_min[0])
        t_end = float(t_grid_min[-1])

        traj[0] = x
        p_tx, p_tl, mu_min = compute_host_bus(x, comp["w_tx"], comp["w_tl"], self.mu_max_per_h / 60.0)
        phi_tx_arr[0] = p_tx
        phi_tl_arr[0] = p_tl
        next_grid_idx = 1

        need_bounds = True
        x_low = np.zeros(total_sp, dtype=np.float64)
        x_high = np.zeros(total_sp, dtype=np.float64)
        a_bar = np.zeros(total_rxns, dtype=np.float64)
        a0_bar = 0.0
        u_one = np.ones(self.n_actuators, dtype=np.float64)

        while t < t_end and next_grid_idx < n_grid:
            if need_bounds:
                x_low = np.maximum(0.0, np.floor(0.85 * x) - 2.0)
                x_high = np.ceil(1.15 * x) + 3.0

                a_bar[: self.plant.total_rxns] = self.plant._compute_rssa_upper_bounds(
                    x_low[: self.n_plant], x_high[: self.n_plant], t, params, u_upper=u_one
                )

                if n_nodes > 0:
                    load_tx_min = float(np.dot(comp["w_tx"], x_low))
                    load_tl_min = float(np.dot(comp["w_tl"], x_low))
                    phi_tx_max = 1.0 / (1.0 + load_tx_min)
                    phi_tl_max = 1.0 / (1.0 + load_tl_min)
                    mu_max_box = (self.mu_max_per_h / 60.0) * phi_tl_max

                    srna_low = float(np.sum(x_low[self.n_plant :][comp["is_srna"]])) if np.any(comp["is_srna"]) else 0.0
                    rnase_denom_min = 1.0 + srna_low / self.k_rnase

                    for i in range(n_nodes):
                        hi_rate = max(comp["alpha_0_min"][i], comp["alpha_max_min"][i])
                        if comp["is_srna"][i]:
                            a_bar[self.plant.total_rxns + 2 * i] = hi_rate * phi_tx_max
                            a_bar[self.plant.total_rxns + 2 * i + 1] = (
                                comp["gamma_min"][i] / rnase_denom_min + mu_max_box
                            ) * x_high[self.n_plant + i]
                        else:
                            a_bar[self.plant.total_rxns + 2 * i] = hi_rate * phi_tx_max * phi_tl_max
                            a_bar[self.plant.total_rxns + 2 * i + 1] = (
                                comp["gamma_min"][i] + mu_max_box
                            ) * x_high[self.n_plant + i]

                a0_bar = float(np.sum(a_bar))
                need_bounds = False

            if a0_bar <= 1e-15:
                while next_grid_idx < n_grid:
                    traj[next_grid_idx] = x
                    phi_tx_arr[next_grid_idx] = p_tx
                    phi_tl_arr[next_grid_idx] = p_tl
                    next_grid_idx += 1
                break

            r1 = max(float(rng.random()), 1e-16)
            tau = -np.log(r1) / a0_bar
            t_next = t + tau

            while next_grid_idx < n_grid and t_grid_min[next_grid_idx] <= t_next:
                traj[next_grid_idx] = x
                p_tx, p_tl, mu_min = compute_host_bus(x, comp["w_tx"], comp["w_tl"], self.mu_max_per_h / 60.0)
                phi_tx_arr[next_grid_idx] = p_tx
                phi_tl_arr[next_grid_idx] = p_tl
                next_grid_idx += 1

            t = t_next
            if t >= t_end or next_grid_idx >= n_grid:
                break

            r2 = float(rng.random()) * a0_bar
            cum = 0.0
            cand_j = total_rxns - 1
            for j in range(total_rxns):
                cum += a_bar[j]
                if cum >= r2:
                    cand_j = j
                    break

            p_tx, p_tl, mu_min = compute_host_bus(x, comp["w_tx"], comp["w_tl"], self.mu_max_per_h / 60.0)
            node_drive, u_vec = self._eval_controller_signals(x, comp)

            if cand_j < self.plant.total_rxns:
                a_exact = self.plant._eval_single_propensity_per_min(
                    cand_j, x[: self.n_plant], t, params, u_vec, p_tx, p_tl, mu_min * 60.0
                )
            else:
                rel = cand_j - self.plant.total_rxns
                node_i = rel // 2
                is_deg = (rel % 2) == 1
                if not is_deg:
                    rate_tx = comp["alpha_0_min"][node_i] + (
                        comp["alpha_max_min"][node_i] - comp["alpha_0_min"][node_i]
                    ) * node_drive[node_i]
                    a_exact = rate_tx * p_tx if comp["is_srna"][node_i] else rate_tx * p_tx * p_tl
                else:
                    if comp["is_srna"][node_i]:
                        srna_tot = float(np.sum(x[self.n_plant :][comp["is_srna"]]))
                        a_exact = (
                            comp["gamma_min"][node_i] / (1.0 + srna_tot / self.k_rnase) + mu_min
                        ) * x[self.n_plant + node_i]
                    else:
                        a_exact = (comp["gamma_min"][node_i] + mu_min) * x[self.n_plant + node_i]

            if a_exact > a_bar[cand_j]:
                a_bar[cand_j] = 1.25 * a_exact
                a0_bar = float(np.sum(a_bar))

            r3 = float(rng.random()) * a_bar[cand_j]
            if r3 <= a_exact:
                x_cand = x + stoich_ext[:, cand_j]
                if np.all(x_cand >= 0.0):
                    x = x_cand
                    if np.any(x < x_low) or np.any(x > x_high):
                        need_bounds = True

        return traj, phi_tx_arr, phi_tl_arr


# =============================================================================
# 3. BRANCH-AWARE OBJECTIVE FUNCTIONAL (CORRIDORS + CVaR + HOST BURDEN)
# =============================================================================

class BranchLossEvaluator:
    """Evaluates continuous-time corridor tracking, safety ceilings, host burden, and CVaR."""

    def __init__(self, spec: ProblemSpec, corridors_payload: Dict[str, Any], branch: str):
        self.spec = spec
        self.branch = branch
        self.branch_cfg = corridors_payload["branches"][branch]
        self.t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
        self.sp_idx = spec.species_index()

        allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}
        self.compiled_targets: List[Dict[str, Any]] = []
        for tgt in spec.objective.targets:
            t_cfg = self.branch_cfg["targets"][tgt.name]
            self.compiled_targets.append({
                "name": tgt.name,
                "formula": SafeFormula(tgt.observable, allowed, context_label=tgt.name),
                "weight": float(t_cfg["weight"]),
                "center": np.asarray(t_cfg["center_traj"], dtype=np.float64),
                "delta": np.asarray(t_cfg["delta_traj"], dtype=np.float64),
                "lower": np.asarray(t_cfg["lower_traj"], dtype=np.float64),
                "upper": np.asarray(t_cfg["upper_traj"], dtype=np.float64),
            })

    def score_ensemble(
        self,
        circuit: ControllerCircuit,
        sim_data: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        species = sim_data["species"]
        phi_tx = sim_data["phi_tx"]
        phi_tl = sim_data["phi_tl"]
        n_cells, n_grid, _ = species.shape

        env: Dict[str, Any] = dict(self.spec.parameters)
        for name, idx in self.sp_idx.items():
            env[name] = species[:, :, idx]
        env["t"] = np.broadcast_to(self.t_grid_min[None, :], (n_cells, n_grid))
        env["phi_tx"] = phi_tx
        env["phi_tl"] = phi_tl
        env["mu"] = self.spec.host.mu_max * phi_tl

        cell_corridor_loss = np.zeros(n_cells, dtype=np.float64)
        corridor_viol_fractions: List[float] = []

        for t_item in self.compiled_targets:
            obs = np.asarray(t_item["formula"].evaluate(env), dtype=np.float64)
            if obs.ndim == 0:
                obs = np.full((n_cells, n_grid), float(obs))

            lower = t_item["lower"][None, :]
            upper = t_item["upper"][None, :]
            center = t_item["center"][None, :]
            delta = np.maximum(t_item["delta"][None, :], 1e-6)

            below = np.maximum(0.0, lower - obs)
            above = np.maximum(0.0, obs - upper)
            outside = (below + above) / delta
            inside_tiebreak = 0.04 * (((obs - center) / delta) ** 2)

            cell_err = np.mean((outside ** 2) + inside_tiebreak, axis=1)
            cell_corridor_loss += t_item["weight"] * cell_err
            corridor_viol_fractions.append(float(np.mean((obs < lower) | (obs > upper))))

        cell_safety_loss = np.zeros(n_cells, dtype=np.float64)
        safety_viol_fractions: List[float] = []
        for sp_name, ceil_val in self.spec.objective.safety_ceilings.items():
            vals = species[:, :, self.sp_idx[sp_name]]
            excess = np.maximum(0.0, (vals - ceil_val) / ceil_val)
            cell_safety_loss += np.mean(excess ** 2, axis=1)
            safety_viol_fractions.append(float(np.mean(vals > ceil_val)))

        rib_floor = float(self.spec.objective.min_free_ribosomes)
        rib_deficit = np.maximum(0.0, (rib_floor - phi_tl) / max(rib_floor, 0.1))
        cell_rib_loss = np.mean(rib_deficit ** 2, axis=1)
        rib_viol_frac = float(np.mean(phi_tl < rib_floor))

        cell_res_loss = np.mean((1.0 - phi_tx) + (1.0 - phi_tl), axis=1)

        w_corr = float(self.branch_cfg["w_corridor"])
        w_safe = float(self.branch_cfg["w_safety"])
        w_rib = float(self.branch_cfg["w_ribosome"])
        w_res = float(self.branch_cfg["w_resource"])
        w_cvar = float(self.branch_cfg["w_cvar"])
        w_comp = float(self.branch_cfg["w_complexity"])

        cell_total = (
            w_corr * cell_corridor_loss
            + w_safe * cell_safety_loss
            + w_rib * cell_rib_loss
            + w_res * cell_res_loss
        )

        mean_cost = float(np.mean(cell_total))
        k_tail = max(1, int(np.ceil(0.25 * n_cells)))
        worst_cells = np.sort(cell_total)[-k_tail:]
        cvar_25 = float(np.mean(worst_cells))
        tail_excess = max(0.0, cvar_25 - mean_cost)

        complexity = len(circuit.nodes) + 0.5 * len(circuit.edges)
        total_loss = mean_cost + w_cvar * tail_excess + w_comp * complexity

        return {
            "total_loss": float(total_loss),
            "mean_cell_cost": mean_cost,
            "cvar_25": cvar_25,
            "tail_excess": float(tail_excess),
            "corridor_loss": float(np.mean(cell_corridor_loss)),
            "corridor_viol_fraction": float(np.mean(corridor_viol_fractions)) if corridor_viol_fractions else 0.0,
            "safety_loss": float(np.mean(cell_safety_loss)),
            "safety_viol_fraction": float(np.max(safety_viol_fractions)) if safety_viol_fractions else 0.0,
            "ribosome_loss": float(np.mean(cell_rib_loss)),
            "ribosome_viol_fraction": rib_viol_frac,
            "mean_phi_tx": float(np.mean(phi_tx)),
            "mean_phi_tl": float(np.mean(phi_tl)),
            "resource_burden": float(np.mean(cell_res_loss)),
            "complexity": float(complexity),
        }


# =============================================================================
# 4. STRUCTURAL + CONTINUOUS SIMULATED ANNEALING MUTATOR
# =============================================================================

class CircuitMutator:
    """
    Generates and mutates valid dual-timescale controller circuits respecting:
      - biophysical port rules & sRNA single-target constraint;
      - design_mode ('synthesize' | 'scaffold' | 'retune' | 'evaluate');
      - per-node and per-edge lock levels ('none' | 'topology' | 'all').
    """

    def __init__(self, spec: ProblemSpec, oracle_payload: Dict[str, Any], rng: np.random.Generator):
        self.spec = spec
        self.rng = rng
        self.lib = spec.interface.library
        self.design_mode = str(getattr(spec.interface, "design_mode", "synthesize"))
        self.controller_seed = getattr(spec.interface, "controller", None)
        self.sensors = list(spec.interface.sensors)
        self.active_actuators = list(spec.active_actuators())
        self.n_actuators = len(self.active_actuators)

        oracle_sp = oracle_payload.get("oracle_rssa", {}).get("species", {})
        self.scales: Dict[str, float] = {}
        for s in spec.species:
            if s.name in self.sensors:
                sp_stat = oracle_sp.get(s.name, {})
                fallback = max(s.x0 * 10.0, 50.0)
                self.scales[s.name] = max(float(sp_stat.get("scale", fallback)), 5.0)

        self.allowed_families: List[str] = []
        if self.lib.allow_srna:
            self.allowed_families.append("srna")
        if self.lib.allow_proteins:
            self.allowed_families.append("protein")

        self.actuator_compatible_families: List[str] = [
            fam for fam in self.allowed_families if self._family_compatible_actuators(fam)
        ]
        if (
            self.design_mode in ("synthesize", "scaffold")
            and not self.lib.direct_sensor_actuation
            and not self.actuator_compatible_families
        ):
            raise ValueError(
                "No allowed node family is biophysically compatible with active actuators "
                "(srna requires 'srna_degrade'; protein requires 'repress'/'activate')."
            )

    def _family_compatible_actuators(self, family: str) -> List[int]:
        if family == "srna":
            return [i for i, a in enumerate(self.active_actuators) if a.mode == "srna_degrade"]
        if family == "protein":
            return [i for i, a in enumerate(self.active_actuators) if a.mode in ("repress", "activate")]
        return []

    def _compatible_actuators(self, src: str, nodes: List[ControllerNode]) -> List[int]:
        if src in self.sensors:
            return list(range(self.n_actuators)) if self.lib.direct_sensor_actuation else []
        src_node = next((n for n in nodes if n.id == src), None)
        if src_node is None:
            return []
        return self._family_compatible_actuators(src_node.family)

    def _is_valid_edge(
        self,
        src: str,
        dst: str,
        edge_mode: str,
        nodes: List[ControllerNode],
        existing_edges: Optional[List[RegulatoryEdge]] = None,
    ) -> bool:
        node_map = {n.id: n for n in nodes}
        src_node = node_map.get(src)
        dst_node = node_map.get(dst)

        # Self-autoregulation (C_i -> C_i): biophysically valid only for transcription factor proteins
        if src == dst:
            return src_node is not None and src_node.family == "protein"

        # Single-target constraint for sRNAs: one antisense seed sequence binds at most one target mRNA
        if src_node is not None and src_node.family == "srna" and existing_edges is not None:
            other_out = sum(1 for e in existing_edges if e.source == src and e.target != dst)
            if other_out >= 1:
                return False

        # Controller -> Plant actuator port rules
        if dst.startswith("act:"):
            act_idx = int(dst.split(":", 1)[1])
            if act_idx not in self._compatible_actuators(src, nodes):
                return False
            if edge_mode != "activate":
                return False
            return True

        # Internal controller -> controller edge rules
        if dst_node is not None and src_node is not None:
            if src_node.family == "srna":
                return dst_node.family == "protein" and edge_mode == "repress"

        return True

    def _sample_edge_mode(self, src: str, dst: str, nodes: List[ControllerNode]) -> str:
        if dst.startswith("act:"):
            return "activate"
        src_node = next((n for n in nodes if n.id == src), None)
        if src_node is not None and src_node.family == "srna":
            return "repress"
        return str(self.rng.choice(["activate", "repress"]))

    def prune_dead_nodes(self, circuit: ControllerCircuit) -> Optional[ControllerCircuit]:
        """
        Removes dead branches while protecting locked ('topology' / 'all') nodes & edges,
        enforces sRNA single-target out-degree, and verifies a closed-loop path.
        """
        if self.design_mode in ("evaluate", "retune"):
            return circuit.clone()

        locked_node_ids = {n.id for n in circuit.nodes if n.lock != "none"}
        locked_edges = [e for e in circuit.edges if e.lock != "none"]
        for le in locked_edges:
            if any(n.id == le.source for n in circuit.nodes):
                locked_node_ids.add(le.source)
            if any(n.id == le.target for n in circuit.nodes):
                locked_node_ids.add(le.target)

        act_targets = {e.target for e in circuit.edges if e.target.startswith("act:")}
        if not act_targets:
            return None

        # 1. Backward BFS from actuators to find all causally active controller nodes
        rev_adj: Dict[str, List[str]] = {}
        for e in circuit.edges:
            rev_adj.setdefault(e.target, []).append(e.source)

        visited_back = set(act_targets)
        queue = list(act_targets)
        while queue:
            curr = queue.pop()
            for prev in rev_adj.get(curr, []):
                if prev not in visited_back:
                    visited_back.add(prev)
                    queue.append(prev)

        alive_node_ids = {n.id for n in circuit.nodes if n.id in visited_back} | locked_node_ids
        if not self.lib.direct_sensor_actuation and len(alive_node_ids) == 0:
            return None

        kept_nodes = [n for n in circuit.nodes if n.id in alive_node_ids]
        valid_endpoints = set(self.sensors) | alive_node_ids | {f"act:{i}" for i in range(self.n_actuators)}
        kept_edges = [
            e for e in circuit.edges
            if e.lock != "none" or (e.source in valid_endpoints and e.target in valid_endpoints)
        ]

        # Enforce sRNA out-degree <= 1 invariant
        srna_ids = {n.id for n in kept_nodes if n.family == "srna"}
        for sid in srna_ids:
            out_edges = [e for e in kept_edges if e.source == sid]
            if len(out_edges) > 1:
                return None

        if not any(e.target.startswith("act:") for e in kept_edges):
            return None

        # 2. Forward BFS from sensors to guarantee at least one closed-loop sensor -> ... -> actuator path
        fwd_adj: Dict[str, List[str]] = {}
        for e in kept_edges:
            fwd_adj.setdefault(e.source, []).append(e.target)

        visited_fwd = set(self.sensors)
        f_queue = list(self.sensors)
        while f_queue:
            curr = f_queue.pop()
            for nxt in fwd_adj.get(curr, []):
                if nxt not in visited_fwd:
                    visited_fwd.add(nxt)
                    f_queue.append(nxt)

        if not any(ep.startswith("act:") for ep in visited_fwd):
            return None

        return ControllerCircuit(nodes=kept_nodes, edges=kept_edges)

    def _random_node(self, node_id: str, family: Optional[str] = None) -> ControllerNode:
        chosen = family if family is not None else str(self.rng.choice(self.allowed_families))
        if chosen == "srna":
            return ControllerNode(
                id=node_id,
                family="srna",
                tau_min=float(self.rng.uniform(2.0, 5.0)),
                alpha_0=float(self.rng.uniform(0.5, 10.0)),
                alpha_max=float(self.rng.uniform(80.0, 600.0)),
                w_tx=0.002,
                w_tl=0.0,
                lock="none",
            )
        return ControllerNode(
            id=node_id,
            family="protein",
            tau_min=float(self.rng.uniform(20.0, 45.0)),
            alpha_0=float(self.rng.uniform(0.2, 5.0)),
            alpha_max=float(self.rng.uniform(30.0, 250.0)),
            w_tx=0.004,
            w_tl=0.012,
            lock="none",
        )

    def _source_scale(self, src: str, nodes: List[ControllerNode]) -> float:
        if src in self.scales:
            return self.scales[src]
        for n in nodes:
            if n.id == src:
                ss = (n.alpha_max / 60.0) / max(np.log(2.0) / n.tau_min, 1e-4)
                return max(ss, 10.0)
        return 50.0

    def _random_edge(self, nodes: List[ControllerNode], existing: List[RegulatoryEdge]) -> Optional[RegulatoryEdge]:
        node_ids = [n.id for n in nodes]
        possible_sources = self.sensors + node_ids
        possible_targets = node_ids + [f"act:{a}" for a in range(self.n_actuators)]
        existing_pairs = {(e.source, e.target) for e in existing}

        n_lo, n_hi = self.lib.hill_n_bounds
        for _ in range(50):
            src = str(self.rng.choice(possible_sources))
            dst = str(self.rng.choice(possible_targets))
            if (src, dst) in existing_pairs:
                continue
            mode = self._sample_edge_mode(src, dst, nodes)
            if not self._is_valid_edge(src, dst, mode, nodes, existing):
                continue
            scale = self._source_scale(src, nodes)
            k_half = float(scale * (10.0 ** self.rng.uniform(-1.0, 0.3)))
            return RegulatoryEdge(
                source=src,
                target=dst,
                mode=mode,
                k_half=max(k_half, 1.0),
                hill_n=float(self.rng.uniform(n_lo, n_hi)),
                lock="none",
            )
        return None

    def seed_from_spec(self, jitter: bool = False) -> ControllerCircuit:
        """
        Instantiates a ControllerCircuit from `spec.interface.controller`.
        - Fills any unspecified parameters with biophysically scaled defaults.
        - In `retune` mode, automatically rescales unlocked K_half values when they
          fall far outside the target system's sensor/node concentration scale.
        - In `scaffold` mode, ensures a valid sensor -> ... -> actuator closed loop
          by appending free (`lock='none'`) edges if the scaffold is partial.
        """
        seed = self.controller_seed
        if seed is None:
            return self.random_circuit()

        n_lo, n_hi = self.lib.hill_n_bounds
        nodes: List[ControllerNode] = []

        for ns in seed.nodes:
            fam = ns.family
            if fam is None:
                fam = "protein" if "protein" in self.allowed_families else self.allowed_families[0]

            if fam == "srna":
                tau = ns.tau_min if ns.tau_min is not None else float(self.rng.uniform(2.0, 5.0))
                a0 = ns.alpha_0 if ns.alpha_0 is not None else float(self.rng.uniform(0.5, 10.0))
                amax = ns.alpha_max if ns.alpha_max is not None else float(self.rng.uniform(80.0, 600.0))
                w_tx = ns.w_tx if ns.w_tx is not None else 0.002
                w_tl = ns.w_tl if ns.w_tl is not None else 0.0
            else:
                tau = ns.tau_min if ns.tau_min is not None else float(self.rng.uniform(20.0, 45.0))
                a0 = ns.alpha_0 if ns.alpha_0 is not None else float(self.rng.uniform(0.2, 5.0))
                amax = ns.alpha_max if ns.alpha_max is not None else float(self.rng.uniform(30.0, 250.0))
                w_tx = ns.w_tx if ns.w_tx is not None else 0.004
                w_tl = ns.w_tl if ns.w_tl is not None else 0.012

            if jitter and ns.lock != "all":
                amax = float(np.clip(amax * np.exp(self.rng.normal(0.0, 0.35)), 5.0, 1200.0))
                a0 = float(np.clip(a0 * np.exp(self.rng.normal(0.0, 0.25)), 0.05, 30.0))
                if fam == "srna":
                    tau = float(np.clip(tau + self.rng.normal(0.0, 0.6), 2.0, 8.5))
                else:
                    tau = float(np.clip(tau + self.rng.normal(0.0, 4.0), 18.0, 60.0))

            nodes.append(
                ControllerNode(
                    id=ns.id,
                    family=fam,
                    tau_min=float(tau),
                    alpha_0=float(a0),
                    alpha_max=float(amax),
                    w_tx=float(w_tx),
                    w_tl=float(w_tl),
                    lock=ns.lock,
                    part_id=ns.part_id if (ns.lock == "all" or not jitter) else None,
                    tf_family=ns.tf_family,
                )
            )

        edges: List[RegulatoryEdge] = []
        for es in seed.edges:
            scale = self._source_scale(es.source, nodes)
            if es.k_half is None:
                k_val = max(float(scale * (10.0 ** self.rng.uniform(-0.8, 0.2))), 1.0)
            else:
                k_val = float(es.k_half)
                # Auto-rescale K_half when retuning a controller onto a system with a different concentration scale
                if self.design_mode == "retune" and es.lock != "all":
                    if k_val < 0.05 * scale or k_val > 10.0 * scale:
                        k_val = max(float(scale * (10.0 ** self.rng.uniform(-0.7, 0.1))), 1.0)
                    elif jitter:
                        k_val = max(1.0, k_val * float(np.exp(self.rng.normal(0.0, 0.45))))
                elif jitter and es.lock != "all":
                    k_val = max(1.0, k_val * float(np.exp(self.rng.normal(0.0, 0.35))))

            if es.hill_n is None:
                n_val = float(self.rng.uniform(n_lo, n_hi))
            else:
                n_val = float(np.clip(es.hill_n, n_lo, n_hi))
                if jitter and es.lock != "all":
                    n_val = float(np.clip(n_val + self.rng.normal(0.0, 0.35), n_lo, n_hi))

            edges.append(
                RegulatoryEdge(
                    source=es.source,
                    target=es.target,
                    mode=es.mode,
                    k_half=max(k_val, 1.0),
                    hill_n=n_val,
                    lock=es.lock,
                    part_id=es.part_id if (es.lock == "all" or not jitter) else None,
                )
            )

        # In scaffold mode, complete a partial user scaffold into a valid closed-loop circuit
        if self.design_mode == "scaffold":
            existing_pairs = {(e.source, e.target) for e in edges}

            # Ensure at least one sensor feeds the controller
            if not any(e.source in self.sensors for e in edges):
                src = str(self.rng.choice(self.sensors))
                dst = nodes[0].id if nodes else f"act:0"
                if (src, dst) not in existing_pairs:
                    mode = self._sample_edge_mode(src, dst, nodes)
                    if self._is_valid_edge(src, dst, mode, nodes, edges):
                        scale = self._source_scale(src, nodes)
                        edges.append(
                            RegulatoryEdge(
                                source=src,
                                target=dst,
                                mode=mode,
                                k_half=max(float(scale * self.rng.uniform(0.15, 0.85)), 1.0),
                                hill_n=float(self.rng.uniform(n_lo, n_hi)),
                                lock="none",
                            )
                        )
                        existing_pairs.add((src, dst))

            # Ensure at least one edge drives an actuator
            if not any(e.target.startswith("act:") for e in edges):
                compat_sources = [
                    n.id for n in nodes if self._compatible_actuators(n.id, nodes)
                ]
                if not compat_sources and self.lib.direct_sensor_actuation:
                    compat_sources = list(self.sensors)
                if not compat_sources and len(nodes) < self.lib.max_nodes and self.actuator_compatible_families:
                    used_ids = {n.id for n in nodes}
                    new_id = next(f"C{k}" for k in range(100) if f"C{k}" not in used_ids)
                    fam = str(self.rng.choice(self.actuator_compatible_families))
                    nodes.append(self._random_node(new_id, family=fam))
                    compat_sources = [new_id]

                if compat_sources:
                    act_src = str(self.rng.choice(compat_sources))
                    act_idx = int(self.rng.choice(self._compatible_actuators(act_src, nodes)))
                    scale = self._source_scale(act_src, nodes)
                    edges.append(
                        RegulatoryEdge(
                            source=act_src,
                            target=f"act:{act_idx}",
                            mode="activate",
                            k_half=max(float(scale * self.rng.uniform(0.15, 0.85)), 1.0),
                            hill_n=float(self.rng.uniform(n_lo, n_hi)),
                            lock="none",
                        )
                    )

            # On jittered restarts, optionally explore adding 1 free edge around the scaffold
            if jitter and len(edges) < self.lib.max_edges and self.rng.random() < 0.50:
                extra = self._random_edge(nodes, edges)
                if extra is not None:
                    edges.append(extra)

            pruned = self.prune_dead_nodes(ControllerCircuit(nodes=nodes, edges=edges))
            if pruned is not None:
                return pruned

        return ControllerCircuit(nodes=nodes, edges=edges)

    def initial_circuit(self, attempt_idx: int = 0) -> ControllerCircuit:
        """Returns an initial starting circuit appropriate for the configured design_mode."""
        if self.design_mode == "synthesize" or self.controller_seed is None:
            return self.random_circuit()
        return self.seed_from_spec(jitter=(attempt_idx > 0))

    def random_circuit(self) -> ControllerCircuit:
        for _ in range(25):
            if not self.allowed_families:
                n_nodes = 0
            else:
                min_nodes = 0 if self.lib.direct_sensor_actuation else 1
                max_init = max(min_nodes, min(2, self.lib.max_nodes))
                n_nodes = int(self.rng.integers(min_nodes, max_init + 1))

            nodes: List[ControllerNode] = []
            for i in range(n_nodes):
                if i == n_nodes - 1 and self.actuator_compatible_families:
                    fam = str(self.rng.choice(self.actuator_compatible_families))
                    nodes.append(self._random_node(f"C{i}", family=fam))
                else:
                    nodes.append(self._random_node(f"C{i}"))

            edges: List[RegulatoryEdge] = []
            n_lo, n_hi = self.lib.hill_n_bounds

            for n in nodes:
                src = str(self.rng.choice(self.sensors))
                scale = self._source_scale(src, nodes)
                edges.append(
                    RegulatoryEdge(
                        source=src,
                        target=n.id,
                        mode=str(self.rng.choice(["activate", "repress"])),
                        k_half=max(float(scale * self.rng.uniform(0.15, 0.85)), 1.0),
                        hill_n=float(self.rng.uniform(n_lo, n_hi)),
                        lock="none",
                    )
                )

            act_src = nodes[-1].id if nodes else str(self.rng.choice(self.sensors))
            compat_acts = self._compatible_actuators(act_src, nodes)
            act_idx = int(self.rng.choice(compat_acts))
            scale = self._source_scale(act_src, nodes)
            edges.append(
                RegulatoryEdge(
                    source=act_src,
                    target=f"act:{act_idx}",
                    mode="activate",
                    k_half=max(float(scale * self.rng.uniform(0.15, 0.85)), 1.0),
                    hill_n=float(self.rng.uniform(n_lo, n_hi)),
                    lock="none",
                )
            )

            if len(edges) < self.lib.max_edges and self.rng.random() < 0.65:
                extra = self._random_edge(nodes, edges)
                if extra is not None:
                    edges.append(extra)

            pruned = self.prune_dead_nodes(ControllerCircuit(nodes=nodes, edges=edges))
            if pruned is not None:
                return pruned

        raise RuntimeError("Failed to sample a valid closed-loop circuit matching interface constraints.")

    def _mutate_continuous(self, child: ControllerCircuit, allow_mode_flip: bool = True) -> None:
        """Mutates continuous kinetic parameters of unlocked ('none' / 'topology') nodes and edges."""
        n_lo, n_hi = self.lib.hill_n_bounds

        mutable_edges = [e for e in child.edges if e.lock != "all"]
        if mutable_edges:
            edge = mutable_edges[int(self.rng.integers(0, len(mutable_edges)))]
            edge.k_half = max(1.0, edge.k_half * float(np.exp(self.rng.normal(0.0, 0.35))))
            edge.hill_n = float(np.clip(edge.hill_n + self.rng.normal(0.0, 0.30), n_lo, n_hi))
            edge.part_id = None
            if allow_mode_flip and edge.lock == "none" and self.rng.random() < 0.15:
                new_mode = "repress" if edge.mode == "activate" else "activate"
                if self._is_valid_edge(edge.source, edge.target, new_mode, child.nodes, child.edges):
                    edge.mode = new_mode

        mutable_nodes = [n for n in child.nodes if n.lock != "all"]
        if mutable_nodes and self.rng.random() < 0.65:
            node = mutable_nodes[int(self.rng.integers(0, len(mutable_nodes)))]
            node.alpha_max = float(np.clip(node.alpha_max * np.exp(self.rng.normal(0.0, 0.30)), 5.0, 1200.0))
            node.alpha_0 = float(np.clip(node.alpha_0 * np.exp(self.rng.normal(0.0, 0.25)), 0.05, 30.0))
            node.part_id = None
            if node.family == "srna":
                node.tau_min = float(np.clip(node.tau_min + self.rng.normal(0.0, 0.5), 2.0, 8.5))
            else:
                node.tau_min = float(np.clip(node.tau_min + self.rng.normal(0.0, 3.0), 18.0, 60.0))

    def mutate(self, parent: ControllerCircuit) -> ControllerCircuit:
        child = parent.clone()

        if self.design_mode == "evaluate":
            return child

        if self.design_mode == "retune":
            self._mutate_continuous(child, allow_mode_flip=False)
            return child

        n_lo, n_hi = self.lib.hill_n_bounds
        roll = float(self.rng.random())

        if roll < 0.58:
            self._mutate_continuous(child, allow_mode_flip=True)

        elif roll < 0.74 and len(child.edges) < self.lib.max_edges:
            new_e = self._random_edge(child.nodes, child.edges)
            if new_e is not None:
                child.edges.append(new_e)

        elif roll < 0.86 and len(child.edges) > 1:
            act_edges = [e for e in child.edges if e.target.startswith("act:")]
            removable = [
                idx for idx, e in enumerate(child.edges)
                if e.lock == "none" and not (e.target.startswith("act:") and len(act_edges) <= 1)
            ]
            if removable:
                del child.edges[int(self.rng.choice(removable))]

        elif (
            roll < 0.94
            and self.allowed_families
            and len(child.nodes) < self.lib.max_nodes
            and len(child.edges) + 2 <= self.lib.max_edges
        ):
            used_ids = {n.id for n in child.nodes}
            new_id = next(f"C{k}" for k in range(100) if f"C{k}" not in used_ids)
            new_node = self._random_node(new_id)
            other_node_ids = [n.id for n in child.nodes]
            child.nodes.append(new_node)

            valid_in_sources = [
                s for s in (self.sensors + other_node_ids)
                if self._is_valid_edge(s, new_id, self._sample_edge_mode(s, new_id, child.nodes), child.nodes, child.edges)
            ]
            if valid_in_sources:
                in_src = str(self.rng.choice(valid_in_sources))
                in_mode = self._sample_edge_mode(in_src, new_id, child.nodes)
                in_scale = self._source_scale(in_src, child.nodes)
                child.edges.append(
                    RegulatoryEdge(
                        source=in_src,
                        target=new_id,
                        mode=in_mode,
                        k_half=max(float(in_scale * (10.0 ** self.rng.uniform(-1.0, 0.3))), 1.0),
                        hill_n=float(self.rng.uniform(n_lo, n_hi)),
                        lock="none",
                    )
                )

            compat_acts = [f"act:{a}" for a in self._compatible_actuators(new_id, child.nodes)]
            out_targets = [
                nid for nid in other_node_ids
                if self._is_valid_edge(new_id, nid, self._sample_edge_mode(new_id, nid, child.nodes), child.nodes, child.edges)
            ] + compat_acts
            if out_targets:
                out_dst = str(self.rng.choice(out_targets))
                out_mode = self._sample_edge_mode(new_id, out_dst, child.nodes)
                out_scale = self._source_scale(new_id, child.nodes)
                child.edges.append(
                    RegulatoryEdge(
                        source=new_id,
                        target=out_dst,
                        mode=out_mode,
                        k_half=max(float(out_scale * (10.0 ** self.rng.uniform(-1.0, 0.3))), 1.0),
                        hill_n=float(self.rng.uniform(n_lo, n_hi)),
                        lock="none",
                    )
                )

        elif child.nodes:
            # Only free nodes (lock == "none") may change family or be pruned
            locked_edge_endpoints = set()
            for e in child.edges:
                if e.lock != "none":
                    locked_edge_endpoints.add(e.source)
                    locked_edge_endpoints.add(e.target)

            free_node_indices = [
                i for i, n in enumerate(child.nodes)
                if n.lock == "none" and n.id not in locked_edge_endpoints
            ]
            if not free_node_indices:
                self._mutate_continuous(child, allow_mode_flip=True)
            else:
                can_prune = len(child.nodes) > 1 or self.lib.direct_sensor_actuation
                if len(self.allowed_families) > 1 and (not can_prune or self.rng.random() < 0.65):
                    idx = int(self.rng.choice(free_node_indices))
                    old_id = child.nodes[idx].id
                    old_fam = child.nodes[idx].family
                    other_fams = [f for f in self.allowed_families if f != old_fam]
                    new_fam = str(self.rng.choice(other_fams))
                    child.nodes[idx] = self._random_node(old_id, family=new_fam)

                    compat_acts = self._compatible_actuators(old_id, child.nodes)
                    kept_edges: List[RegulatoryEdge] = []
                    used_act_targets: set = set()
                    for e in child.edges:
                        if e.source == old_id and e.target.startswith("act:"):
                            if self._is_valid_edge(e.source, e.target, e.mode, child.nodes):
                                kept_edges.append(e)
                                used_act_targets.add(e.target)
                            else:
                                free_acts = [a for a in compat_acts if f"act:{a}" not in used_act_targets]
                                if free_acts:
                                    e.target = f"act:{int(self.rng.choice(free_acts))}"
                                    e.mode = "activate"
                                    kept_edges.append(e)
                                    used_act_targets.add(e.target)
                        elif self._is_valid_edge(e.source, e.target, e.mode, child.nodes):
                            kept_edges.append(e)
                        elif e.source == old_id and not e.target.startswith("act:"):
                            flipped = "repress" if e.mode == "activate" else "activate"
                            if self._is_valid_edge(e.source, e.target, flipped, child.nodes):
                                e.mode = flipped
                                kept_edges.append(e)

                    if new_fam == "srna":
                        srna_out = [e for e in kept_edges if e.source == old_id]
                        if len(srna_out) > 1:
                            chosen_out = srna_out[int(self.rng.integers(0, len(srna_out)))]
                            kept_edges = [
                                e for e in kept_edges if e.source != old_id or e is chosen_out
                            ]

                    child.edges = kept_edges

                elif can_prune:
                    victim_idx = int(self.rng.choice(free_node_indices))
                    victim = child.nodes.pop(victim_idx)
                    child.edges = [
                        e for e in child.edges if e.source != victim.id and e.target != victim.id
                    ]
                    if not any(e.target.startswith("act:") for e in child.edges):
                        valid_sources = [
                            n.id for n in child.nodes
                            if self._compatible_actuators(n.id, child.nodes)
                            and self._is_valid_edge(
                                n.id,
                                f"act:{self._compatible_actuators(n.id, child.nodes)[0]}",
                                "activate",
                                child.nodes,
                                child.edges,
                            )
                        ]
                        if not valid_sources and self.lib.direct_sensor_actuation:
                            valid_sources = list(self.sensors)
                        if valid_sources:
                            src = str(self.rng.choice(valid_sources))
                            act_idx = int(self.rng.choice(self._compatible_actuators(src, child.nodes)))
                            scale = self._source_scale(src, child.nodes)
                            child.edges.append(
                                RegulatoryEdge(
                                    source=src,
                                    target=f"act:{act_idx}",
                                    mode="activate",
                                    k_half=max(float(scale * 0.4), 1.0),
                                    hill_n=float(self.rng.uniform(n_lo, n_hi)),
                                    lock="none",
                                )
                            )

        pruned = self.prune_dead_nodes(child)
        return pruned if pruned is not None else parent.clone()


# =============================================================================
# 5. ISLAND EVOLUTION DRIVER
# =============================================================================

def main() -> int:
    args = parse_args()

    spec = ProblemSpec.from_json(args.spec)
    design_mode = str(getattr(spec.interface, "design_mode", "synthesize"))
    oracle_payload = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    corridors_payload = json.loads(Path(args.corridors).read_text(encoding="utf-8"))
    t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)

    rng = np.random.default_rng(int(args.seed) + (10000 if args.branch == "branch_b_strict_noise" else 0))
    plant_sim = PlantSimulator(spec)
    cl_sim = ClosedLoopSimulator(spec, plant_sim)
    evaluator = BranchLossEvaluator(spec, corridors_payload, args.branch)
    mutator = CircuitMutator(spec, oracle_payload, rng)

    # -------------------------------------------------------------------------
    # Fast path for `evaluate` mode: audit the exact user-supplied controller
    # -------------------------------------------------------------------------
    if design_mode == "evaluate":
        fixed_circuit = mutator.seed_from_spec(jitter=False)
        ok, ode_data = cl_sim.simulate_ode_with_stability(fixed_circuit, t_grid_min)
        audit_sim = cl_sim.simulate_rssa_ensemble(
            fixed_circuit,
            t_grid_min,
            n_cells=int(args.k_audit),
            seed=int(args.seed) * 1000,
            plant_uncertainty=float(args.plant_uncertainty),
            ctrl_uncertainty=float(args.ctrl_uncertainty),
        )
        robust_m = evaluator.score_ensemble(fixed_circuit, audit_sim)
        n_srna = sum(1 for n in fixed_circuit.nodes if n.family == "srna")
        n_prot = sum(1 for n in fixed_circuit.nodes if n.family == "protein")

        audited_candidates = [{
            "island_id": int(args.seed),
            "branch": args.branch,
            "scout_loss": float(robust_m["total_loss"]),
            "robust_metrics": robust_m,
            "node_composition": {"srna": n_srna, "protein": n_prot},
            "ode_stable": bool(ok and ode_data is not None),
            "circuit": fixed_circuit.to_dict(),
        }]
        out_payload = {
            "system_name": spec.name,
            "design_mode": design_mode,
            "branch": args.branch,
            "island_id": int(args.seed),
            "search_stats": {
                "sa_steps": 0,
                "ode_stable_accepted": 1 if (ok and ode_data is not None) else 0,
                "rssa_scout_evaluated": 1,
                "k_scout": 0,
                "k_audit": int(args.k_audit),
                "plant_uncertainty": float(args.plant_uncertainty),
                "ctrl_uncertainty": float(args.ctrl_uncertainty),
            },
            "candidates": audited_candidates,
        }
        Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(
            f"=== Island {args.seed} [{args.branch}] EVALUATE Mode Done | "
            f"ODE_stable={ok} | Robust Loss={robust_m['total_loss']:.4f} ==="
        )
        return 0

    # -------------------------------------------------------------------------
    # Standard SA evolution (`synthesize` / `scaffold` / `retune`)
    # -------------------------------------------------------------------------
    curr_circuit: Optional[ControllerCircuit] = None
    curr_ode_loss = float("inf")
    for attempt in range(25):
        cand = mutator.initial_circuit(attempt)
        ok, ode_data = cl_sim.simulate_ode_with_stability(cand, t_grid_min)
        if ok and ode_data is not None:
            metrics = evaluator.score_ensemble(cand, ode_data)
            if metrics["total_loss"] < curr_ode_loss:
                curr_circuit = cand
                curr_ode_loss = metrics["total_loss"]

    if curr_circuit is None:
        curr_circuit = mutator.initial_circuit(0)

    scout_data = cl_sim.simulate_rssa_ensemble(
        curr_circuit, t_grid_min, n_cells=int(args.k_scout), seed=int(rng.integers(1, 1_000_000))
    )
    curr_scout_metrics = evaluator.score_ensemble(curr_circuit, scout_data)
    curr_score = curr_scout_metrics["total_loss"]

    archive: List[Tuple[float, ControllerCircuit, Dict[str, float]]] = [
        (curr_score, curr_circuit.clone(), curr_scout_metrics)
    ]

    ode_accepted = 0
    scout_evaluated = 1

    n_steps = max(1, int(args.sa_steps))
    for step in range(n_steps):
        temp = 0.35 * ((0.03 / 0.35) ** (step / max(n_steps - 1, 1)))
        cand = mutator.mutate(curr_circuit)

        ok, ode_data = cl_sim.simulate_ode_with_stability(cand, t_grid_min)
        if not ok or ode_data is None:
            continue
        ode_accepted += 1
        ode_metrics = evaluator.score_ensemble(cand, ode_data)

        if ode_metrics["total_loss"] > curr_score * 1.45 + 0.35:
            continue

        scout_evaluated += 1
        scout_sim = cl_sim.simulate_rssa_ensemble(
            cand, t_grid_min, n_cells=int(args.k_scout), seed=int(rng.integers(1, 1_000_000))
        )
        cand_metrics = evaluator.score_ensemble(cand, scout_sim)
        cand_score = cand_metrics["total_loss"]

        delta = cand_score - curr_score
        if delta <= 0.0 or rng.random() < np.exp(-delta / max(temp, 1e-4)):
            curr_circuit = cand
            curr_score = cand_score
            archive.append((cand_score, cand.clone(), cand_metrics))
            archive.sort(key=lambda item: item[0])
            if len(archive) > 16:
                archive = archive[:16]

    top_k_audit = min(6, len(archive))
    audited_candidates: List[Dict[str, Any]] = []

    for rank_idx in range(top_k_audit):
        _, circ, scout_m = archive[rank_idx]
        audit_sim = cl_sim.simulate_rssa_ensemble(
            circ,
            t_grid_min,
            n_cells=int(args.k_audit),
            seed=int(args.seed) * 1000 + rank_idx,
            plant_uncertainty=float(args.plant_uncertainty),
            ctrl_uncertainty=float(args.ctrl_uncertainty),
        )
        robust_m = evaluator.score_ensemble(circ, audit_sim)

        n_srna = sum(1 for n in circ.nodes if n.family == "srna")
        n_prot = sum(1 for n in circ.nodes if n.family == "protein")

        audited_candidates.append({
            "island_id": int(args.seed),
            "branch": args.branch,
            "scout_loss": float(scout_m["total_loss"]),
            "robust_metrics": robust_m,
            "node_composition": {"srna": n_srna, "protein": n_prot},
            "circuit": circ.to_dict(),
        })

    audited_candidates.sort(key=lambda item: item["robust_metrics"]["total_loss"])

    out_payload = {
        "system_name": spec.name,
        "design_mode": design_mode,
        "branch": args.branch,
        "island_id": int(args.seed),
        "search_stats": {
            "sa_steps": n_steps,
            "ode_stable_accepted": ode_accepted,
            "rssa_scout_evaluated": scout_evaluated,
            "k_scout": int(args.k_scout),
            "k_audit": int(args.k_audit),
            "plant_uncertainty": float(args.plant_uncertainty),
            "ctrl_uncertainty": float(args.ctrl_uncertainty),
        },
        "candidates": audited_candidates,
    }
    Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    best = audited_candidates[0]
    bm = best["robust_metrics"]
    print(
        f"=== Island {args.seed} [{args.branch} | mode={design_mode}] Done | "
        f"ODE_ok={ode_accepted}/{n_steps}, Scouts={scout_evaluated} ==="
    )
    print(
        f"  Best Robust Loss : {bm['total_loss']:.4f} "
        f"(Mean={bm['mean_cell_cost']:.4f}, CVaR_25={bm['cvar_25']:.4f})"
    )
    print(
        f"  Host & Safety    : Phi_TL_mean={bm['mean_phi_tl']:.3f} "
        f"(rib_viol={100.0 * bm['ribosome_viol_fraction']:.1f}%), "
        f"safety_viol={100.0 * bm['safety_viol_fraction']:.1f}%"
    )
    print(
        f"  Architecture     : {best['node_composition']['srna']} sRNA + "
        f"{best['node_composition']['protein']} protein nodes, "
        f"{len(best['circuit']['edges'])} edges"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
