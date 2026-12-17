#!/usr/bin/env python3
"""
TRISMEGISTUS — Stage 3: EVOLVE_ISLAND

Bi-level structural + continuous evolutionary synthesis over dual-timescale genetic
controllers (fast sRNA regulators + slow transcription factors, constitutive setpoint
generators, and stoichiometric sequestration motifs) with fractional Hill cooperativity
n in [1.2, 3.8], RNase E / Hfq saturation, strict I/O port rules, and full support for
design_mode in {'synthesize', 'scaffold', 'retune', 'evaluate'}.

Cascade evaluation funnel:
  1. Stage 3.1: Pre-stimulus host-bus equilibrium warmup + Coupled Plant+Controller ODE
                + dual-trajectory contraction / orbital boundedness check.
  2. Inner Loop: Fast (1+3)-ES continuous kinetic tuning on nominal ODE before stochastic scouting.
  3. Stage 3.2: Exact discrete RSSA scouting on K_scout stochastic cells with per-cell
                dynamic tracking, phase-tolerant slew matching, and spectral rhythmicity scoring.
  4. Stage 3.3: Intermediate robustness refinement (homotopy) followed by Monte Carlo audit
                on K_audit cells under simultaneous plant (±20%) and controller (±15%) uncertainty.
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
    parser.add_argument("--sa-steps", type=int, default=120, help="Outer structural SA iterations.")
    parser.add_argument("--inner-steps", type=int, default=14, help="Inner continuous kinetic tuning steps per topology.")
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
    alpha_max: float                  # Maximal regulated/constitutive transcription rate (molecules/h)
    w_tx: float                       # RNAP load per molecule
    w_tl: float                       # Ribosome load per molecule (0.0 for sRNA)
    lock: str = "none"                # 'none' | 'topology' | 'all'
    part_id: Optional[str] = None
    tf_family: Optional[str] = None


@dataclass
class RegulatoryEdge:
    source: str                       # Plant sensor name (e.g. 'Stress') or controller node id ('C0')
    target: str                       # Controller node id ('C0') or actuator label ('act:0')
    mode: str                         # 'activate' | 'repress' | 'sequester'
    k_half: float                     # Half-saturation / sequestration dissociation scale (molecules)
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
    Simulates the coupled Plant + Controller system both deterministically (ODE +
    trajectory contraction audit) and stochastically (exact discrete RSSA with RNase E
    saturation on sRNA pools and optional stoichiometric regulator sequestration).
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

    def _compute_steady_x0(
        self,
        w_tx_ext: np.ndarray,
        w_tl_ext: np.ndarray,
        is_srna: np.ndarray,
        gamma_per_min: np.ndarray,
        alpha_0_min: np.ndarray,
        alpha_max_min: np.ndarray,
        node_in_edges: List[List[Tuple[int, str, float, float]]],
        seq_edges: List[Tuple[int, int, float]],
    ) -> np.ndarray:
        """
        Relaxes controller initial state at t=0 with plant fixed at plant.x0 so
        controller species begin at their true host-bus-coupled pre-stimulus steady state.
        """
        n_nodes = len(is_srna)
        x_ext = np.concatenate([
            self.plant.x0.copy(),
            np.array([
                max(0.0, (alpha_max_min[i] if not node_in_edges[i] else alpha_0_min[i]) / max(gamma_per_min[i], 1e-4))
                for i in range(n_nodes)
            ], dtype=np.float64),
        ])
        if n_nodes == 0:
            return x_ext

        mu_max_min = self.mu_max_per_h / 60.0
        dt = 2.5
        for _ in range(48):  # 120 min pre-stimulus warmup
            x_pos = np.maximum(x_ext, 0.0)
            phi_tx = 1.0 / (1.0 + float(np.dot(w_tx_ext, x_pos)))
            phi_tl = 1.0 / (1.0 + float(np.dot(w_tl_ext, x_pos)))
            mu_min = mu_max_min * phi_tl

            x_ctrl = x_pos[self.n_plant :]
            srna_total = float(np.sum(x_ctrl[is_srna])) if np.any(is_srna) else 0.0
            rnase_denom = 1.0 + srna_total / self.k_rnase

            dx_ctrl = np.zeros(n_nodes, dtype=np.float64)
            for i in range(n_nodes):
                edges = node_in_edges[i]
                if not edges:
                    drive = 1.0
                else:
                    drive = 1.0
                    for src_i, mode, k_half, hill_n in edges:
                        val = max(float(x_pos[src_i]), 0.0)
                        ratio = (val / max(k_half, 1e-6)) ** hill_n
                        h_act = ratio / (1.0 + ratio)
                        drive *= h_act if mode == "activate" else (1.0 - h_act)

                rate_tx = alpha_0_min[i] + (alpha_max_min[i] - alpha_0_min[i]) * drive
                if is_srna[i]:
                    prod = rate_tx * phi_tx
                    deg = (gamma_per_min[i] / rnase_denom + mu_min) * x_ctrl[i]
                else:
                    prod = rate_tx * phi_tx * phi_tl
                    deg = (gamma_per_min[i] + mu_min) * x_ctrl[i]
                dx_ctrl[i] = prod - deg

            for src_n, dst_n, k_seq in seq_edges:
                flux = k_seq * x_ctrl[src_n] * x_ctrl[dst_n]
                dx_ctrl[src_n] -= flux
                dx_ctrl[dst_n] -= flux

            x_next = np.clip(x_ctrl + dt * dx_ctrl, 0.0, 1e6)
            if np.max(np.abs(x_next - x_ctrl)) < 1e-3:
                x_ext[self.n_plant :] = x_next
                break
            x_ext[self.n_plant :] = x_next

        return x_ext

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

        is_srna = np.array([n.family == "srna" for n in circuit.nodes], dtype=bool)
        gamma_per_min = np.array([np.log(2.0) / max(n.tau_min, 0.5) for n in circuit.nodes], dtype=np.float64)
        alpha_0_min = np.array([n.alpha_0 / 60.0 for n in circuit.nodes], dtype=np.float64)
        alpha_max_min = np.array([n.alpha_max / 60.0 for n in circuit.nodes], dtype=np.float64)

        node_in_edges: List[List[Tuple[int, str, float, float]]] = [[] for _ in range(n_nodes)]
        act_in_edges: List[List[Tuple[int, str, float, float]]] = [[] for _ in range(self.n_actuators)]
        seq_edges: List[Tuple[int, int, float]] = []

        for edge in circuit.edges:
            if edge.mode == "sequester":
                if edge.source in node_idx and edge.target in node_idx and edge.source != edge.target:
                    src_n = node_idx[edge.source] - self.n_plant
                    dst_n = node_idx[edge.target] - self.n_plant
                    # Biophysical binding rate scaled so x_dst == k_half yields ~5 min sequestration half-life
                    k_seq = (np.log(2.0) / 5.0) / max(float(edge.k_half), 1.0)
                    seq_edges.append((src_n, dst_n, k_seq))
                continue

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

        x0_ext = self._compute_steady_x0(
            w_tx_ext,
            w_tl_ext,
            is_srna,
            gamma_per_min,
            alpha_0_min,
            alpha_max_min,
            node_in_edges,
            seq_edges,
        )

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
            "seq_edges": seq_edges,
        }

    def _eval_controller_signals(
        self,
        x_ext: np.ndarray,
        comp: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes:
          - node_drive: multiplicative promoter factor in [0, 1] for each controller node
                        (nodes with no incoming regulatory edges act as constitutive promoters: 1.0)
          - u_vec: actuator command vector in [0, 1]^n_actuators (noisy-OR combination)
        """
        n_nodes = comp["n_nodes"]
        node_drive = np.ones(n_nodes, dtype=np.float64)
        for i in range(n_nodes):
            edges = comp["node_in_edges"][i]
            if not edges:
                node_drive[i] = 1.0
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

            for src_n, dst_n, k_seq in comp["seq_edges"]:
                flux = k_seq * x_ctrl[src_n] * x_ctrl[dst_n]
                dx_ctrl[src_n] -= flux
                dx_ctrl[dst_n] -= flux

        dx = np.concatenate([dx_plant, dx_ctrl])
        dx = np.where((x_ext <= 0.0) & (dx < 0.0), 0.0, dx)
        return dx

    def _integrate_ode_raw(
        self,
        t_grid_min: np.ndarray,
        y0: np.ndarray,
        params: Dict[str, float],
        comp: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        try:
            sol = solve_ivp(
                lambda t, x: self._coupled_rhs(t, x, params, comp),
                t_span=(float(t_grid_min[0]), float(t_grid_min[-1])),
                y0=y0,
                t_eval=t_grid_min,
                method="LSODA",
                rtol=1e-5,
                atol=1e-7,
            )
        except Exception:
            return None

        if not sol.success or not np.all(np.isfinite(sol.y)):
            return None

        traj = np.maximum(sol.y.T, 0.0)
        if np.max(traj) > 1e7:
            return None
        return traj

    def simulate_ode_with_stability(
        self,
        circuit: ControllerCircuit,
        t_grid_min: np.ndarray,
        params: Optional[Dict[str, float]] = None,
        check_contraction: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, np.ndarray]]]:
        """
        Stage 3.1: Solves coupled ODE and checks trajectory boundedness and
        incremental contraction / orbital stability via a perturbed twin trajectory
        (supports setpoints, non-autonomous pulses, and sustained limit-cycle oscillators).
        """
        p = dict(self.spec.parameters)
        if params:
            p.update(params)
        comp = self._compile_circuit(circuit)

        traj = self._integrate_ode_raw(t_grid_min, comp["x0"].copy(), p, comp)
        if traj is None:
            return False, None

        div_ratio = 0.0
        if check_contraction and len(t_grid_min) >= 10:
            y0_pert = comp["x0"].copy() * 1.05
            if comp["n_nodes"] > 0:
                y0_pert[self.n_plant :] += 1.0
            traj_pert = self._integrate_ode_raw(t_grid_min, y0_pert, p, comp)
            if traj_pert is None:
                return False, None

            scale = np.maximum(np.max(traj, axis=0), 1.0)[None, :]
            rel_diff = np.linalg.norm((traj_pert - traj) / scale, axis=1) / np.sqrt(traj.shape[1])
            n_init = max(2, int(0.10 * len(t_grid_min)))
            n_late = max(3, int(0.30 * len(t_grid_min)))
            d_init = float(np.mean(rel_diff[:n_init]))
            d_late = float(np.mean(rel_diff[-n_late:]))
            div_ratio = d_late / max(d_init, 1e-4)

            # Reject explosive divergence while allowing both damped convergence and bounded limit cycles
            if d_late > max(3.5 * d_init, 0.35):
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
            "traj_divergence_ratio": np.array([div_ratio]),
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
        seq_edges = comp["seq_edges"]
        n_seq = len(seq_edges)
        total_sp = self.n_plant + n_nodes
        ctrl_rxn_offset = self.plant.total_rxns
        seq_rxn_offset = ctrl_rxn_offset + 2 * n_nodes
        total_rxns = seq_rxn_offset + n_seq

        stoich_ext = np.zeros((total_sp, total_rxns), dtype=np.float64)
        stoich_ext[: self.n_plant, : self.plant.total_rxns] = np.round(self.plant.stoich)
        for i in range(n_nodes):
            stoich_ext[self.n_plant + i, ctrl_rxn_offset + 2 * i] = 1.0
            stoich_ext[self.n_plant + i, ctrl_rxn_offset + 2 * i + 1] = -1.0
        for s_idx, (src_n, dst_n, _) in enumerate(seq_edges):
            stoich_ext[self.n_plant + src_n, seq_rxn_offset + s_idx] = -1.0
            stoich_ext[self.n_plant + dst_n, seq_rxn_offset + s_idx] = -1.0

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
                            a_bar[ctrl_rxn_offset + 2 * i] = hi_rate * phi_tx_max
                            a_bar[ctrl_rxn_offset + 2 * i + 1] = (
                                comp["gamma_min"][i] / rnase_denom_min + mu_max_box
                            ) * x_high[self.n_plant + i]
                        else:
                            a_bar[ctrl_rxn_offset + 2 * i] = hi_rate * phi_tx_max * phi_tl_max
                            a_bar[ctrl_rxn_offset + 2 * i + 1] = (
                                comp["gamma_min"][i] + mu_max_box
                            ) * x_high[self.n_plant + i]

                    for s_idx, (src_n, dst_n, k_seq) in enumerate(seq_edges):
                        a_bar[seq_rxn_offset + s_idx] = (
                            k_seq * x_high[self.n_plant + src_n] * x_high[self.n_plant + dst_n]
                        )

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

            if cand_j < ctrl_rxn_offset:
                a_exact = self.plant._eval_single_propensity_per_min(
                    cand_j, x[: self.n_plant], t, params, u_vec, p_tx, p_tl, mu_min * 60.0
                )
            elif cand_j < seq_rxn_offset:
                rel = cand_j - ctrl_rxn_offset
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
            else:
                s_idx = cand_j - seq_rxn_offset
                src_n, dst_n, k_seq = seq_edges[s_idx]
                a_exact = k_seq * x[self.n_plant + src_n] * x[self.n_plant + dst_n]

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
# 3. BRANCH-AWARE OBJECTIVE FUNCTIONAL (PER-CELL SWING + PHASE TOLERANCE + RHYTHM)
# =============================================================================

def _detect_oscillation_lag(ref_centered: np.ndarray) -> Optional[int]:
    """
    Detects if a centered reference curve is oscillatory and returns its fundamental
    period lag (in grid indices), or None for non-oscillatory setpoints/pulses.
    """
    n = len(ref_centered)
    if n < 12 or float(np.std(ref_centered)) <= 1e-6:
        return None
    zero_crossings = int(np.sum(np.diff(np.signbit(ref_centered)) != 0))
    if zero_crossings < 3:
        return None

    acf = np.correlate(ref_centered, ref_centered, mode="full")[n - 1 :]
    if acf[0] <= 1e-12:
        return None
    acf = acf / acf[0]

    # Find first positive autocorrelation peak after the initial negative trough
    neg_indices = np.where(acf < 0.0)[0]
    if len(neg_indices) == 0:
        return None
    start_lag = int(neg_indices[0])
    max_lag = int(0.8 * n)
    if start_lag + 2 >= max_lag:
        return None

    sub = acf[start_lag:max_lag]
    peak_rel = int(np.argmax(sub))
    if float(sub[peak_rel]) >= 0.35:
        return start_lag + peak_rel
    return None


class BranchLossEvaluator:
    """
    Evaluates continuous-time corridor tracking (with local phase tolerance),
    temporal CVaR, per-cell swing projection, autocorrelation rhythmicity,
    safety ceilings, and host metabolic burden.
    """

    def __init__(self, spec: ProblemSpec, corridors_payload: Dict[str, Any], branch: str):
        self.spec = spec
        self.branch = branch
        self.branch_cfg = corridors_payload["branches"][branch]
        self.t_grid_min = np.asarray(corridors_payload["t_grid_min"], dtype=np.float64)
        self.sp_idx = spec.species_index()

        n_grid = len(self.t_grid_min)
        allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}
        self.compiled_targets: List[Dict[str, Any]] = []
        for tgt in spec.objective.targets:
            t_cfg = self.branch_cfg["targets"][tgt.name]
            raw_tw = t_cfg.get("time_weights")
            if raw_tw is not None and len(raw_tw) == n_grid:
                t_weights = np.asarray(raw_tw, dtype=np.float64)
                t_weights = t_weights / max(float(np.sum(t_weights)), 1e-12)
            else:
                t_weights = np.full(n_grid, 1.0 / max(n_grid, 1), dtype=np.float64)

            center = np.asarray(t_cfg["center_traj"], dtype=np.float64)
            ref_centered = center - float(np.mean(center))
            osc_lag = _detect_oscillation_lag(ref_centered)

            self.compiled_targets.append({
                "name": tgt.name,
                "formula": SafeFormula(tgt.observable, allowed, context_label=tgt.name),
                "weight": float(t_cfg["weight"]),
                "center": center,
                "ref_centered": ref_centered,
                "ref_energy": float(np.sum(ref_centered ** 2)),
                "osc_lag": osc_lag,
                "delta": np.asarray(t_cfg["delta_traj"], dtype=np.float64),
                "lower": np.asarray(t_cfg["lower_traj"], dtype=np.float64),
                "upper": np.asarray(t_cfg["upper_traj"], dtype=np.float64),
                "time_weights": t_weights,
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
        cell_swing_loss = np.zeros(n_cells, dtype=np.float64)
        cell_osc_loss = np.zeros(n_cells, dtype=np.float64)
        corridor_viol_fractions: List[float] = []
        total_target_weight = 0.0
        osc_target_weight = 0.0

        for t_item in self.compiled_targets:
            obs = np.asarray(t_item["formula"].evaluate(env), dtype=np.float64)
            if obs.ndim == 0:
                obs = np.full((n_cells, n_grid), float(obs))

            w_tgt = t_item["weight"]
            total_target_weight += w_tgt

            lower = t_item["lower"][None, :]
            upper = t_item["upper"][None, :]
            center_2d = t_item["center"][None, :]
            delta = np.maximum(t_item["delta"][None, :], 1e-6)
            t_weights = t_item["time_weights"]

            below = np.maximum(0.0, lower - obs)
            above = np.maximum(0.0, obs - upper)
            outside = (below + above) / delta
            inside_tiebreak = 0.04 * (((obs - center_2d) / delta) ** 2)
            pointwise_err = (outside ** 2) + inside_tiebreak  # (n_cells, n_grid)

            # Local +-1 grid-step phase-tolerant envelope so minor translation slew lags are not over-penalized
            if n_grid >= 3:
                padded = np.pad(pointwise_err, ((0, 0), (1, 1)), mode="edge")
                window_min_err = np.minimum(
                    pointwise_err,
                    np.minimum(padded[:, :-2], padded[:, 2:]),
                )
                cell_time_err = 0.75 * pointwise_err + 0.25 * window_min_err
            else:
                cell_time_err = pointwise_err

            # 1. Rarity- & slew-weighted temporal mean per cell
            weighted_mean_err = np.sum(cell_time_err * t_weights[None, :], axis=1)

            # 2. Temporal CVaR_0.20 per cell (worst 20% time points)
            k_time = max(1, int(np.ceil(0.20 * n_grid)))
            temporal_cvar_err = np.mean(np.sort(cell_time_err, axis=1)[:, -k_time:], axis=1)

            lambda_t = 0.25
            cell_err = (1.0 - lambda_t) * weighted_mean_err + lambda_t * temporal_cvar_err
            cell_corridor_loss += w_tgt * cell_err
            corridor_viol_fractions.append(float(np.mean((obs < lower) | (obs > upper))))

            # 3. Per-cell swing projection (avoids ensemble phase-cancellation bias in oscillators)
            ref_centered = t_item["ref_centered"]
            ref_energy = t_item["ref_energy"]
            if ref_energy > 1e-9:
                sim_centered = obs - np.mean(obs, axis=1, keepdims=True)
                sim_energy = np.sum(sim_centered ** 2, axis=1)
                amp_proj = np.sum(sim_centered * ref_centered[None, :], axis=1) / ref_energy
                # Combine phase-aligned projection with phase-free RMS amplitude ratio
                rms_ratio = np.sqrt(np.maximum(sim_energy, 0.0) / ref_energy)
                effective_amp = np.maximum(amp_proj, 0.65 * rms_ratio)
                tgt_swing = np.maximum(0.0, 1.0 - effective_amp) ** 2
                cell_swing_loss += w_tgt * tgt_swing

                # 4. Per-cell autocorrelation rhythmicity check when reference is oscillatory
                osc_lag = t_item["osc_lag"]
                if osc_lag is not None and osc_lag < n_grid - 2:
                    osc_target_weight += w_tgt
                    num = np.sum(sim_centered[:, :-osc_lag] * sim_centered[:, osc_lag:], axis=1)
                    den = np.sqrt(
                        np.maximum(np.sum(sim_centered[:, :-osc_lag] ** 2, axis=1), 1e-12)
                        * np.maximum(np.sum(sim_centered[:, osc_lag:] ** 2, axis=1), 1e-12)
                    )
                    cell_acf = num / den
                    cell_osc_loss += w_tgt * (np.maximum(0.0, 0.55 - cell_acf) ** 2)

        if total_target_weight > 0.0:
            cell_swing_loss /= total_target_weight
        if osc_target_weight > 0.0:
            cell_osc_loss /= osc_target_weight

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
        w_swing = float(self.branch_cfg.get("w_swing", 0.7))
        w_osc = float(self.branch_cfg.get("w_osc", 0.5)) if osc_target_weight > 0.0 else 0.0

        cell_total = (
            w_corr * cell_corridor_loss
            + w_safe * cell_safety_loss
            + w_rib * cell_rib_loss
            + w_res * cell_res_loss
            + w_swing * cell_swing_loss
            + w_osc * cell_osc_loss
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
            "swing_loss": float(np.mean(cell_swing_loss)),
            "oscillation_loss": float(np.mean(cell_osc_loss)),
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
# 4. STRUCTURAL + INNER-LOOP CONTINUOUS OPTIMIZER
# =============================================================================

class CircuitMutator:
    """
    Generates and mutates valid dual-timescale controller circuits respecting:
      - biophysical port rules, sRNA single-target constraint, stoichiometric sequestration
        between regulator pairs, & no opposite dual-actuation of the same reaction;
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

    def _has_opposite_reaction_actuation(
        self,
        src: str,
        act_idx: int,
        existing_edges: Optional[List[RegulatoryEdge]],
    ) -> bool:
        """Forbids a single regulator from driving both 'activate' and 'repress' of the same reaction."""
        if not existing_edges:
            return False
        if act_idx < 0 or act_idx >= self.n_actuators:
            return False
        act = self.active_actuators[act_idx]
        if not act.reaction or act.mode not in ("activate", "repress"):
            return False
        target_str = f"act:{act_idx}"
        for e in existing_edges:
            if e.source == src and e.target.startswith("act:") and e.target != target_str:
                other_idx = int(e.target.split(":", 1)[1])
                if 0 <= other_idx < self.n_actuators:
                    other_act = self.active_actuators[other_idx]
                    if (
                        other_act.reaction == act.reaction
                        and {act.mode, other_act.mode} == {"activate", "repress"}
                    ):
                        return True
        return False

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

        if edge_mode == "sequester":
            # Stoichiometric sequestration requires two distinct controller regulator nodes
            if src_node is None or dst_node is None or src == dst:
                return False
            if existing_edges is not None:
                for e in existing_edges:
                    if e.mode == "sequester" and {e.source, e.target} == {src, dst}:
                        return False
            return True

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
            if self._has_opposite_reaction_actuation(src, act_idx, existing_edges):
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
        node_map = {n.id: n for n in nodes}
        src_node = node_map.get(src)
        dst_node = node_map.get(dst)
        if src_node is not None and dst_node is not None and src != dst:
            if self.rng.random() < 0.25:
                return "sequester"
        if src_node is not None and src_node.family == "srna":
            return "repress"
        return str(self.rng.choice(["activate", "repress"]))

    def prune_dead_nodes(self, circuit: ControllerCircuit) -> Optional[ControllerCircuit]:
        """
        Removes dead branches while protecting locked ('topology' / 'all') nodes & edges,
        preserving constitutive setpoint nodes coupled via sequestration, enforcing sRNA
        single-target out-degree, and verifying a closed-loop sensor -> ... -> actuator path.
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

        # 1. Backward BFS from actuators (sequestration couples both partners bidirectionally)
        rev_adj: Dict[str, List[str]] = {}
        for e in circuit.edges:
            rev_adj.setdefault(e.target, []).append(e.source)
            if e.mode == "sequester":
                rev_adj.setdefault(e.source, []).append(e.target)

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

        # Enforce no single regulator drives both activate and repress of the same reaction
        for idx, e in enumerate(kept_edges):
            if e.target.startswith("act:"):
                act_idx = int(e.target.split(":", 1)[1])
                if self._has_opposite_reaction_actuation(e.source, act_idx, kept_edges[:idx]):
                    return None

        if not any(e.target.startswith("act:") for e in kept_edges):
            return None

        # 2. Forward BFS from sensors (including bidirectional sequestration coupling)
        fwd_adj: Dict[str, List[str]] = {}
        for e in kept_edges:
            fwd_adj.setdefault(e.source, []).append(e.target)
            if e.mode == "sequester":
                fwd_adj.setdefault(e.target, []).append(e.source)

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

        if self.design_mode == "scaffold":
            existing_pairs = {(e.source, e.target) for e in edges}
            if not any(e.source in self.sensors for e in edges):
                src = str(self.rng.choice(self.sensors))
                dst = nodes[0].id if nodes else "act:0"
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

            if not any(e.target.startswith("act:") for e in edges):
                compat_sources = [n.id for n in nodes if self._compatible_actuators(n.id, nodes)]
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
                    valid_acts = [
                        a for a in self._compatible_actuators(act_src, nodes)
                        if self._is_valid_edge(act_src, f"act:{a}", "activate", nodes, edges)
                    ]
                    if valid_acts:
                        act_idx = int(self.rng.choice(valid_acts))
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

            if jitter and len(edges) < self.lib.max_edges and self.rng.random() < 0.50:
                extra = self._random_edge(nodes, edges)
                if extra is not None:
                    edges.append(extra)

            pruned = self.prune_dead_nodes(ControllerCircuit(nodes=nodes, edges=edges))
            if pruned is not None:
                return pruned

        return ControllerCircuit(nodes=nodes, edges=edges)

    def initial_circuit(self, attempt_idx: int = 0) -> ControllerCircuit:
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

    def perturb_continuous_vector(
        self,
        parent: ControllerCircuit,
        step_scale: float = 1.0,
        allow_mode_flip: bool = False,
    ) -> ControllerCircuit:
        """
        Mutates all unlocked ('none' / 'topology') continuous kinetic parameters
        simultaneously with step size proportional to `step_scale`.
        """
        child = parent.clone()
        n_lo, n_hi = self.lib.hill_n_bounds

        mutable_edges = [e for e in child.edges if e.lock != "all"]
        for edge in mutable_edges:
            if self.rng.random() < 0.75:
                edge.k_half = max(1.0, edge.k_half * float(np.exp(self.rng.normal(0.0, 0.30 * step_scale))))
                edge.hill_n = float(np.clip(edge.hill_n + self.rng.normal(0.0, 0.25 * step_scale), n_lo, n_hi))
                edge.part_id = None
            if allow_mode_flip and edge.lock == "none" and not edge.target.startswith("act:") and self.rng.random() < 0.12:
                candidates = ["activate", "repress", "sequester"]
                new_mode = str(self.rng.choice([m for m in candidates if m != edge.mode]))
                if self._is_valid_edge(edge.source, edge.target, new_mode, child.nodes, child.edges):
                    edge.mode = new_mode

        mutable_nodes = [n for n in child.nodes if n.lock != "all"]
        for node in mutable_nodes:
            if self.rng.random() < 0.75:
                node.alpha_max = float(
                    np.clip(node.alpha_max * np.exp(self.rng.normal(0.0, 0.28 * step_scale)), 5.0, 1200.0)
                )
                node.alpha_0 = float(
                    np.clip(node.alpha_0 * np.exp(self.rng.normal(0.0, 0.22 * step_scale)), 0.05, 30.0)
                )
                node.part_id = None
                if node.family == "srna":
                    node.tau_min = float(np.clip(node.tau_min + self.rng.normal(0.0, 0.45 * step_scale), 2.0, 8.5))
                else:
                    node.tau_min = float(np.clip(node.tau_min + self.rng.normal(0.0, 2.8 * step_scale), 18.0, 60.0))

        return child

    def mutate_structure(self, parent: ControllerCircuit) -> Tuple[ControllerCircuit, bool]:
        """
        Outer-level structural mutation operator. Returns (candidate, topology_changed).
        """
        child = parent.clone()

        if self.design_mode in ("evaluate", "retune"):
            return child, False

        n_lo, n_hi = self.lib.hill_n_bounds
        roll = float(self.rng.random())
        topo_changed = False

        if roll < 0.34 and len(child.edges) < self.lib.max_edges:
            new_e = self._random_edge(child.nodes, child.edges)
            if new_e is not None:
                child.edges.append(new_e)
                topo_changed = True

        elif roll < 0.58 and len(child.edges) > 1:
            act_edges = [e for e in child.edges if e.target.startswith("act:")]
            removable = [
                idx for idx, e in enumerate(child.edges)
                if e.lock == "none" and not (e.target.startswith("act:") and len(act_edges) <= 1)
            ]
            if removable:
                del child.edges[int(self.rng.choice(removable))]
                topo_changed = True

        elif (
            roll < 0.80
            and self.allowed_families
            and len(child.nodes) < self.lib.max_nodes
            and len(child.edges) + 1 <= self.lib.max_edges
        ):
            used_ids = {n.id for n in child.nodes}
            new_id = next(f"C{k}" for k in range(100) if f"C{k}" not in used_ids)
            new_node = self._random_node(new_id)
            other_node_ids = [n.id for n in child.nodes]
            child.nodes.append(new_node)

            # With 30% probability when other nodes exist, wire as a constitutive setpoint generator
            # sequestered by an existing node (antithetic motif); otherwise wire an input edge
            make_constitutive_seq = bool(other_node_ids) and (self.rng.random() < 0.30)
            if not make_constitutive_seq:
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

            if len(child.edges) < self.lib.max_edges:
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
            topo_changed = True

        elif child.nodes:
            locked_edge_endpoints = set()
            for e in child.edges:
                if e.lock != "none":
                    locked_edge_endpoints.add(e.source)
                    locked_edge_endpoints.add(e.target)

            free_node_indices = [
                i for i, n in enumerate(child.nodes)
                if n.lock == "none" and n.id not in locked_edge_endpoints
            ]
            if free_node_indices:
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
                            if self._is_valid_edge(e.source, e.target, e.mode, child.nodes, kept_edges):
                                kept_edges.append(e)
                                used_act_targets.add(e.target)
                            else:
                                free_acts = [
                                    a for a in compat_acts
                                    if f"act:{a}" not in used_act_targets
                                    and self._is_valid_edge(old_id, f"act:{a}", "activate", child.nodes, kept_edges)
                                ]
                                if free_acts:
                                    e.target = f"act:{int(self.rng.choice(free_acts))}"
                                    e.mode = "activate"
                                    kept_edges.append(e)
                                    used_act_targets.add(e.target)
                        elif self._is_valid_edge(e.source, e.target, e.mode, child.nodes, kept_edges):
                            kept_edges.append(e)
                        elif e.source == old_id and not e.target.startswith("act:"):
                            flipped = "repress" if e.mode == "activate" else "activate"
                            if self._is_valid_edge(e.source, e.target, flipped, child.nodes, kept_edges):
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
                    topo_changed = True

                elif can_prune:
                    victim_idx = int(self.rng.choice(free_node_indices))
                    victim = child.nodes.pop(victim_idx)
                    child.edges = [
                        e for e in child.edges if e.source != victim.id and e.target != victim.id
                    ]
                    if not any(e.target.startswith("act:") for e in child.edges):
                        valid_sources = [
                            n.id for n in child.nodes
                            if any(
                                self._is_valid_edge(n.id, f"act:{a}", "activate", child.nodes, child.edges)
                                for a in self._compatible_actuators(n.id, child.nodes)
                            )
                        ]
                        if not valid_sources and self.lib.direct_sensor_actuation:
                            valid_sources = list(self.sensors)
                        if valid_sources:
                            src = str(self.rng.choice(valid_sources))
                            valid_acts = [
                                a for a in self._compatible_actuators(src, child.nodes)
                                if self._is_valid_edge(src, f"act:{a}", "activate", child.nodes, child.edges)
                            ]
                            if valid_acts:
                                act_idx = int(self.rng.choice(valid_acts))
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
                    topo_changed = True

        pruned = self.prune_dead_nodes(child)
        if pruned is None:
            return parent.clone(), False
        return pruned, topo_changed


def tune_continuous_parameters(
    circuit: ControllerCircuit,
    cl_sim: ClosedLoopSimulator,
    evaluator: BranchLossEvaluator,
    mutator: CircuitMutator,
    t_grid_min: np.ndarray,
    n_iters: int = 14,
    offspring: int = 3,
    allow_mode_flip: bool = False,
) -> Tuple[ControllerCircuit, float, Optional[Dict[str, np.ndarray]]]:
    """
    Inner-level (1 + lambda) Evolution Strategy tuning continuous kinetic parameters
    (K_half, hill_n, alpha_max, alpha_0, tau_min) on the deterministic ODE before
    stochastic RSSA evaluation.
    """
    ok, best_ode = cl_sim.simulate_ode_with_stability(circuit, t_grid_min)
    if not ok or best_ode is None:
        return circuit, float("inf"), None

    best_circ = circuit.clone()
    best_loss = evaluator.score_ensemble(best_circ, best_ode)["total_loss"]

    has_mutable = any(n.lock != "all" for n in best_circ.nodes) or any(e.lock != "all" for e in best_circ.edges)
    if not has_mutable or n_iters <= 0:
        return best_circ, best_loss, best_ode

    step_scale = 1.0
    for _ in range(n_iters):
        improved = False
        for _ in range(offspring):
            trial = mutator.perturb_continuous_vector(
                best_circ, step_scale=step_scale, allow_mode_flip=allow_mode_flip
            )
            ok_t, ode_t = cl_sim.simulate_ode_with_stability(trial, t_grid_min, check_contraction=False)
            if not ok_t or ode_t is None:
                continue
            loss_t = evaluator.score_ensemble(trial, ode_t)["total_loss"]
            if loss_t < best_loss:
                best_circ = trial
                best_loss = loss_t
                best_ode = ode_t
                improved = True

        step_scale = min(1.5, step_scale * 1.15) if improved else max(0.18, step_scale * 0.82)

    # Final contraction check on the tuned circuit
    ok_final, final_ode = cl_sim.simulate_ode_with_stability(best_circ, t_grid_min, check_contraction=True)
    if not ok_final or final_ode is None:
        return circuit, float("inf"), None
    final_loss = evaluator.score_ensemble(best_circ, final_ode)["total_loss"]
    return best_circ, final_loss, final_ode


def robust_refine_circuit(
    circuit: ControllerCircuit,
    spec: ProblemSpec,
    cl_sim: ClosedLoopSimulator,
    evaluator: BranchLossEvaluator,
    mutator: CircuitMutator,
    t_grid_min: np.ndarray,
    rng: np.random.Generator,
    plant_unc: float,
    ctrl_unc: float,
    n_iters: int = 8,
) -> ControllerCircuit:
    """
    Homotopy robustness refinement at intermediate uncertainty (0.5 * spread)
    on deterministic ODE ensembles before the full Stage 3.3 Monte Carlo RSSA audit.
    """
    has_mutable = any(n.lock != "all" for n in circuit.nodes) or any(e.lock != "all" for e in circuit.edges)
    if not has_mutable or (plant_unc <= 0.0 and ctrl_unc <= 0.0):
        return circuit

    half_p = 0.5 * plant_unc
    half_c = 0.5 * ctrl_unc
    n_lo, n_hi = spec.interface.library.hill_n_bounds

    # Fixed quasi-random bank of 5 perturbation scenarios for low-variance comparison
    scenarios: List[Tuple[Dict[str, float], Dict[str, Tuple[float, float, float]], Dict[str, Tuple[float, float]]]] = []
    for _ in range(5):
        p_mult = {k: float(rng.uniform(1.0 - half_p, 1.0 + half_p)) for k in spec.parameters}
        n_mult = {
            n.id: (
                float(rng.uniform(1.0 - half_c, 1.0 + half_c)),
                float(rng.uniform(1.0 - half_c, 1.0 + half_c)),
                float(rng.uniform(1.0 - half_c, 1.0 + half_c)),
            )
            for n in circuit.nodes
        }
        e_mult = {
            f"{e.source}->{e.target}:{e.mode}": (
                float(rng.uniform(1.0 - half_c, 1.0 + half_c)),
                float(rng.uniform(1.0 - 0.5 * half_c, 1.0 + 0.5 * half_c)),
            )
            for e in circuit.edges
        }
        scenarios.append((p_mult, n_mult, e_mult))

    def eval_perturbed_ode(cand: ControllerCircuit) -> float:
        sp_list = []
        ptx_list = []
        ptl_list = []
        for p_mult, n_mult, e_mult in scenarios:
            p_scen = {k: v * p_mult[k] for k, v in spec.parameters.items()}
            c_scen = cand.clone()
            for nd in c_scen.nodes:
                if nd.id in n_mult:
                    m0, m1, m2 = n_mult[nd.id]
                    nd.alpha_0 *= m0
                    nd.alpha_max *= m1
                    nd.tau_min *= m2
            for ed in c_scen.edges:
                key = f"{ed.source}->{ed.target}:{ed.mode}"
                if key in e_mult:
                    mk, mn = e_mult[key]
                    ed.k_half *= mk
                    ed.hill_n = float(np.clip(ed.hill_n * mn, n_lo, n_hi))
            ok_s, ode_s = cl_sim.simulate_ode_with_stability(c_scen, t_grid_min, params=p_scen, check_contraction=False)
            if not ok_s or ode_s is None:
                return float("inf")
            sp_list.append(ode_s["species"][0])
            ptx_list.append(ode_s["phi_tx"][0])
            ptl_list.append(ode_s["phi_tl"][0])

        ens = {
            "species": np.stack(sp_list, axis=0),
            "phi_tx": np.stack(ptx_list, axis=0),
            "phi_tl": np.stack(ptl_list, axis=0),
        }
        return evaluator.score_ensemble(cand, ens)["total_loss"]

    best_c = circuit.clone()
    best_score = eval_perturbed_ode(best_c)
    if not np.isfinite(best_score):
        return circuit

    for _ in range(n_iters):
        trial = mutator.perturb_continuous_vector(best_c, step_scale=0.35, allow_mode_flip=False)
        sc = eval_perturbed_ode(trial)
        if sc < best_score:
            best_c = trial
            best_score = sc

    return best_c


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
    # Bi-level SA evolution (`synthesize` / `scaffold` / `retune`)
    # -------------------------------------------------------------------------
    inner_steps = int(args.inner_steps)
    curr_circuit: Optional[ControllerCircuit] = None
    curr_ode_loss = float("inf")
    for attempt in range(25):
        cand = mutator.initial_circuit(attempt)
        tuned, ode_loss, ode_data = tune_continuous_parameters(
            cand,
            cl_sim,
            evaluator,
            mutator,
            t_grid_min,
            n_iters=max(6, inner_steps // 2),
            offspring=2,
            allow_mode_flip=(design_mode != "retune"),
        )
        if ode_data is not None and ode_loss < curr_ode_loss:
            curr_circuit = tuned
            curr_ode_loss = ode_loss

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

        if design_mode == "retune":
            cand = mutator.perturb_continuous_vector(curr_circuit, step_scale=0.6, allow_mode_flip=False)
            topo_changed = False
        else:
            cand, topo_changed = mutator.mutate_structure(curr_circuit)
            if not topo_changed:
                cand = mutator.perturb_continuous_vector(cand, step_scale=0.75, allow_mode_flip=True)

        # Inner continuous optimization loop on coupled ODE before stochastic scouting
        tuned_cand, ode_loss, ode_data = tune_continuous_parameters(
            cand,
            cl_sim,
            evaluator,
            mutator,
            t_grid_min,
            n_iters=inner_steps if topo_changed else max(4, inner_steps // 2),
            offspring=3,
            allow_mode_flip=(design_mode != "retune"),
        )
        if ode_data is None or not np.isfinite(ode_loss):
            continue
        ode_accepted += 1

        if ode_loss > curr_score * 1.45 + 0.35:
            continue

        scout_evaluated += 1
        scout_sim = cl_sim.simulate_rssa_ensemble(
            tuned_cand, t_grid_min, n_cells=int(args.k_scout), seed=int(rng.integers(1, 1_000_000))
        )
        cand_metrics = evaluator.score_ensemble(tuned_cand, scout_sim)
        cand_score = cand_metrics["total_loss"]

        delta = cand_score - curr_score
        if delta <= 0.0 or rng.random() < np.exp(-delta / max(temp, 1e-4)):
            curr_circuit = tuned_cand
            curr_score = cand_score
            archive.append((cand_score, tuned_cand.clone(), cand_metrics))
            archive.sort(key=lambda item: item[0])
            if len(archive) > 16:
                archive = archive[:16]

    top_k_audit = min(6, len(archive))
    audited_candidates: List[Dict[str, Any]] = []

    for rank_idx in range(top_k_audit):
        _, circ, scout_m = archive[rank_idx]
        # Intermediate uncertainty homotopy refinement before full Stage 3.3 Monte Carlo audit
        refined_circ = robust_refine_circuit(
            circ,
            spec,
            cl_sim,
            evaluator,
            mutator,
            t_grid_min,
            rng,
            plant_unc=float(args.plant_uncertainty),
            ctrl_unc=float(args.ctrl_uncertainty),
            n_iters=8,
        )
        audit_sim = cl_sim.simulate_rssa_ensemble(
            refined_circ,
            t_grid_min,
            n_cells=int(args.k_audit),
            seed=int(args.seed) * 1000 + rank_idx,
            plant_uncertainty=float(args.plant_uncertainty),
            ctrl_uncertainty=float(args.ctrl_uncertainty),
        )
        robust_m = evaluator.score_ensemble(refined_circ, audit_sim)

        n_srna = sum(1 for n in refined_circ.nodes if n.family == "srna")
        n_prot = sum(1 for n in refined_circ.nodes if n.family == "protein")

        audited_candidates.append({
            "island_id": int(args.seed),
            "branch": args.branch,
            "scout_loss": float(scout_m["total_loss"]),
            "robust_metrics": robust_m,
            "node_composition": {"srna": n_srna, "protein": n_prot},
            "circuit": refined_circ.to_dict(),
        })

    audited_candidates.sort(key=lambda item: item["robust_metrics"]["total_loss"])

    out_payload = {
        "system_name": spec.name,
        "design_mode": design_mode,
        "branch": args.branch,
        "island_id": int(args.seed),
        "search_stats": {
            "sa_steps": n_steps,
            "inner_steps": inner_steps,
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
        f"(Mean={bm['mean_cell_cost']:.4f}, CVaR_25={bm['cvar_25']:.4f}, "
        f"Swing={bm['swing_loss']:.3f}, Osc={bm['oscillation_loss']:.3f})"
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
