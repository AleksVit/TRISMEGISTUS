"""
TRISMEGISTUS — Module 3: Biophysical ODE & Windowed Stochastic tRSSA Engine.

Provides:
- Two-channel host resource bus (Phi_TX, Phi_TL) and growth coupling mu(Phi_TL).
- Physical inertia relaxation filter for target trajectories and logic gates.
- Unified actuator interface u(t) in [0, 1]^M supporting:
    * 'repress'      : multiplies reaction rate by (1 - u_a)
    * 'activate'     : multiplies reaction rate by (1 + 4 * u_a)
    * 'srna_degrade' : adds discrete sRNA-mediated degradation channel k_max * u_a * X_target
- Deterministic ODE solver (LSODA) and exact time-windowed Rejection-based SSA
  (tRSSA) with Common Random Numbers (CRN) and shared plant parameter draws.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from lib.metrics import score_circuit_ensemble
from lib.spec import ProblemSpec, SAFE_FUNCTIONS, SafeFormula


# =============================================================================
# 1. HOST RESOURCE BUS & INERTIA SMOOTHING
# =============================================================================

def compute_host_bus(
    x: np.ndarray,
    w_tx: np.ndarray,
    w_tl: np.ndarray,
    mu_max_per_min: float,
) -> Tuple[float, float, float]:
    """
    Computes available RNAP fraction (phi_tx), ribosome fraction (phi_tl),
    and instantaneous cell growth/dilution rate mu (1/min).
    """
    x_pos = np.maximum(x, 0.0)
    load_tx = float(np.dot(w_tx, x_pos))
    load_tl = float(np.dot(w_tl, x_pos))
    phi_tx = 1.0 / (1.0 + load_tx)
    phi_tl = 1.0 / (1.0 + load_tl)
    mu = mu_max_per_min * phi_tl
    return phi_tx, phi_tl, mu


def smooth_reference_trajectory(
    t_grid_min: np.ndarray,
    y_ideal: np.ndarray,
    tau_min: float,
) -> np.ndarray:
    """
    Applies a first-order physical inertia filter:
        tau * dy_ref/dt + y_ref = y_ideal
    using an exact exponential integrator on t_grid_min.
    """
    y_ref = np.empty_like(y_ideal, dtype=np.float64)
    y_ref[0] = y_ideal[0]
    if tau_min <= 1e-6:
        return y_ideal.astype(np.float64, copy=True)

    for k in range(len(t_grid_min) - 1):
        dt = float(t_grid_min[k + 1] - t_grid_min[k])
        decay = float(np.exp(-dt / tau_min))
        y_mid = 0.5 * (y_ideal[k] + y_ideal[k + 1])
        y_ref[k + 1] = y_ref[k] * decay + y_mid * (1.0 - decay)
    return y_ref


def build_reference_trajectories(
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluates raw and inertia-smoothed reference trajectories for every target in spec."""
    sp_names = set(spec.species_names)
    builtin_names = {"t", "phi_tx", "phi_tl", "mu", "x", "y"}
    allowed = sp_names | set(spec.parameters.keys()) | builtin_names

    env: Dict[str, Any] = dict(spec.parameters)
    env["t"] = t_grid_min

    references: Dict[str, Dict[str, np.ndarray]] = {}
    for tgt in spec.objective.targets:
        if tgt.reference.type == "formula":
            formula = SafeFormula(tgt.reference.expr or "0.0", allowed, context_label=tgt.name)
            val = formula.evaluate(env)
            if np.ndim(val) == 0:
                y_ideal = np.full_like(t_grid_min, float(val), dtype=np.float64)
            else:
                y_ideal = np.asarray(val, dtype=np.float64)
        elif tgt.reference.type == "table":
            t_pts = np.asarray(tgt.reference.t_points, dtype=np.float64)
            y_pts = np.asarray(tgt.reference.y_points, dtype=np.float64)
            y_ideal = np.interp(t_grid_min, t_pts, y_pts)
        else:
            raise ValueError(f"Unsupported reference type: {tgt.reference.type}")

        y_smooth = smooth_reference_trajectory(t_grid_min, y_ideal, tgt.eff_tau_min)
        references[tgt.name] = {
            "ideal": y_ideal,
            "smoothed": y_smooth,
        }
    return references


# =============================================================================
# 2. FAST AST REACTION COMPILER
# =============================================================================

class _ReactionASTRewriter(ast.NodeTransformer):
    """Rewrites validated AST symbols into direct array/dict lookups x[i] and p['k']."""

    def __init__(self, sp_idx: Dict[str, int], param_keys: set[str]):
        self.sp_idx = sp_idx
        self.param_keys = param_keys

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in SAFE_FUNCTIONS or node.id in ("t", "phi_tx", "phi_tl", "mu"):
            return node
        if node.id in self.sp_idx:
            return ast.Subscript(
                value=ast.Name(id="x", ctx=ast.Load()),
                slice=ast.Constant(value=self.sp_idx[node.id]),
                ctx=ast.Load(),
            )
        if node.id in self.param_keys:
            return ast.Subscript(
                value=ast.Name(id="p", ctx=ast.Load()),
                slice=ast.Constant(value=node.id),
                ctx=ast.Load(),
            )
        return node


def compile_rate_function(
    expr: str,
    sp_idx: Dict[str, int],
    param_keys: set[str],
) -> Callable[[np.ndarray, float, Dict[str, float], float, float, float], float]:
    """
    Compiles a validated rate string into a fast callable:
        fn(x, t_min, params, phi_tx, phi_tl, mu_per_h) -> rate_per_hour
    """
    tree = ast.parse(expr, mode="eval")
    rewriter = _ReactionASTRewriter(sp_idx, param_keys)
    new_body = rewriter.visit(tree.body)
    lambda_node = ast.Expression(
        body=ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[
                    ast.arg(arg="x"),
                    ast.arg(arg="t"),
                    ast.arg(arg="p"),
                    ast.arg(arg="phi_tx"),
                    ast.arg(arg="phi_tl"),
                    ast.arg(arg="mu"),
                ],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=new_body,
        )
    )
    ast.fix_missing_locations(lambda_node)
    code = compile(lambda_node, filename="<rxn_rate>", mode="eval")
    ns: Dict[str, Any] = {"__builtins__": {}}
    ns.update(SAFE_FUNCTIONS)
    return eval(code, ns, {})


# =============================================================================
# 3. SIMULATION RESULT CONTAINER & WINDOW CACHE
# =============================================================================

@dataclass
class SimulationTrajectorySet:
    t_grid_min: np.ndarray
    species: np.ndarray       # Shape: (n_cells, n_grid, n_species)
    phi_tx: np.ndarray        # Shape: (n_cells, n_grid)
    phi_tl: np.ndarray        # Shape: (n_cells, n_grid)
    mu_per_h: np.ndarray      # Shape: (n_cells, n_grid)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _WindowCache:
    bounds: List[float]
    t_samples: List[np.ndarray]
    u_upper: List[Optional[np.ndarray]]
    u_lower: List[Optional[np.ndarray]]


# =============================================================================
# 4. PLANT SIMULATOR (ODE + WINDOWED tRSSA WITH CRN)
# =============================================================================

class PlantSimulator:
    """
    Universal host-aware simulator for both deterministic ODEs and exact
    time-windowed Rejection-based SSA (tRSSA).
    Supports open-loop execution as well as closed-loop / Oracle actuator profiles u(t).
    """

    ACTIVATE_GAIN = 4.0  # Max fold-increase = 1 + 4.0 = 5x at u = 1.0

    def __init__(self, spec: ProblemSpec):
        self.spec = spec
        self.n_species = len(spec.species)
        self.n_plant_rxns = len(spec.reactions)
        self.sp_idx = spec.species_index()
        self.rxn_idx = {r.id: idx for idx, r in enumerate(spec.reactions)}

        self.x0 = np.array([s.x0 for s in spec.species], dtype=np.float64)
        self.w_tx = np.array([s.w_tx for s in spec.species], dtype=np.float64)
        self.w_tl = np.array([s.w_tl for s in spec.species], dtype=np.float64)
        self.has_host_load = bool(np.any(self.w_tx > 0.0) or np.any(self.w_tl > 0.0))
        self.mu_max_per_h = float(spec.host.mu_max)

        param_keys = set(spec.parameters.keys())
        self.rate_fns = [
            compile_rate_function(rxn.rate, self.sp_idx, param_keys)
            for rxn in spec.reactions
        ]
        self.rxn_dep_indices: List[List[int]] = [
            sorted([self.sp_idx[v] for v in rxn.rate_vars if v in self.sp_idx])
            for rxn in spec.reactions
        ]
        self.rxn_is_t_dep: List[bool] = [
            ("t" in rxn.rate_vars) for rxn in spec.reactions
        ]
        self.rxn_uses_bus: List[bool] = [
            bool(set(rxn.rate_vars) & {"phi_tx", "phi_tl", "mu"}) for rxn in spec.reactions
        ]
        self.t_dep_rxn_indices: List[int] = [
            j for j, flag in enumerate(self.rxn_is_t_dep) if flag
        ]

        # Build actuator bindings ONLY from active actuators permitted by spec
        active_acts = spec.active_actuators()
        self.n_actuators = len(active_acts)
        self.rxn_actuators: List[Tuple[int, str, int]] = []    # (act_idx, mode, rxn_idx)
        self.srna_actuators: List[Tuple[int, int, float]] = []  # (act_idx, sp_idx, k_max_per_min)
        self.rxn_act_map: Dict[int, List[Tuple[int, str]]] = {}

        extra_stoich_cols: List[List[float]] = []
        for act_idx, act in enumerate(active_acts):
            if act.mode in ("repress", "activate"):
                r_i = self.rxn_idx[act.reaction]  # type: ignore[index]
                self.rxn_actuators.append((act_idx, act.mode, r_i))
                self.rxn_act_map.setdefault(r_i, []).append((act_idx, act.mode))

            elif act.mode == "srna_degrade":
                s_i = self.sp_idx[act.target_species]  # type: ignore[index]
                tau_s = max(float(spec.species[s_i].tau_min), 0.5)
                k_max_per_min = 10.0 / tau_s
                self.srna_actuators.append((act_idx, s_i, k_max_per_min))
                col = [0.0] * self.n_species
                col[s_i] = -1.0
                extra_stoich_cols.append(col)

        base_stoich = np.array(spec.stoich_matrix, dtype=np.float64)
        if extra_stoich_cols:
            extra_mat = np.array(extra_stoich_cols, dtype=np.float64).T
            self.stoich = np.hstack([base_stoich, extra_mat])
        else:
            self.stoich = base_stoich

        self.total_rxns = self.n_plant_rxns + len(self.srna_actuators)
        stoich_int = np.round(self.stoich).astype(np.float64)
        self._stoich_nz: List[List[Tuple[int, float]]] = [
            [(s_i, float(stoich_int[s_i, r_j])) for s_i in range(self.n_species) if stoich_int[s_i, r_j] != 0.0]
            for r_j in range(self.total_rxns)
        ]

    def _interp_u(self, t_min: float, t_grid_min: np.ndarray, u_profile: np.ndarray) -> np.ndarray:
        """Linearly interpolates actuator vector u(t) of shape (n_actuators,) at time t_min."""
        if t_min <= t_grid_min[0]:
            return u_profile[0]
        if t_min >= t_grid_min[-1]:
            return u_profile[-1]
        idx = int(np.searchsorted(t_grid_min, t_min, side="right")) - 1
        idx = max(0, min(idx, len(t_grid_min) - 2))
        t0, t1 = float(t_grid_min[idx]), float(t_grid_min[idx + 1])
        alpha = (t_min - t0) / max(t1 - t0, 1e-12)
        return (1.0 - alpha) * u_profile[idx] + alpha * u_profile[idx + 1]

    def _validate_u_profile(self, t_grid_min: np.ndarray, u_profile: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if u_profile is None:
            return None
        arr = np.asarray(u_profile, dtype=np.float64)
        expected = (len(t_grid_min), self.n_actuators)
        if arr.shape != expected:
            raise ValueError(f"u_profile must have shape {expected}, got {arr.shape}.")
        return np.clip(arr, 0.0, 1.0)

    def _eval_propensities_per_min(
        self,
        x: np.ndarray,
        t_min: float,
        params: Dict[str, float],
        u_vec: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        x_pos = np.maximum(x, 0.0)
        load_tx = float(np.dot(self.w_tx, x_pos))
        load_tl = float(np.dot(self.w_tl, x_pos))
        phi_tx = 1.0 / (1.0 + load_tx)
        phi_tl = 1.0 / (1.0 + load_tl)
        mu_per_h = self.mu_max_per_h * phi_tl

        props = np.zeros(self.total_rxns, dtype=np.float64)
        for j, fn in enumerate(self.rate_fns):
            val_per_h = float(fn(x_pos, t_min, params, phi_tx, phi_tl, mu_per_h))
            props[j] = max(val_per_h, 0.0) / 60.0

        if u_vec is not None:
            for act_idx, mode, r_i in self.rxn_actuators:
                u_val = float(np.clip(u_vec[act_idx], 0.0, 1.0))
                if mode == "repress":
                    props[r_i] *= max(0.0, 1.0 - u_val)
                elif mode == "activate":
                    props[r_i] *= 1.0 + self.ACTIVATE_GAIN * u_val

            for m_idx, (act_idx, s_i, k_max_min) in enumerate(self.srna_actuators):
                u_val = float(np.clip(u_vec[act_idx], 0.0, 1.0))
                props[self.n_plant_rxns + m_idx] = k_max_min * u_val * x_pos[s_i]

        return props, phi_tx, phi_tl, mu_per_h

    def _eval_single_propensity_per_min(
        self,
        rxn_j: int,
        x: np.ndarray,
        t_min: float,
        params: Dict[str, float],
        u_vec: Optional[np.ndarray],
        phi_tx: float,
        phi_tl: float,
        mu_per_h: float,
    ) -> float:
        if rxn_j < self.n_plant_rxns:
            val_per_h = float(self.rate_fns[rxn_j](x, t_min, params, phi_tx, phi_tl, mu_per_h))
            prop = max(val_per_h, 0.0) / 60.0
            if u_vec is not None and rxn_j in self.rxn_act_map:
                for act_idx, mode in self.rxn_act_map[rxn_j]:
                    u_val = float(np.clip(u_vec[act_idx], 0.0, 1.0))
                    if mode == "repress":
                        prop *= max(0.0, 1.0 - u_val)
                    elif mode == "activate":
                        prop *= 1.0 + self.ACTIVATE_GAIN * u_val
            return prop
        m_idx = rxn_j - self.n_plant_rxns
        act_idx, s_i, k_max_min = self.srna_actuators[m_idx]
        if u_vec is None:
            return 0.0
        u_val = float(np.clip(u_vec[act_idx], 0.0, 1.0))
        return k_max_min * u_val * max(float(x[s_i]), 0.0)

    def simulate_ode(
        self,
        t_grid_min: np.ndarray,
        param_overrides: Optional[Dict[str, float]] = None,
        u_profile: Optional[np.ndarray] = None,
    ) -> SimulationTrajectorySet:
        params = dict(self.spec.parameters)
        if param_overrides:
            params.update(param_overrides)
        u_arr = self._validate_u_profile(t_grid_min, u_profile)

        def rhs(t: float, x: np.ndarray) -> np.ndarray:
            x_clean = np.maximum(x, 0.0)
            u_vec = self._interp_u(t, t_grid_min, u_arr) if u_arr is not None else None
            props, _, _, _ = self._eval_propensities_per_min(x_clean, t, params, u_vec=u_vec)
            dx = self.stoich @ props
            dx = np.where((x <= 0.0) & (dx < 0.0), 0.0, dx)
            return dx

        sol = solve_ivp(
            rhs,
            t_span=(float(t_grid_min[0]), float(t_grid_min[-1])),
            y0=self.x0.copy(),
            t_eval=t_grid_min,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success:
            raise RuntimeError(f"ODE solver failed: {sol.message}")

        traj = np.maximum(sol.y.T, 0.0)
        n_grid = len(t_grid_min)
        phi_tx_arr = np.empty(n_grid, dtype=np.float64)
        phi_tl_arr = np.empty(n_grid, dtype=np.float64)
        mu_arr = np.empty(n_grid, dtype=np.float64)

        for k in range(n_grid):
            p_tx, p_tl, mu_min = compute_host_bus(
                traj[k], self.w_tx, self.w_tl, self.mu_max_per_h / 60.0
            )
            phi_tx_arr[k] = p_tx
            phi_tl_arr[k] = p_tl
            mu_arr[k] = mu_min * 60.0

        return SimulationTrajectorySet(
            t_grid_min=t_grid_min,
            species=traj[None, :, :],
            phi_tx=phi_tx_arr[None, :],
            phi_tl=phi_tl_arr[None, :],
            mu_per_h=mu_arr[None, :],
            metadata={"solver": "ODE_LSODA"},
        )

    def _build_time_windows(
        self,
        t_grid_min: np.ndarray,
        params: Dict[str, float],
        u_profile: Optional[np.ndarray],
        max_window_dt_min: Optional[float] = None,
        legacy_single_window: bool = False,
    ) -> _WindowCache:
        """
        Partitions [t0, t_end] into windows adapted to steep fronts in t-dependent
        reaction rates (e.g. step inputs) and actuator changes u(t).
        """
        t0 = float(t_grid_min[0])
        t_end = float(t_grid_min[-1])
        if legacy_single_window or (not self.t_dep_rxn_indices and u_profile is None):
            u_hi = np.max(u_profile, axis=0) if u_profile is not None else None
            u_lo = np.min(u_profile, axis=0) if u_profile is not None else None
            return _WindowCache(
                bounds=[t0, t_end],
                t_samples=[np.array([t0], dtype=np.float64)],
                u_upper=[u_hi],
                u_lower=[u_lo],
            )

        horizon = max(t_end - t0, 1e-6)
        base_dt = (
            float(max_window_dt_min)
            if max_window_dt_min is not None
            else min(5.0, max(horizon / 60.0, 0.5))
        )
        n_base = int(min(400, max(2, math.ceil(horizon / max(base_dt, 1e-3)) + 1)))
        pts = set(float(t) for t in np.linspace(t0, t_end, n_base))

        # Auto-refine steep fronts of time-dependent reactions without hardcoding times
        if self.t_dep_rxn_indices:
            probe_t = np.linspace(t0, t_end, 401)
            x_probe = np.maximum(self.x0, 1.0)
            for j in self.t_dep_rxn_indices:
                fn = self.rate_fns[j]
                vals = np.array(
                    [float(fn(x_probe, float(tp), params, 1.0, 1.0, self.mu_max_per_h)) for tp in probe_t],
                    dtype=np.float64,
                )
                scale = max(float(np.max(np.abs(vals))), 1e-6)
                diffs = np.abs(np.diff(vals))
                for idx in np.where(diffs > 0.04 * scale)[0]:
                    ta, tb = float(probe_t[idx]), float(probe_t[idx + 1])
                    for ts in np.linspace(ta, tb, 5):
                        pts.add(float(ts))

        # Refine intervals where actuator profile changes quickly
        if u_profile is not None and len(t_grid_min) >= 2:
            du = np.max(np.abs(np.diff(u_profile, axis=0)), axis=1)
            for k in np.where(du > 0.05)[0]:
                ta, tb = float(t_grid_min[k]), float(t_grid_min[k + 1])
                pts.add(ta)
                pts.add(tb)
                if tb - ta > 2.0:
                    pts.add(0.5 * (ta + tb))

        sorted_pts = sorted(pts)
        bounds: List[float] = [sorted_pts[0]]
        for p in sorted_pts[1:]:
            if p - bounds[-1] > 1e-6:
                bounds.append(p)
        if bounds[-1] < t_end:
            bounds.append(t_end)
        else:
            bounds[-1] = t_end

        t_samples_list: List[np.ndarray] = []
        u_upper_list: List[Optional[np.ndarray]] = []
        u_lower_list: List[Optional[np.ndarray]] = []
        for i in range(len(bounds) - 1):
            ta, tb = bounds[i], bounds[i + 1]
            t_samples_list.append(np.linspace(ta, tb, 5, dtype=np.float64))
            if u_profile is not None:
                samples_u = [
                    self._interp_u(ta, t_grid_min, u_profile),
                    self._interp_u(tb, t_grid_min, u_profile),
                ]
                mask = (t_grid_min > ta) & (t_grid_min < tb)
                if np.any(mask):
                    samples_u.extend(u_profile[mask])
                stacked = np.vstack(samples_u)
                u_upper_list.append(np.max(stacked, axis=0))
                u_lower_list.append(np.min(stacked, axis=0))
            else:
                u_upper_list.append(None)
                u_lower_list.append(None)

        return _WindowCache(
            bounds=bounds,
            t_samples=t_samples_list,
            u_upper=u_upper_list,
            u_lower=u_lower_list,
        )

    def _compute_trssa_upper_bounds(
        self,
        x_low: np.ndarray,
        x_high: np.ndarray,
        t_samples: np.ndarray,
        params: Dict[str, float],
        u_upper: Optional[np.ndarray] = None,
        u_lower: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes valid upper propensity bounds a_bar_j over fluctuation box
        [x_low, x_high] and time window samples t_samples.
        """
        load_tx_min = float(np.dot(self.w_tx, x_low))
        load_tl_min = float(np.dot(self.w_tl, x_low))
        phi_tx_max = 1.0 / (1.0 + load_tx_min)
        phi_tl_max = 1.0 / (1.0 + load_tl_min)
        mu_max_box = self.mu_max_per_h * phi_tl_max

        load_tx_max = float(np.dot(self.w_tx, x_high))
        load_tl_max = float(np.dot(self.w_tl, x_high))
        phi_tx_min = 1.0 / (1.0 + load_tx_max)
        phi_tl_min = 1.0 / (1.0 + load_tl_max)
        mu_min_box = self.mu_max_per_h * phi_tl_min

        a_bar = np.zeros(self.total_rxns, dtype=np.float64)
        x_work = x_high.copy()
        x_mid = 0.5 * (x_low + x_high)

        for j, fn in enumerate(self.rate_fns):
            deps = self.rxn_dep_indices[j]
            is_t = self.rxn_is_t_dep[j]
            t_list = t_samples if is_t else t_samples[:1]
            if self.rxn_uses_bus[j] and self.has_host_load:
                bus_pairs = (
                    (phi_tx_max, phi_tl_max, mu_max_box),
                    (phi_tx_min, phi_tl_min, mu_min_box),
                )
            else:
                bus_pairs = ((phi_tx_max, phi_tl_max, mu_max_box),)

            best = 0.0
            if not deps:
                for ts in t_list:
                    tf = float(ts)
                    for ptx, ptl, mub in bus_pairs:
                        val = float(fn(x_high, tf, params, ptx, ptl, mub))
                        if val > best:
                            best = val
            elif len(deps) <= 3:
                n_corners = 1 << len(deps)
                for ts in t_list:
                    tf = float(ts)
                    for mask in range(n_corners):
                        for bit, sp_i in enumerate(deps):
                            x_work[sp_i] = x_high[sp_i] if (mask & (1 << bit)) else x_low[sp_i]
                        for ptx, ptl, mub in bus_pairs:
                            val = float(fn(x_work, tf, params, ptx, ptl, mub))
                            if val > best:
                                best = val
                for sp_i in deps:
                    x_work[sp_i] = x_high[sp_i]
            else:
                for ts in t_list:
                    tf = float(ts)
                    for x_probe in (x_low, x_mid, x_high):
                        for ptx, ptl, mub in bus_pairs:
                            val = float(fn(x_probe, tf, params, ptx, ptl, mub))
                            if val > best:
                                best = val
                best *= 1.35

            margin = 1.05 if is_t else 1.0
            a_bar[j] = margin * max(best, 0.0) / 60.0

        if u_upper is not None:
            for act_idx, mode, r_i in self.rxn_actuators:
                if mode == "activate":
                    a_bar[r_i] *= 1.0 + self.ACTIVATE_GAIN * float(np.clip(u_upper[act_idx], 0.0, 1.0))
                elif mode == "repress" and u_lower is not None:
                    a_bar[r_i] *= max(0.0, 1.0 - float(np.clip(u_lower[act_idx], 0.0, 1.0)))

            for m_idx, (act_idx, s_i, k_max_min) in enumerate(self.srna_actuators):
                u_hi = float(np.clip(u_upper[act_idx], 0.0, 1.0))
                a_bar[self.n_plant_rxns + m_idx] = k_max_min * u_hi * x_high[s_i]

        return a_bar

    def sample_cell_parameters(
        self,
        n_cells: int,
        seed: int = 42,
        param_uncertainty: float = 0.0,
    ) -> List[Dict[str, float]]:
        """
        Generates reproducible per-cell plant parameter dicts using independent
        SeedSequence streams so pre_denoise, post_denoise, and quantized audits
        share the exact same cell-to-cell host variability.
        """
        out: List[Dict[str, float]] = []
        for c in range(n_cells):
            cell_params = dict(self.spec.parameters)
            if param_uncertainty > 0.0:
                param_ss = np.random.SeedSequence([int(seed), c]).spawn(2)[0]
                param_rng = np.random.default_rng(param_ss)
                for k, v in cell_params.items():
                    scale = param_rng.uniform(1.0 - param_uncertainty, 1.0 + param_uncertainty)
                    cell_params[k] = v * float(scale)
            out.append(cell_params)
        return out

    def simulate_trssa_single(
        self,
        t_grid_min: np.ndarray,
        rng: np.random.Generator,
        params: Dict[str, float],
        u_profile: Optional[np.ndarray] = None,
        window_cache: Optional[_WindowCache] = None,
        max_window_dt_min: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Runs a single exact time-windowed tRSSA trajectory across t_grid_min."""
        n_grid = len(t_grid_min)
        traj = np.zeros((n_grid, self.n_species), dtype=np.float64)
        phi_tx_arr = np.zeros(n_grid, dtype=np.float64)
        phi_tl_arr = np.zeros(n_grid, dtype=np.float64)
        mu_arr = np.zeros(n_grid, dtype=np.float64)

        cache = window_cache or self._build_time_windows(
            t_grid_min, params, u_profile, max_window_dt_min=max_window_dt_min
        )
        bounds = cache.bounds
        n_win = len(bounds) - 1

        x = np.round(self.x0).astype(np.float64)
        t = float(t_grid_min[0])
        t_end = float(t_grid_min[-1])
        p_tx, p_tl, mu_min = compute_host_bus(x, self.w_tx, self.w_tl, self.mu_max_per_h / 60.0)

        traj[0] = x
        phi_tx_arr[0] = p_tx
        phi_tl_arr[0] = p_tl
        mu_arr[0] = mu_min * 60.0
        next_grid_idx = 1

        win_idx = 0
        need_bounds = True
        bound_violations = 0
        x_low = np.zeros(self.n_species, dtype=np.float64)
        x_high = np.zeros(self.n_species, dtype=np.float64)
        a_bar = np.zeros(self.total_rxns, dtype=np.float64)
        a0_bar = 0.0

        while win_idx < n_win and next_grid_idx < n_grid:
            t_w_end = bounds[win_idx + 1]
            t_samples = cache.t_samples[win_idx]
            u_upper = cache.u_upper[win_idx]
            u_lower = cache.u_lower[win_idx]

            if need_bounds:
                x_low = np.maximum(0.0, np.floor(0.85 * x) - 2.0)
                x_high = np.ceil(1.15 * x) + 3.0
                a_bar = self._compute_trssa_upper_bounds(
                    x_low, x_high, t_samples, params, u_upper=u_upper, u_lower=u_lower
                )
                a0_bar = float(np.sum(a_bar))
                need_bounds = False

            if a0_bar <= 1e-15:
                # Advance only to the end of the current window (future windows may activate)
                while next_grid_idx < n_grid and t_grid_min[next_grid_idx] <= t_w_end + 1e-12:
                    traj[next_grid_idx] = x
                    phi_tx_arr[next_grid_idx] = p_tx
                    phi_tl_arr[next_grid_idx] = p_tl
                    mu_arr[next_grid_idx] = mu_min * 60.0
                    next_grid_idx += 1
                t = t_w_end
                win_idx += 1
                need_bounds = True
                continue

            r1 = max(rng.random(), 1e-16)
            tau = -math.log(r1) / a0_bar
            t_next = t + tau

            if t_next > t_w_end:
                while next_grid_idx < n_grid and t_grid_min[next_grid_idx] <= t_w_end + 1e-12:
                    traj[next_grid_idx] = x
                    phi_tx_arr[next_grid_idx] = p_tx
                    phi_tl_arr[next_grid_idx] = p_tl
                    mu_arr[next_grid_idx] = mu_min * 60.0
                    next_grid_idx += 1
                t = t_w_end
                win_idx += 1
                need_bounds = True
                continue

            while next_grid_idx < n_grid and t_grid_min[next_grid_idx] <= t_next:
                traj[next_grid_idx] = x
                phi_tx_arr[next_grid_idx] = p_tx
                phi_tl_arr[next_grid_idx] = p_tl
                mu_arr[next_grid_idx] = mu_min * 60.0
                next_grid_idx += 1

            t = t_next
            if t >= t_end or next_grid_idx >= n_grid:
                break

            r2 = rng.random() * a0_bar
            cum = 0.0
            cand_j = self.total_rxns - 1
            for j in range(self.total_rxns):
                bj = a_bar[j]
                if bj > 0.0:
                    cum += bj
                    if cum >= r2:
                        cand_j = j
                        break

            u_vec = self._interp_u(t, t_grid_min, u_profile) if u_profile is not None else None
            a_exact = self._eval_single_propensity_per_min(
                cand_j, x, t, params, u_vec, p_tx, p_tl, mu_min * 60.0
            )

            if a_exact > a_bar[cand_j]:
                bound_violations += 1
                a_bar[cand_j] = 1.25 * a_exact
                a0_bar = float(np.sum(a_bar))

            if rng.random() * a_bar[cand_j] <= a_exact:
                nz = self._stoich_nz[cand_j]
                can_fire = True
                for sp_i, delta in nz:
                    if x[sp_i] + delta < 0.0:
                        can_fire = False
                        break
                if can_fire:
                    for sp_i, delta in nz:
                        x[sp_i] += delta
                    p_tx, p_tl, mu_min = compute_host_bus(
                        x, self.w_tx, self.w_tl, self.mu_max_per_h / 60.0
                    )
                    for sp_i, _ in nz:
                        if x[sp_i] < x_low[sp_i] or x[sp_i] > x_high[sp_i]:
                            need_bounds = True
                            break

        return traj, phi_tx_arr, phi_tl_arr, mu_arr, bound_violations

    def simulate_rssa_single(
        self,
        t_grid_min: np.ndarray,
        rng: np.random.Generator,
        params: Dict[str, float],
        u_profile: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Backward-compatible wrapper around simulate_trssa_single."""
        u_arr = self._validate_u_profile(t_grid_min, u_profile)
        sp, ptx, ptl, mu, _ = self.simulate_trssa_single(t_grid_min, rng, params, u_profile=u_arr)
        return sp, ptx, ptl, mu

    def simulate_trssa_ensemble(
        self,
        t_grid_min: np.ndarray,
        n_cells: int,
        seed: int = 42,
        param_uncertainty: float = 0.0,
        u_profile: Optional[np.ndarray] = None,
        use_crn: bool = True,
        cell_param_overrides: Optional[List[Dict[str, float]]] = None,
        max_window_dt_min: Optional[float] = None,
        legacy_single_window: bool = False,
    ) -> SimulationTrajectorySet:
        u_arr = self._validate_u_profile(t_grid_min, u_profile)
        n_grid = len(t_grid_min)
        all_species = np.zeros((n_cells, n_grid, self.n_species), dtype=np.float64)
        all_phi_tx = np.zeros((n_cells, n_grid), dtype=np.float64)
        all_phi_tl = np.zeros((n_cells, n_grid), dtype=np.float64)
        all_mu = np.zeros((n_cells, n_grid), dtype=np.float64)

        if cell_param_overrides is not None and len(cell_param_overrides) != n_cells:
            raise ValueError(
                f"cell_param_overrides length ({len(cell_param_overrides)}) must equal n_cells ({n_cells})."
            )

        # Window structure is shared across the ensemble (detected on nominal params)
        cache = self._build_time_windows(
            t_grid_min,
            self.spec.parameters,
            u_arr,
            max_window_dt_min=max_window_dt_min,
            legacy_single_window=legacy_single_window,
        )

        seq_rng = np.random.default_rng(seed) if not use_crn else None
        total_violations = 0

        for c in range(n_cells):
            if use_crn:
                param_ss, rxn_ss = np.random.SeedSequence([int(seed), c]).spawn(2)
                param_rng = np.random.default_rng(param_ss)
                rxn_rng = np.random.default_rng(rxn_ss)
            else:
                param_rng = seq_rng  # type: ignore[assignment]
                rxn_rng = seq_rng    # type: ignore[assignment]

            if cell_param_overrides is not None:
                cell_params = dict(self.spec.parameters)
                cell_params.update(cell_param_overrides[c])
            else:
                cell_params = dict(self.spec.parameters)
                if param_uncertainty > 0.0:
                    for k, v in cell_params.items():
                        scale = param_rng.uniform(1.0 - param_uncertainty, 1.0 + param_uncertainty)
                        cell_params[k] = v * float(scale)

            sp_c, ptx_c, ptl_c, mu_c, n_viol = self.simulate_trssa_single(
                t_grid_min, rxn_rng, cell_params, u_profile=u_arr, window_cache=cache
            )
            all_species[c] = sp_c
            all_phi_tx[c] = ptx_c
            all_phi_tl[c] = ptl_c
            all_mu[c] = mu_c
            total_violations += n_viol

        return SimulationTrajectorySet(
            t_grid_min=t_grid_min,
            species=all_species,
            phi_tx=all_phi_tx,
            phi_tl=all_phi_tl,
            mu_per_h=all_mu,
            metadata={
                "solver": "RSSA_LEGACY" if legacy_single_window else "tRSSA",
                "n_cells": n_cells,
                "seed": seed,
                "use_crn": use_crn,
                "param_uncertainty": param_uncertainty,
                "n_windows": len(cache.bounds) - 1,
                "bound_violations": int(total_violations),
            },
        )

    def simulate_rssa_ensemble(
        self,
        t_grid_min: np.ndarray,
        n_cells: int,
        seed: int = 42,
        param_uncertainty: float = 0.0,
        u_profile: Optional[np.ndarray] = None,
        use_crn: bool = True,
        cell_param_overrides: Optional[List[Dict[str, float]]] = None,
        max_window_dt_min: Optional[float] = None,
        solver: str = "trssa",
    ) -> SimulationTrajectorySet:
        """Backward-compatible ensemble runner defaulting to exact windowed tRSSA."""
        return self.simulate_trssa_ensemble(
            t_grid_min=t_grid_min,
            n_cells=n_cells,
            seed=seed,
            param_uncertainty=param_uncertainty,
            u_profile=u_profile,
            use_crn=use_crn,
            cell_param_overrides=cell_param_overrides,
            max_window_dt_min=max_window_dt_min,
            legacy_single_window=(solver == "rssa_legacy"),
        )


# =============================================================================
# 5. TRAJECTORY METRICS WRAPPER (DELEGATES TO lib/metrics.py)
# =============================================================================

def evaluate_ensemble_metrics(
    spec: ProblemSpec,
    sim: SimulationTrajectorySet,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
    oracle_targets: Optional[Dict[str, np.ndarray]] = None,
    oracle_stds: Optional[Dict[str, np.ndarray]] = None,
    oracle_failure_baseline: Optional[Dict[str, Any]] = None,
    circuit_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Backward-compatible entry point backed by lib.metrics.score_circuit_ensemble().
    """
    return score_circuit_ensemble(
        spec=spec,
        t_grid_min=sim.t_grid_min,
        species=sim.species,
        phi_tx=sim.phi_tx,
        phi_tl=sim.phi_tl,
        mu_per_h=sim.mu_per_h,
        ref_curves=ref_curves,
        oracle_targets=oracle_targets,
        oracle_stds=oracle_stds,
        oracle_failure_baseline=oracle_failure_baseline,
        circuit_dict=circuit_dict,
    )
