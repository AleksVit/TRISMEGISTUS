"""
TRISMEGISTUS — Module 3: Biophysical ODE & Stochastic RSSA Simulation Engine.

Provides:
- Two-channel host resource bus (Phi_TX, Phi_TL) and growth coupling mu(Phi_TL).
- Physical inertia relaxation filter for target trajectories and logic gates.
- Fast AST-compiled reaction propensities (converting 1/h rates to 1/min).
- Deterministic ODE solver (LSODA) and exact Rejection-based SSA (RSSA) ensemble runner.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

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
    Turns instant step functions (e.g. logic gates) into biophysically realizable trajectories.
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
    """
    Evaluates raw and inertia-smoothed reference trajectories for every target in spec.
    """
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
        fn(x, t_min, params, phi_tx, phi_tl, mu_per_min) -> rate_per_hour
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
# 3. SIMULATION RESULT CONTAINER & PLANT SIMULATOR
# =============================================================================

@dataclass
class SimulationTrajectorySet:
    t_grid_min: np.ndarray
    species: np.ndarray       # Shape: (n_cells, n_grid, n_species)
    phi_tx: np.ndarray        # Shape: (n_cells, n_grid)
    phi_tl: np.ndarray        # Shape: (n_cells, n_grid)
    mu_per_h: np.ndarray      # Shape: (n_cells, n_grid)
    metadata: Dict[str, Any] = field(default_factory=dict)


class PlantSimulator:
    """
    Universal host-aware simulator for both deterministic ODEs and exact RSSA.
    All YAML rates (1/h) are internally scaled to 1/min to match t_horizon_min.
    """

    def __init__(self, spec: ProblemSpec):
        self.spec = spec
        self.n_species = len(spec.species)
        self.n_reactions = len(spec.reactions)
        self.sp_idx = spec.species_index()

        self.x0 = np.array([s.x0 for s in spec.species], dtype=np.float64)
        self.w_tx = np.array([s.w_tx for s in spec.species], dtype=np.float64)
        self.w_tl = np.array([s.w_tl for s in spec.species], dtype=np.float64)
        self.mu_max_per_h = float(spec.host.mu_max)
        self.stoich = np.array(spec.stoich_matrix, dtype=np.float64)  # (n_species, n_reactions)

        param_keys = set(spec.parameters.keys())
        self.rate_fns = [
            compile_rate_function(rxn.rate, self.sp_idx, param_keys)
            for rxn in spec.reactions
        ]
        self.rxn_dep_indices: List[List[int]] = [
            sorted([self.sp_idx[v] for v in rxn.rate_vars if v in self.sp_idx])
            for rxn in spec.reactions
        ]

    def _eval_propensities_per_min(
        self,
        x: np.ndarray,
        t_min: float,
        params: Dict[str, float],
        u_mod: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        x_pos = np.maximum(x, 0.0)
        load_tx = float(np.dot(self.w_tx, x_pos))
        load_tl = float(np.dot(self.w_tl, x_pos))
        phi_tx = 1.0 / (1.0 + load_tx)
        phi_tl = 1.0 / (1.0 + load_tl)
        mu_per_h = self.mu_max_per_h * phi_tl

        props = np.empty(self.n_reactions, dtype=np.float64)
        for j, fn in enumerate(self.rate_fns):
            val_per_h = float(fn(x_pos, t_min, params, phi_tx, phi_tl, mu_per_h))
            props[j] = max(val_per_h, 0.0) / 60.0

        if u_mod is not None:
            props *= u_mod
        return props, phi_tx, phi_tl, mu_per_h

    def simulate_ode(
        self,
        t_grid_min: np.ndarray,
        param_overrides: Optional[Dict[str, float]] = None,
        u_func: Optional[Callable[[float, np.ndarray], np.ndarray]] = None,
    ) -> SimulationTrajectorySet:
        params = dict(self.spec.parameters)
        if param_overrides:
            params.update(param_overrides)

        def rhs(t: float, x: np.ndarray) -> np.ndarray:
            x_clean = np.maximum(x, 0.0)
            u_mod = u_func(t, x_clean) if u_func is not None else None
            props, _, _, _ = self._eval_propensities_per_min(x_clean, t, params, u_mod=u_mod)
            dx = self.stoich @ props
            # Prevent negative drift when a species hits zero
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

        traj = np.maximum(sol.y.T, 0.0)  # (n_grid, n_species)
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

    def _compute_rssa_upper_bounds(
        self,
        x_low: np.ndarray,
        x_high: np.ndarray,
        t_min: float,
        params: Dict[str, float],
    ) -> np.ndarray:
        """
        Computes upper propensity bounds a_bar_j over the fluctuation box [x_low, x_high].
        Since phi_tx and phi_tl are maximized at x_low, we bound resource bus at x_low
        and evaluate active species combinations in each reaction.
        """
        load_tx_min = float(np.dot(self.w_tx, x_low))
        load_tl_min = float(np.dot(self.w_tl, x_low))
        phi_tx_max = 1.0 / (1.0 + load_tx_min)
        phi_tl_max = 1.0 / (1.0 + load_tl_min)
        mu_max_box = self.mu_max_per_h * phi_tl_max

        a_bar = np.zeros(self.n_reactions, dtype=np.float64)
        x_work = x_high.copy()

        for j, fn in enumerate(self.rate_fns):
            deps = self.rxn_dep_indices[j]
            if not deps:
                val = float(fn(x_high, t_min, params, phi_tx_max, phi_tl_max, mu_max_box))
                a_bar[j] = max(val, 0.0) / 60.0
            elif len(deps) <= 3:
                # Exact corner enumeration over the <= 3 species entering reaction j
                best = 0.0
                n_corners = 1 << len(deps)
                for mask in range(n_corners):
                    for bit, sp_i in enumerate(deps):
                        x_work[sp_i] = x_high[sp_i] if (mask & (1 << bit)) else x_low[sp_i]
                    val = float(fn(x_work, t_min, params, phi_tx_max, phi_tl_max, mu_max_box))
                    if val > best:
                        best = val
                for sp_i in deps:
                    x_work[sp_i] = x_high[sp_i]
                a_bar[j] = max(best, 0.0) / 60.0
            else:
                val = float(fn(x_high, t_min, params, phi_tx_max, phi_tl_max, mu_max_box))
                a_bar[j] = 1.25 * max(val, 0.0) / 60.0

        return a_bar

    def simulate_rssa_single(
        self,
        t_grid_min: np.ndarray,
        rng: np.random.Generator,
        params: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Runs a single exact RSSA cell trajectory across t_grid_min."""
        n_grid = len(t_grid_min)
        traj = np.zeros((n_grid, self.n_species), dtype=np.float64)
        phi_tx_arr = np.zeros(n_grid, dtype=np.float64)
        phi_tl_arr = np.zeros(n_grid, dtype=np.float64)
        mu_arr = np.zeros(n_grid, dtype=np.float64)

        x = np.round(self.x0).astype(np.float64)
        t = float(t_grid_min[0])
        t_end = float(t_grid_min[-1])
        stoich_int = np.round(self.stoich).astype(np.float64)

        # Record initial grid point
        traj[0] = x
        p_tx, p_tl, mu_min = compute_host_bus(x, self.w_tx, self.w_tl, self.mu_max_per_h / 60.0)
        phi_tx_arr[0] = p_tx
        phi_tl_arr[0] = p_tl
        mu_arr[0] = mu_min * 60.0
        next_grid_idx = 1

        need_bounds = True
        x_low = np.zeros(self.n_species, dtype=np.float64)
        x_high = np.zeros(self.n_species, dtype=np.float64)
        a_bar = np.zeros(self.n_reactions, dtype=np.float64)
        a0_bar = 0.0

        while t < t_end and next_grid_idx < n_grid:
            if need_bounds:
                x_low = np.maximum(0.0, np.floor(0.85 * x) - 2.0)
                x_high = np.ceil(1.15 * x) + 3.0
                a_bar = self._compute_rssa_upper_bounds(x_low, x_high, t, params)
                a0_bar = float(np.sum(a_bar))
                need_bounds = False

            if a0_bar <= 1e-15:
                # System completely quiescent until t_end
                while next_grid_idx < n_grid:
                    traj[next_grid_idx] = x
                    phi_tx_arr[next_grid_idx] = p_tx
                    phi_tl_arr[next_grid_idx] = p_tl
                    mu_arr[next_grid_idx] = mu_min * 60.0
                    next_grid_idx += 1
                break

            # Draw candidate waiting time from upper bound total propensity
            r1 = max(float(rng.random()), 1e-16)
            tau = -np.log(r1) / a0_bar
            t_next = t + tau

            # Record all grid points crossed before next reaction event
            while next_grid_idx < n_grid and t_grid_min[next_grid_idx] <= t_next:
                traj[next_grid_idx] = x
                p_tx, p_tl, mu_min = compute_host_bus(x, self.w_tx, self.w_tl, self.mu_max_per_h / 60.0)
                phi_tx_arr[next_grid_idx] = p_tx
                phi_tl_arr[next_grid_idx] = p_tl
                mu_arr[next_grid_idx] = mu_min * 60.0
                next_grid_idx += 1

            t = t_next
            if t >= t_end or next_grid_idx >= n_grid:
                break

            # Select candidate reaction j proportional to a_bar
            r2 = float(rng.random()) * a0_bar
            cum = 0.0
            cand_j = self.n_reactions - 1
            for j in range(self.n_reactions):
                cum += a_bar[j]
                if cum >= r2:
                    cand_j = j
                    break

            # Evaluate exact propensity only for candidate reaction cand_j
            p_tx, p_tl, mu_min = compute_host_bus(x, self.w_tx, self.w_tl, self.mu_max_per_h / 60.0)
            exact_rate_h = float(
                self.rate_fns[cand_j](x, t, params, p_tx, p_tl, mu_min * 60.0)
            )
            a_exact = max(exact_rate_h, 0.0) / 60.0

            # Guard against non-monotonic bound underestimation
            if a_exact > a_bar[cand_j]:
                a_bar[cand_j] = 1.25 * a_exact
                a0_bar = float(np.sum(a_bar))

            r3 = float(rng.random()) * a_bar[cand_j]
            if r3 <= a_exact:
                # Accept reaction firing
                x_candidate = x + stoich_int[:, cand_j]
                if np.all(x_candidate >= 0.0):
                    x = x_candidate
                    if np.any(x < x_low) or np.any(x > x_high):
                        need_bounds = True

        return traj, phi_tx_arr, phi_tl_arr, mu_arr

    def simulate_rssa_ensemble(
        self,
        t_grid_min: np.ndarray,
        n_cells: int,
        seed: int = 42,
        param_uncertainty: float = 0.0,
    ) -> SimulationTrajectorySet:
        rng = np.random.default_rng(seed)
        n_grid = len(t_grid_min)
        all_species = np.zeros((n_cells, n_grid, self.n_species), dtype=np.float64)
        all_phi_tx = np.zeros((n_cells, n_grid), dtype=np.float64)
        all_phi_tl = np.zeros((n_cells, n_grid), dtype=np.float64)
        all_mu = np.zeros((n_cells, n_grid), dtype=np.float64)

        for c in range(n_cells):
            cell_params = dict(self.spec.parameters)
            if param_uncertainty > 0.0:
                for k, v in cell_params.items():
                    scale = rng.uniform(1.0 - param_uncertainty, 1.0 + param_uncertainty)
                    cell_params[k] = v * float(scale)

            sp_c, ptx_c, ptl_c, mu_c = self.simulate_rssa_single(t_grid_min, rng, cell_params)
            all_species[c] = sp_c
            all_phi_tx[c] = ptx_c
            all_phi_tl[c] = ptl_c
            all_mu[c] = mu_c

        return SimulationTrajectorySet(
            t_grid_min=t_grid_min,
            species=all_species,
            phi_tx=all_phi_tx,
            phi_tl=all_phi_tl,
            mu_per_h=all_mu,
            metadata={
                "solver": "RSSA",
                "n_cells": n_cells,
                "seed": seed,
                "param_uncertainty": param_uncertainty,
            },
        )


# =============================================================================
# 4. TRAJECTORY METRICS & OPEN-LOOP AUDIT
# =============================================================================

def evaluate_ensemble_metrics(
    spec: ProblemSpec,
    sim: SimulationTrajectorySet,
    ref_curves: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """
    Computes target tracking errors, safety ceiling violations, ribosome floor violations,
    and per-species dynamic ranges across all cells and all time points.
    """
    n_cells, n_grid, n_species = sim.species.shape
    sp_idx = spec.species_index()
    allowed = set(spec.species_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}

    # Build vectorized environment over shape (n_cells, n_grid)
    env: Dict[str, Any] = dict(spec.parameters)
    for name, idx in sp_idx.items():
        env[name] = sim.species[:, :, idx]
    env["t"] = np.broadcast_to(sim.t_grid_min[None, :], (n_cells, n_grid))
    env["phi_tx"] = sim.phi_tx
    env["phi_tl"] = sim.phi_tl
    env["mu"] = sim.mu_per_h

    # 1. Target tracking diagnostics
    target_metrics: Dict[str, Any] = {}
    for tgt in spec.objective.targets:
        obs_formula = SafeFormula(tgt.observable, allowed, context_label=tgt.name)
        obs_val = np.asarray(obs_formula.evaluate(env), dtype=np.float64)
        if obs_val.ndim == 0:
            obs_val = np.full((n_cells, n_grid), float(obs_val))

        y_ref = ref_curves[tgt.name]["smoothed"][None, :]
        ref_scale = max(float(np.max(np.abs(y_ref))), 1.0)
        rel_err = np.abs(obs_val - y_ref) / ref_scale

        target_metrics[tgt.name] = {
            "weight": tgt.weight,
            "eff_tau_min": tgt.eff_tau_min,
            "mean_rel_error": float(np.mean(rel_err)),
            "max_rel_error": float(np.max(rel_err)),
            "obs_mean_traj": np.mean(obs_val, axis=0).tolist(),
            "obs_std_traj": np.std(obs_val, axis=0).tolist(),
            "ref_smoothed_traj": ref_curves[tgt.name]["smoothed"].tolist(),
        }

    # 2. Safety ceilings across all time points
    ceiling_metrics: Dict[str, Any] = {}
    for sp_name, ceil_val in spec.objective.safety_ceilings.items():
        idx = sp_idx[sp_name]
        vals = sim.species[:, :, idx]
        viol_mask = vals > ceil_val
        excess = np.maximum(0.0, (vals - ceil_val) / ceil_val)
        ceiling_metrics[sp_name] = {
            "ceiling": float(ceil_val),
            "peak_95th": float(np.percentile(vals, 95)),
            "peak_max": float(np.max(vals)),
            "time_fraction_violated": float(np.mean(viol_mask)),
            "mean_squared_excess": float(np.mean(excess ** 2)),
        }

    # 3. Free ribosome floor check
    rib_floor = spec.objective.min_free_ribosomes
    rib_viol_mask = sim.phi_tl < rib_floor
    ribosome_metrics = {
        "min_free_ribosomes_floor": float(rib_floor),
        "mean_phi_tl": float(np.mean(sim.phi_tl)),
        "min_phi_tl_5th": float(np.percentile(sim.phi_tl, 5)),
        "time_fraction_violated": float(np.mean(rib_viol_mask)),
    }

    # 4. Per-species dynamic scales & summary trajectories
    species_stats: Dict[str, Any] = {}
    for name, idx in sp_idx.items():
        vals = sim.species[:, :, idx]
        p95 = float(np.percentile(vals, 95))
        scale = max(float(spec.species[idx].x0), p95, 1.0)
        species_stats[name] = {
            "scale": scale,
            "final_mean": float(np.mean(vals[:, -1])),
            "final_std": float(np.std(vals[:, -1])),
            "peak_mean": float(np.max(np.mean(vals, axis=0))),
            "mean_traj": np.mean(vals, axis=0).tolist(),
            "std_traj": np.std(vals, axis=0).tolist(),
        }

    return {
        "targets": target_metrics,
        "safety_ceilings": ceiling_metrics,
        "ribosome_pool": ribosome_metrics,
        "species": species_stats,
        "host_bus": {
            "phi_tx_mean_traj": np.mean(sim.phi_tx, axis=0).tolist(),
            "phi_tl_mean_traj": np.mean(sim.phi_tl, axis=0).tolist(),
            "mu_mean_traj": np.mean(sim.mu_per_h, axis=0).tolist(),
        },
    }
