"""
TRISMEGISTUS — JAX Autodiff Plant Compiler.

Compiles YAML reaction rate expressions and target observables via Python AST
into pure, JIT- and vmap-compatible JAX callables (zero eval(), zero NumPy in
traced code). Explicitly converts rate units from 1/hour to 1/minute.
"""

from __future__ import annotations

import ast
import functools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import diffrax
import jax.numpy as jnp
import numpy as np

from lib.sim_kernels import build_reference_trajectories
from lib.spec import ProblemSpec

DT_MIN_TO_H: float = 1.0 / 60.0


# =============================================================================
# 1. NUMERICALLY SAFE JAX PRIMITIVES FOR AST COMPILATION
# =============================================================================

def _safe_exp(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.exp(jnp.clip(x, -80.0, 80.0))


def _safe_log(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.log(jnp.maximum(x, 1e-12))


def _safe_sqrt(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sqrt(jnp.maximum(x, 1e-12))


def _safe_min(*args: jnp.ndarray) -> jnp.ndarray:
    return functools.reduce(jnp.minimum, args)


def _safe_max(*args: jnp.ndarray) -> jnp.ndarray:
    return functools.reduce(jnp.maximum, args)


_SAFE_JAX_FUNCS: Dict[str, Callable[..., jnp.ndarray]] = {
    "exp": _safe_exp,
    "log": _safe_log,
    "sqrt": _safe_sqrt,
    "abs": jnp.abs,
    "sin": jnp.sin,
    "cos": jnp.cos,
    "tanh": jnp.tanh,
    "min": _safe_min,
    "max": _safe_max,
    "minimum": jnp.minimum,
    "maximum": jnp.maximum,
    "clip": jnp.clip,
    "where": jnp.where,
}

_BIN_OPS: Dict[type, Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _build_ast_node_fn(
    node: ast.AST,
    allowed_names: Set[str],
    context_label: str,
) -> Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float, bool)):
            raise ValueError(f"[{context_label}] Disallowed constant {node.value!r}")
        val = jnp.asarray(float(node.value), dtype=jnp.float64)
        return lambda _env, _v=val: _v

    if isinstance(node, ast.Name):
        if node.id not in allowed_names:
            raise ValueError(
                f"[{context_label}] Unknown symbol '{node.id}'. Allowed: {sorted(allowed_names)}"
            )
        name = node.id
        return lambda env, _n=name: env[_n]

    if isinstance(node, ast.UnaryOp):
        op_fn = _build_ast_node_fn(node.operand, allowed_names, context_label)
        if isinstance(node.op, ast.UAdd):
            return lambda env, _f=op_fn: +_f(env)
        if isinstance(node.op, ast.USub):
            return lambda env, _f=op_fn: -_f(env)
        raise ValueError(f"[{context_label}] Disallowed unary op: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        lf = _build_ast_node_fn(node.left, allowed_names, context_label)
        rf = _build_ast_node_fn(node.right, allowed_names, context_label)
        op_type = type(node.op)
        if op_type in _BIN_OPS:
            op = _BIN_OPS[op_type]
            return lambda env, _l=lf, _r=rf, _op=op: _op(_l(env), _r(env))
        if op_type is ast.Pow:
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                p = int(node.right.value)
                return lambda env, _l=lf, _p=p: jnp.power(_l(env), _p)
            return lambda env, _l=lf, _r=rf: jnp.power(jnp.maximum(_l(env), 1e-12), _r(env))
        raise ValueError(f"[{context_label}] Disallowed binary op: {op_type.__name__}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_JAX_FUNCS:
            raise ValueError(f"[{context_label}] Disallowed function call in expression.")
        if node.keywords:
            raise ValueError(f"[{context_label}] Keyword arguments are not supported in rate AST.")
        fn = _SAFE_JAX_FUNCS[node.func.id]
        arg_fns = [_build_ast_node_fn(a, allowed_names, context_label) for a in node.args]
        return lambda env, _fn=fn, _af=arg_fns: _fn(*[f(env) for f in _af])

    raise ValueError(f"[{context_label}] Disallowed AST node: {type(node).__name__}")


def compile_expr_jax(
    expr: str,
    allowed_names: Set[str],
    context_label: str = "expr",
) -> Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]:
    """Compiles a mathematical string expression into a pure JAX callable."""
    tree = ast.parse(str(expr), mode="eval")
    return _build_ast_node_fn(tree.body, allowed_names, context_label)


# =============================================================================
# 2. COMPILED PLANT CONTAINER
# =============================================================================

def _rxn_rate_expr(rxn: Any) -> str:
    expr = getattr(rxn, "rate", None)
    if expr is None:
        expr = getattr(rxn, "rate_expr", None)
    if expr is None:
        raise AttributeError(f"Reaction '{getattr(rxn, 'id', rxn)}' has neither 'rate' nor 'rate_expr'.")
    return str(expr)


@dataclass
class CompiledPlant:
    """Static compiled representation of the host + plant ODE for JAX/Diffrax."""

    species_names: Tuple[str, ...]
    species_index: Dict[str, int]
    reaction_ids: Tuple[str, ...]
    reaction_index: Dict[str, int]
    param_env: Dict[str, jnp.ndarray]

    x0: jnp.ndarray                 # (n_species,)
    w_tx: jnp.ndarray               # (n_species,)
    w_tl: jnp.ndarray               # (n_species,)
    stoich: jnp.ndarray             # (n_rxn, n_species)
    stoich_t: jnp.ndarray           # (n_species, n_rxn)

    mu_max: jnp.ndarray             # scalar 1/h
    k_rnase_saturation: jnp.ndarray # scalar molecules
    rxn_fns: Tuple[Callable[[Dict[str, jnp.ndarray]], jnp.ndarray], ...]
    obs_fns: Dict[str, Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]]
    target_names: Tuple[str, ...]
    target_weights: Dict[str, float]
    safety_ceilings: Tuple[Tuple[int, float], ...]
    min_free_ribosomes: float

    @property
    def n_species(self) -> int:
        return len(self.species_names)

    @property
    def n_reactions(self) -> int:
        return len(self.reaction_ids)

    def build_env(
        self,
        t_min: jnp.ndarray,
        x_plant: jnp.ndarray,
        phi_tx: jnp.ndarray,
        phi_tl: jnp.ndarray,
        mu_per_h: jnp.ndarray,
    ) -> Dict[str, jnp.ndarray]:
        env: Dict[str, jnp.ndarray] = dict(self.param_env)
        for name, idx in self.species_index.items():
            env[name] = x_plant[..., idx]
        env["t"] = t_min
        env["phi_tx"] = phi_tx
        env["phi_tl"] = phi_tl
        env["mu"] = mu_per_h
        return env

    def compute_host_bus(
        self,
        x_plant: jnp.ndarray,
        c_nodes: Optional[jnp.ndarray] = None,
        w_tx_ctrl: Optional[jnp.ndarray] = None,
        w_tl_ctrl: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        x_pos = jnp.maximum(x_plant, 0.0)
        tx_load = jnp.sum(x_pos * self.w_tx, axis=-1)
        tl_load = jnp.sum(x_pos * self.w_tl, axis=-1)
        if c_nodes is not None and w_tx_ctrl is not None and w_tl_ctrl is not None:
            if w_tx_ctrl.shape[0] > 0:
                c_pos = jnp.maximum(c_nodes, 0.0)
                tx_load = tx_load + jnp.sum(c_pos * w_tx_ctrl, axis=-1)
                tl_load = tl_load + jnp.sum(c_pos * w_tl_ctrl, axis=-1)
        phi_tx = 1.0 / (1.0 + tx_load)
        phi_tl = 1.0 / (1.0 + tl_load)
        mu_per_h = self.mu_max * phi_tl
        return phi_tx, phi_tl, mu_per_h

    def eval_rxn_rates_per_h(
        self,
        t_min: jnp.ndarray,
        x_plant: jnp.ndarray,
        phi_tx: jnp.ndarray,
        phi_tl: jnp.ndarray,
        mu_per_h: jnp.ndarray,
    ) -> jnp.ndarray:
        env = self.build_env(t_min, x_plant, phi_tx, phi_tl, mu_per_h)
        return jnp.stack([jnp.maximum(fn(env), 0.0) for fn in self.rxn_fns], axis=-1)

    def eval_observables_traj(
        self,
        t_grid_min: jnp.ndarray,
        x_traj: jnp.ndarray,
        phi_tx_traj: jnp.ndarray,
        phi_tl_traj: jnp.ndarray,
        mu_traj: jnp.ndarray,
    ) -> Dict[str, jnp.ndarray]:
        env = self.build_env(t_grid_min, x_traj, phi_tx_traj, phi_tl_traj, mu_traj)
        out: Dict[str, jnp.ndarray] = {}
        for name in self.target_names:
            val = self.obs_fns[name](env)
            if val.ndim == 0:
                val = jnp.full((t_grid_min.shape[0],), val, dtype=jnp.float64)
            out[name] = val
        return out


def compile_plant_jax(spec: ProblemSpec) -> CompiledPlant:
    """Compiles a validated ProblemSpec into a JAX-differentiable CompiledPlant."""
    sp_names = tuple(spec.species_names)
    sp_idx = dict(spec.species_index())
    rxn_ids = tuple(str(r.id) for r in spec.reactions)
    rxn_idx = {rid: i for i, rid in enumerate(rxn_ids)}

    allowed = set(sp_names) | set(spec.parameters.keys()) | {"t", "phi_tx", "phi_tl", "mu"}
    param_env = {k: jnp.asarray(float(v), dtype=jnp.float64) for k, v in spec.parameters.items()}

    n_sp = len(sp_names)
    n_rxn = len(rxn_ids)
    stoich_np = np.zeros((n_rxn, n_sp), dtype=np.float64)
    rxn_fns: List[Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]] = []

    for i, rxn in enumerate(spec.reactions):
        for s_name, coeff in (getattr(rxn, "reactants", None) or {}).items():
            stoich_np[i, sp_idx[s_name]] -= float(coeff)
        for s_name, coeff in (getattr(rxn, "products", None) or {}).items():
            stoich_np[i, sp_idx[s_name]] += float(coeff)
        rxn_fns.append(compile_expr_jax(_rxn_rate_expr(rxn), allowed, context_label=rxn.id))

    obs_fns: Dict[str, Callable[[Dict[str, jnp.ndarray]], jnp.ndarray]] = {}
    tgt_names: List[str] = []
    raw_weights: List[float] = []
    for tgt in spec.objective.targets:
        tgt_names.append(tgt.name)
        raw_weights.append(max(float(tgt.weight), 0.0))
        obs_fns[tgt.name] = compile_expr_jax(tgt.observable, allowed, context_label=tgt.name)

    total_w = sum(raw_weights)
    if total_w <= 1e-12:
        norm_weights = {n: 1.0 / max(len(tgt_names), 1) for n in tgt_names}
    else:
        norm_weights = {n: w / total_w for n, w in zip(tgt_names, raw_weights)}

    x0_np = np.array([float(s.x0) for s in spec.species], dtype=np.float64)
    w_tx_np = np.array([float(getattr(s, "w_tx", 0.0)) for s in spec.species], dtype=np.float64)
    w_tl_np = np.array([float(getattr(s, "w_tl", 0.0)) for s in spec.species], dtype=np.float64)

    mu_max = float(getattr(spec.host, "mu_max", 1.0))
    k_rnase_raw = getattr(spec.host, "k_rnase_saturation", 500.0)
    k_rnase = float(k_rnase_raw) if (k_rnase_raw is not None and float(k_rnase_raw) > 0.0) else 1e12

    ceilings = tuple((sp_idx[k], float(v)) for k, v in spec.objective.safety_ceilings.items())
    stoich_j = jnp.asarray(stoich_np, dtype=jnp.float64)

    return CompiledPlant(
        species_names=sp_names,
        species_index=sp_idx,
        reaction_ids=rxn_ids,
        reaction_index=rxn_idx,
        param_env=param_env,
        x0=jnp.asarray(x0_np, dtype=jnp.float64),
        w_tx=jnp.asarray(w_tx_np, dtype=jnp.float64),
        w_tl=jnp.asarray(w_tl_np, dtype=jnp.float64),
        stoich=stoich_j,
        stoich_t=stoich_j.T,
        mu_max=jnp.asarray(mu_max, dtype=jnp.float64),
        k_rnase_saturation=jnp.asarray(k_rnase, dtype=jnp.float64),
        rxn_fns=tuple(rxn_fns),
        obs_fns=obs_fns,
        target_names=tuple(tgt_names),
        target_weights=norm_weights,
        safety_ceilings=ceilings,
        min_free_ribosomes=float(spec.objective.min_free_ribosomes),
    )


def build_jax_targets(
    spec: ProblemSpec,
    t_grid_min: np.ndarray,
    oracle_payload: Optional[Dict[str, Any]] = None,
    use_oracle_target: bool = False,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
    """
    Returns:
      ref_curves_np : original smoothed reference dict from lib.sim_kernels
      track_refs_j  : target trajectories y_track(t) as JAX arrays
      ref_scales_j  : max(|y_track|, 1.0) per target for unified normalized MSE
    """
    ref_curves_np = build_reference_trajectories(spec, t_grid_min)
    oracle_tgt_map: Dict[str, np.ndarray] = {}
    if use_oracle_target and oracle_payload:
        for container_key in ("targets", "oracle_ode", "oracle_rssa"):
            block = oracle_payload.get(container_key)
            if isinstance(block, dict):
                tgt_block = block.get("targets", block) if container_key != "targets" else block
                if isinstance(tgt_block, dict):
                    for name in [t.name for t in spec.objective.targets]:
                        entry = tgt_block.get(name)
                        if isinstance(entry, list):
                            oracle_tgt_map[name] = np.asarray(entry, dtype=np.float64)
                        elif isinstance(entry, dict):
                            for k in ("mean_traj", "obs_mean_traj", "traj", "y_star"):
                                if k in entry:
                                    oracle_tgt_map[name] = np.asarray(entry[k], dtype=np.float64)
                                    break
        if oracle_tgt_map:
            pass

    track_refs_j: Dict[str, jnp.ndarray] = {}
    ref_scales_j: Dict[str, jnp.ndarray] = {}
    for tgt in spec.objective.targets:
        name = tgt.name
        arr = oracle_tgt_map.get(name, np.asarray(ref_curves_np[name]["smoothed"], dtype=np.float64))
        scale = max(float(np.max(np.abs(arr))), 1.0)
        track_refs_j[name] = jnp.asarray(arr, dtype=jnp.float64)
        ref_scales_j[name] = jnp.asarray(scale, dtype=jnp.float64)
    return ref_curves_np, track_refs_j, ref_scales_j


def compute_dtmax(t_grid_min: np.ndarray, cap_min: float = 2.0) -> float:
    """Chooses a safe max ODE step so sharp input sigmoids (e.g. width 2 min) are never skipped."""
    if len(t_grid_min) < 2:
        return float(cap_min)
    grid_dt = float(np.min(np.diff(t_grid_min)))
    return float(max(min(grid_dt, cap_min), 1e-3))


def simulate_plant_open_loop_jax(
    plant: CompiledPlant,
    t_grid_min: np.ndarray,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 8192,
) -> Dict[str, Any]:
    """Reference open-loop JAX/Diffrax solve for verifying CompiledPlant vs LSODA."""
    t_grid = jnp.asarray(t_grid_min, dtype=jnp.float64)
    dtmax = compute_dtmax(t_grid_min, cap_min=2.0)

    def rhs(t: jnp.ndarray, y: jnp.ndarray, _args: Any) -> jnp.ndarray:
        y_pos = jnp.maximum(y, 0.0)
        phi_tx, phi_tl, mu_h = plant.compute_host_bus(y_pos)
        rates_h = plant.eval_rxn_rates_per_h(t, y_pos, phi_tx, phi_tl, mu_h)
        return DT_MIN_TO_H * (plant.stoich_t @ rates_h)

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Kvaerno5(),
        t0=t_grid[0],
        t1=t_grid[-1],
        dt0=min(0.25, dtmax),
        y0=plant.x0,
        saveat=diffrax.SaveAt(ts=t_grid),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax),
        max_steps=max_steps,
        throw=False,
    )
    ys = jnp.maximum(sol.ys, 0.0)
    phi_tx, phi_tl, mu_h = plant.compute_host_bus(ys)
    ok = (sol.result == diffrax.RESULTS.successful) & jnp.all(jnp.isfinite(sol.ys))
    return {
        "t_grid_min": np.asarray(t_grid_min, dtype=np.float64),
        "species": np.asarray(ys, dtype=np.float64),
        "phi_tx": np.asarray(phi_tx, dtype=np.float64),
        "phi_tl": np.asarray(phi_tl, dtype=np.float64),
        "mu_per_h": np.asarray(mu_h, dtype=np.float64),
        "ok": bool(ok),
    }
