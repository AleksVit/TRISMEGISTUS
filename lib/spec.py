"""
TRISMEGISTUS — Module 1: ProblemSpec Parser & Structural Auditor.

Handles YAML loading, AST-safe formula compilation (for reaction rates,
observables, analytical references, and logical gates), CSV reference
interpolation, strict input/output port constraints, optional sRNA gating,
stoichiometry construction, and Lin's structural controllability check.
"""

from __future__ import annotations

import ast
import csv
import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import yaml


# =============================================================================
# 1. SAFE AST FORMULA COMPILER (VECTORIZED NUMPY COMPATIBLE)
# =============================================================================

def _hill(x: Any, k: Any, n: Any) -> Any:
    x_pos = np.maximum(x, 0.0)
    xn = np.power(x_pos, n)
    kn = np.power(k, n)
    return xn / (kn + xn + 1e-30)


SAFE_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "where": np.where,
    "hill": _hill,
}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.BitAnd,
    ast.BitOr,
    ast.Invert,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.And,
    ast.Or,
    ast.Not,
)


class SpecValidationError(ValueError):
    """Raised when the input YAML specification violates biophysical or structural rules."""


class SafeFormula:
    """AST-validated, vectorized formula evaluator."""

    def __init__(self, expr: str, allowed_symbols: Set[str], context_label: str = "formula"):
        self.expr = str(expr).strip()
        self.context_label = context_label
        if not self.expr:
            raise SpecValidationError(f"[{context_label}] Empty formula expression.")

        try:
            tree = ast.parse(self.expr, mode="eval")
        except SyntaxError as exc:
            raise SpecValidationError(f"[{context_label}] Syntax error in '{self.expr}': {exc}") from exc

        used_names: Set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST_NODES):
                raise SpecValidationError(
                    f"[{context_label}] Disallowed syntax '{type(node).__name__}' in '{self.expr}'."
                )
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCTIONS:
                    fn_name = getattr(node.func, "id", str(node.func))
                    raise SpecValidationError(
                        f"[{context_label}] Unknown or unsafe function '{fn_name}' in '{self.expr}'. "
                        f"Allowed: {sorted(SAFE_FUNCTIONS.keys())}"
                    )
            elif isinstance(node, ast.Name):
                if node.id not in SAFE_FUNCTIONS:
                    used_names.add(node.id)

        unknown = used_names - allowed_symbols
        if unknown:
            raise SpecValidationError(
                f"[{context_label}] Unknown identifier(s) {sorted(unknown)} in '{self.expr}'. "
                f"Available: {sorted(allowed_symbols)}"
            )

        self.variables: List[str] = sorted(used_names)
        self._code = compile(tree, filename=f"<{context_label}>", mode="eval")

    def evaluate(self, env: Dict[str, Any]) -> Any:
        namespace: Dict[str, Any] = {"__builtins__": {}}
        namespace.update(SAFE_FUNCTIONS)
        namespace.update(env)
        result = eval(self._code, namespace, {})
        if isinstance(result, (bool, np.bool_)):
            return float(result)
        if isinstance(result, np.ndarray) and result.dtype == np.bool_:
            return result.astype(np.float64)
        return result


# =============================================================================
# 2. DATA STRUCTURES
# =============================================================================

@dataclass
class HostSpec:
    mu_max: float
    v_cell_fL: float = 1.0
    k_rnase_saturation: float = 500.0
    spatial_field: Optional[Dict[str, Any]] = None


@dataclass
class SpeciesSpec:
    name: str
    x0: float
    tau_min: float
    w_tx: float = 0.0
    w_tl: float = 0.0


@dataclass
class ReactionSpec:
    id: str
    reactants: Dict[str, int]
    products: Dict[str, int]
    rate: str
    rate_vars: List[str] = field(default_factory=list)


@dataclass
class ActuatorSpec:
    mode: str  # 'repress' | 'activate' | 'srna_degrade'
    reaction: Optional[str] = None
    target_species: Optional[str] = None
    enabled: bool = True


@dataclass
class LibrarySpec:
    allow_srna: bool = True
    allow_proteins: bool = True
    direct_sensor_actuation: bool = False
    max_nodes: int = 3
    max_edges: int = 5
    hill_n_bounds: Tuple[float, float] = (1.2, 3.8)
    ctrl_param_uncertainty: float = 0.15


@dataclass
class InterfaceSpec:
    sensors: List[str]
    actuators: List[ActuatorSpec]
    library: LibrarySpec
    forbidden_sensors: List[str] = field(default_factory=list)


@dataclass
class ReferenceSpec:
    type: str  # 'formula' | 'table'
    expr: Optional[str] = None
    file: Optional[str] = None
    t_points: Optional[List[float]] = None
    y_points: Optional[List[float]] = None


@dataclass
class TargetSpec:
    name: str
    observable: str
    weight: float
    reference: ReferenceSpec
    observable_vars: List[str] = field(default_factory=list)
    eff_tau_min: float = 15.0


@dataclass
class ObjectiveSpec:
    t_horizon_min: float
    targets: List[TargetSpec]
    safety_ceilings: Dict[str, float] = field(default_factory=dict)
    min_free_ribosomes: float = 0.50


@dataclass
class ProblemSpec:
    name: str
    host: HostSpec
    species: List[SpeciesSpec]
    parameters: Dict[str, float]
    reactions: List[ReactionSpec]
    interface: InterfaceSpec
    objective: ObjectiveSpec
    stoich_matrix: List[List[int]] = field(default_factory=list)
    audit_report: Dict[str, Any] = field(default_factory=dict)

    @property
    def species_names(self) -> List[str]:
        return [s.name for s in self.species]

    def species_index(self) -> Dict[str, int]:
        return {s.name: idx for idx, s in enumerate(self.species)}

    def active_actuators(self) -> List[ActuatorSpec]:
        """Returns actuators that are enabled and permitted by library settings (e.g. allow_srna)."""
        active: List[ActuatorSpec] = []
        for act in self.interface.actuators:
            if not act.enabled:
                continue
            if act.mode == "srna_degrade" and not self.interface.library.allow_srna:
                continue
            active.append(act)
        return active

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProblemSpec":
        host = HostSpec(**data["host"])
        species = [SpeciesSpec(**s) for s in data["species"]]
        reactions = [ReactionSpec(**r) for r in data["reactions"]]
        actuators = [ActuatorSpec(**a) for a in data["interface"]["actuators"]]
        lib_raw = dict(data["interface"]["library"])
        lib_raw["hill_n_bounds"] = tuple(lib_raw["hill_n_bounds"])
        library = LibrarySpec(**lib_raw)
        interface = InterfaceSpec(
            sensors=list(data["interface"]["sensors"]),
            actuators=actuators,
            library=library,
            forbidden_sensors=list(data["interface"].get("forbidden_sensors", [])),
        )
        targets: List[TargetSpec] = []
        for t_raw in data["objective"]["targets"]:
            ref = ReferenceSpec(**t_raw["reference"])
            targets.append(
                TargetSpec(
                    name=t_raw["name"],
                    observable=t_raw["observable"],
                    weight=float(t_raw["weight"]),
                    reference=ref,
                    observable_vars=list(t_raw.get("observable_vars", [])),
                    eff_tau_min=float(t_raw.get("eff_tau_min", 15.0)),
                )
            )
        objective = ObjectiveSpec(
            t_horizon_min=float(data["objective"]["t_horizon_min"]),
            targets=targets,
            safety_ceilings=dict(data["objective"].get("safety_ceilings", {})),
            min_free_ribosomes=float(data["objective"].get("min_free_ribosomes", 0.50)),
        )
        return cls(
            name=data["name"],
            host=host,
            species=species,
            parameters={k: float(v) for k, v in data["parameters"].items()},
            reactions=reactions,
            interface=interface,
            objective=objective,
            stoich_matrix=data.get("stoich_matrix", []),
            audit_report=data.get("audit_report", {}),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ProblemSpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# =============================================================================
# 3. YAML LOADER, CSV TABLE READER & STRUCTURAL CONTROLLABILITY AUDIT
# =============================================================================

def _load_csv_reference(csv_path: Path, t_horizon: float) -> Tuple[List[float], List[float]]:
    if not csv_path.exists():
        raise SpecValidationError(f"Reference CSV table not found: {csv_path}")

    t_vals: List[float] = []
    y_vals: List[float] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise SpecValidationError(f"Reference CSV table is empty: {csv_path}")
        try:
            t_vals.append(float(header[0]))
            y_vals.append(float(header[1]))
        except (ValueError, IndexError):
            pass

        for row_idx, row in enumerate(reader, start=2):
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) < 2:
                raise SpecValidationError(f"Row {row_idx} in {csv_path} must have at least 2 columns (time, value).")
            t_vals.append(float(row[0]))
            y_vals.append(float(row[1]))

    if len(t_vals) < 2:
        raise SpecValidationError(f"Reference CSV {csv_path} must contain at least 2 time points.")
    if any(t2 <= t1 for t1, t2 in zip(t_vals[:-1], t_vals[1:])):
        raise SpecValidationError(f"Time column in {csv_path} must be strictly increasing.")
    if t_vals[0] > 0.0 or t_vals[-1] < t_horizon:
        raise SpecValidationError(
            f"Reference CSV {csv_path} range [{t_vals[0]}, {t_vals[-1]}] must cover [0, {t_horizon}]."
        )
    return t_vals, y_vals


def _check_structural_controllability(spec: ProblemSpec) -> Dict[str, Any]:
    """
    Verifies Lin's structural graph reachability using ONLY active actuators
    permitted by port constraints and library settings (e.g. allow_srna).
    """
    sp_set = set(spec.species_names)
    adj: Dict[str, Set[str]] = {s: set() for s in sp_set}

    for rxn in spec.reactions:
        affected_species = set(rxn.reactants.keys()) | set(rxn.products.keys())
        modifiers = set(rxn.reactants.keys()) | (set(rxn.rate_vars) & sp_set)
        for src in modifiers:
            for dst in affected_species:
                adj[src].add(dst)

    active_acts = spec.active_actuators()
    if not active_acts:
        raise SpecValidationError(
            "No active actuators remain after applying enabled flags and library.allow_srna constraints."
        )

    rxn_map = {r.id: r for r in spec.reactions}
    actuated_roots: Set[str] = set()
    for act in active_acts:
        if act.mode in ("repress", "activate"):
            if not act.reaction or act.reaction not in rxn_map:
                raise SpecValidationError(f"Actuator references unknown reaction '{act.reaction}'.")
            rxn = rxn_map[act.reaction]
            actuated_roots.update(rxn.reactants.keys())
            actuated_roots.update(rxn.products.keys())
        elif act.mode == "srna_degrade":
            if not act.target_species or act.target_species not in sp_set:
                raise SpecValidationError(f"sRNA actuator references unknown species '{act.target_species}'.")
            actuated_roots.add(act.target_species)
        else:
            raise SpecValidationError(f"Unsupported actuator mode '{act.mode}'.")

    reachable: Set[str] = set(actuated_roots)
    queue: deque[str] = deque(actuated_roots)
    while queue:
        curr = queue.popleft()
        for nxt in adj.get(curr, ()):
            if nxt not in reachable:
                reachable.add(nxt)
                queue.append(nxt)

    required_targets: Set[str] = set(spec.objective.safety_ceilings.keys())
    for tgt in spec.objective.targets:
        required_targets.update(set(tgt.observable_vars) & sp_set)

    unreachable = sorted(required_targets - reachable)
    if unreachable:
        raise SpecValidationError(
            f"Structural controllability audit FAILED: target variable(s) {unreachable} "
            f"cannot be reached from active actuators {sorted(actuated_roots)}."
        )

    sensor_set = set(spec.interface.sensors)
    sensors_downstream = sorted(sensor_set & reachable)

    return {
        "lin_controllable": True,
        "allowed_sensors": list(spec.interface.sensors),
        "forbidden_sensors": list(spec.interface.forbidden_sensors),
        "active_actuators": [
            f"{a.mode}:{a.reaction or a.target_species}" for a in active_acts
        ],
        "actuated_species": sorted(actuated_roots),
        "reachable_species": sorted(reachable),
        "sensors_in_closed_loop": sensors_downstream,
    }


def load_and_validate_spec(yaml_path: str | Path) -> ProblemSpec:
    path = Path(yaml_path).resolve()
    if not path.exists():
        raise SpecValidationError(f"Spec YAML file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecValidationError("Top-level YAML structure must be a mapping.")

    # 1. Host
    h_raw = raw.get("host", {})
    host = HostSpec(
        mu_max=float(h_raw["mu_max"]),
        v_cell_fL=float(h_raw.get("v_cell_fL", 1.0)),
        k_rnase_saturation=float(h_raw.get("k_rnase_saturation", 500.0)),
        spatial_field=h_raw.get("spatial_field"),
    )
    if host.mu_max <= 0.0 or host.v_cell_fL <= 0.0 or host.k_rnase_saturation <= 0.0:
        raise SpecValidationError("Host parameters mu_max, v_cell_fL, and k_rnase_saturation must be > 0.")

    # 2. Species
    species: List[SpeciesSpec] = []
    seen_species: Set[str] = set()
    for s_raw in raw.get("species", []):
        name = str(s_raw["name"]).strip()
        if name in seen_species:
            raise SpecValidationError(f"Duplicate species name '{name}'.")
        seen_species.add(name)
        sp = SpeciesSpec(
            name=name,
            x0=float(s_raw["x0"]),
            tau_min=float(s_raw["tau_min"]),
            w_tx=float(s_raw.get("w_tx", 0.0)),
            w_tl=float(s_raw.get("w_tl", 0.0)),
        )
        if sp.x0 < 0.0 or sp.tau_min <= 0.0 or sp.w_tx < 0.0 or sp.w_tl < 0.0:
            raise SpecValidationError(f"Invalid biophysical bounds for species '{name}'.")
        species.append(sp)

    if not species:
        raise SpecValidationError("At least one species must be defined.")

    # 3. Parameters
    parameters = {str(k): float(v) for k, v in raw.get("parameters", {}).items()}
    builtin_vars = {"t", "phi_tx", "phi_tl", "mu"}
    if host.spatial_field is not None:
        builtin_vars.update({"x", "y"})
    allowed_symbols = seen_species | set(parameters.keys()) | builtin_vars

    # 4. Reactions & Stoichiometry Matrix
    reactions: List[ReactionSpec] = []
    seen_rxns: Set[str] = set()
    sp_idx = {s.name: i for i, s in enumerate(species)}
    stoich_cols: List[List[int]] = []

    for r_raw in raw.get("reactions", []):
        rid = str(r_raw["id"]).strip()
        if rid in seen_rxns:
            raise SpecValidationError(f"Duplicate reaction id '{rid}'.")
        seen_rxns.add(rid)

        reactants = {str(k): int(v) for k, v in r_raw.get("reactants", {}).items()}
        products = {str(k): int(v) for k, v in r_raw.get("products", {}).items()}
        for sp_name in set(reactants.keys()) | set(products.keys()):
            if sp_name not in sp_idx:
                raise SpecValidationError(f"Reaction '{rid}' references unknown species '{sp_name}'.")

        formula = SafeFormula(r_raw["rate"], allowed_symbols, context_label=f"reaction:{rid}")
        reactions.append(
            ReactionSpec(
                id=rid,
                reactants=reactants,
                products=products,
                rate=formula.expr,
                rate_vars=formula.variables,
            )
        )

        col = [0] * len(species)
        for sp_name, stoich in reactants.items():
            col[sp_idx[sp_name]] -= stoich
        for sp_name, stoich in products.items():
            col[sp_idx[sp_name]] += stoich
        stoich_cols.append(col)

    if not reactions:
        raise SpecValidationError("At least one reaction must be defined.")

    stoich_matrix = [
        [stoich_cols[r_i][s_i] for r_i in range(len(reactions))]
        for s_i in range(len(species))
    ]

    # 5. Interface & Port Restrictions
    iface_raw = raw.get("interface", {})
    sensors = [str(s) for s in iface_raw.get("sensors", [])]
    forbidden_sensors = [str(s) for s in iface_raw.get("forbidden_sensors", [])]

    if not sensors:
        raise SpecValidationError("At least one sensor must be specified in interface.sensors.")
    for s in sensors:
        if s not in seen_species:
            raise SpecValidationError(f"Sensor '{s}' is not in species list.")
    for fs in forbidden_sensors:
        if fs not in seen_species:
            raise SpecValidationError(f"Forbidden sensor '{fs}' is not in species list.")

    overlap = set(sensors) & set(forbidden_sensors)
    if overlap:
        raise SpecValidationError(
            f"Port conflict: species {sorted(overlap)} appear in both sensors and forbidden_sensors."
        )

    actuators: List[ActuatorSpec] = []
    for a_raw in iface_raw.get("actuators", []):
        actuators.append(
            ActuatorSpec(
                mode=str(a_raw["mode"]),
                reaction=a_raw.get("reaction"),
                target_species=a_raw.get("target_species"),
                enabled=bool(a_raw.get("enabled", True)),
            )
        )
    if not actuators:
        raise SpecValidationError("At least one actuator must be specified in interface.actuators.")

    lib_raw = iface_raw.get("library", {})
    n_bounds = lib_raw.get("hill_n_bounds", [1.2, 3.8])
    library = LibrarySpec(
        allow_srna=bool(lib_raw.get("allow_srna", True)),
        allow_proteins=bool(lib_raw.get("allow_proteins", True)),
        direct_sensor_actuation=bool(lib_raw.get("direct_sensor_actuation", False)),
        max_nodes=int(lib_raw.get("max_nodes", 3)),
        max_edges=int(lib_raw.get("max_edges", 5)),
        hill_n_bounds=(float(n_bounds[0]), float(n_bounds[1])),
        ctrl_param_uncertainty=float(lib_raw.get("ctrl_param_uncertainty", 0.15)),
    )

    if not library.allow_srna and not library.allow_proteins and not library.direct_sensor_actuation:
        raise SpecValidationError(
            "Invalid library configuration: if both allow_srna and allow_proteins are false, "
            "direct_sensor_actuation must be true."
        )

    interface = InterfaceSpec(
        sensors=sensors,
        actuators=actuators,
        library=library,
        forbidden_sensors=forbidden_sensors,
    )

    # 6. Objective
    obj_raw = raw.get("objective", {})
    t_horizon_min = float(obj_raw["t_horizon_min"])
    if t_horizon_min <= 0.0:
        raise SpecValidationError("objective.t_horizon_min must be > 0.")

    tau_lookup = {s.name: s.tau_min for s in species}
    targets: List[TargetSpec] = []
    for t_raw in obj_raw.get("targets", []):
        t_name = str(t_raw["name"]).strip()
        obs_formula = SafeFormula(
            t_raw["observable"], allowed_symbols, context_label=f"target:{t_name}:observable"
        )
        weight = float(t_raw.get("weight", 1.0))
        if weight <= 0.0:
            raise SpecValidationError(f"Target '{t_name}' weight must be > 0.")

        obs_taus = [tau_lookup[v] for v in obs_formula.variables if v in tau_lookup]
        eff_tau = max(obs_taus) if obs_taus else 15.0

        ref_raw = t_raw["reference"]
        ref_type = str(ref_raw["type"]).strip()
        if ref_type == "formula":
            ref_formula = SafeFormula(
                ref_raw["expr"], allowed_symbols, context_label=f"target:{t_name}:reference"
            )
            ref_spec = ReferenceSpec(type="formula", expr=ref_formula.expr)
        elif ref_type == "table":
            rel_file = str(ref_raw["file"])
            csv_path = (path.parent / rel_file).resolve()
            if not csv_path.exists():
                csv_path = Path(rel_file).resolve()
            t_pts, y_pts = _load_csv_reference(csv_path, t_horizon_min)
            ref_spec = ReferenceSpec(type="table", file=rel_file, t_points=t_pts, y_points=y_pts)
        else:
            raise SpecValidationError(f"Unsupported reference type '{ref_type}' in target '{t_name}'.")

        targets.append(
            TargetSpec(
                name=t_name,
                observable=obs_formula.expr,
                weight=weight,
                reference=ref_spec,
                observable_vars=obs_formula.variables,
                eff_tau_min=eff_tau,
            )
        )

    if not targets:
        raise SpecValidationError("At least one target must be defined in objective.targets.")

    safety_ceilings: Dict[str, float] = {}
    for sp_name, ceil_val in obj_raw.get("safety_ceilings", {}).items():
        if sp_name not in seen_species:
            raise SpecValidationError(f"Safety ceiling references unknown species '{sp_name}'.")
        val = float(ceil_val)
        if val <= 0.0:
            raise SpecValidationError(f"Safety ceiling for '{sp_name}' must be > 0.")
        safety_ceilings[sp_name] = val

    min_free_ribosomes = float(obj_raw.get("min_free_ribosomes", 0.50))
    if not (0.0 <= min_free_ribosomes < 1.0):
        raise SpecValidationError("objective.min_free_ribosomes must be in [0.0, 1.0).")

    objective = ObjectiveSpec(
        t_horizon_min=t_horizon_min,
        targets=targets,
        safety_ceilings=safety_ceilings,
        min_free_ribosomes=min_free_ribosomes,
    )

    spec = ProblemSpec(
        name=str(raw.get("name", path.stem)),
        host=host,
        species=species,
        parameters=parameters,
        reactions=reactions,
        interface=interface,
        objective=objective,
        stoich_matrix=stoich_matrix,
    )
    spec.audit_report = _check_structural_controllability(spec)
    return spec
