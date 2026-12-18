"""
TRISMEGISTUS — Module 1: ProblemSpec Parser & Structural Auditor.

Handles YAML loading, AST-safe formula compilation (for reaction rates,
observables, analytical references, and logical gates), CSV reference
interpolation, strict input/output port constraints, optional sRNA gating,
stoichiometry construction, Lin's structural controllability check,
design modes (synthesize / scaffold / retune / evaluate), parts-library
constraints (pairing_mode, extra_parts_lib, pin_parts, exclude_parts),
switchable cell_failure_mode, and supergraph / denoising configuration.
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
    k_pos = np.maximum(k, 1e-30)
    xn = np.power(x_pos, n)
    kn = np.power(k_pos, n)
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

VALID_DESIGN_MODES = ("synthesize", "scaffold", "retune", "evaluate")
VALID_LOCK_LEVELS = ("none", "topology", "all")
VALID_PAIRING_MODES = ("prefer", "strict", "off")
VALID_CELL_FAILURE_MODES = ("tag", "safety_only", "cvar")
VALID_SUPERGRAPH_LAYOUTS = ("flat", "layered")
VALID_GROWTH_MODES = ("fixed", "auto_grow")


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
class ControllerNodeSpec:
    id: str
    family: Optional[str] = None      # 'srna' | 'protein' (can be inferred from part_id)
    tau_min: Optional[float] = None
    alpha_0: Optional[float] = None
    alpha_max: Optional[float] = None
    w_tx: Optional[float] = None
    w_tl: Optional[float] = None
    part_id: Optional[str] = None
    tf_family: Optional[str] = None
    lock: str = "topology"            # 'none' | 'topology' | 'all'
    layer_id: int = 0                 # Future hook for layered supergraphs


@dataclass
class ControllerEdgeSpec:
    source: str
    target: str
    mode: str = "activate"            # 'activate' | 'repress'
    k_half: Optional[float] = None
    hill_n: Optional[float] = None
    part_id: Optional[str] = None
    lock: str = "topology"            # 'none' | 'topology' | 'all'


@dataclass
class ControllerSequestrationSpec:
    species_a: str
    species_b: str
    k_seq: Optional[float] = None
    lock: str = "topology"            # 'none' | 'topology' | 'all'


@dataclass
class ControllerSeedSpec:
    nodes: List[ControllerNodeSpec] = field(default_factory=list)
    edges: List[ControllerEdgeSpec] = field(default_factory=list)
    sequestration: List[ControllerSequestrationSpec] = field(default_factory=list)
    from_json: Optional[str] = None
    select_rank: int = 1


@dataclass
class NodePortfolioSpec:
    protein: int = 1
    srna: int = 0


@dataclass
class DenoisingSpec:
    enabled: bool = True
    top_k_candidates: int = 8
    warmstart_lna: bool = True
    crn_cells: int = 24
    track_anchor_weight: float = 10.0


@dataclass
class LibrarySpec:
    allow_srna: bool = True
    allow_proteins: bool = True
    direct_sensor_actuation: bool = False
    max_nodes: int = 3
    max_edges: int = 5
    hill_n_bounds: Tuple[float, float] = (1.2, 3.8)
    ctrl_param_uncertainty: float = 0.15
    pairing_mode: str = "prefer"      # 'prefer' | 'strict' | 'off'
    extra_parts_lib: List[str] = field(default_factory=list)
    pin_parts: Dict[str, str] = field(default_factory=dict)
    exclude_parts: List[str] = field(default_factory=list)


def default_node_portfolios(library: LibrarySpec) -> List[NodePortfolioSpec]:
    """Builds sensible supergraph node-composition portfolios filtered by library rules."""
    canonical = [
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (2, 1),
        (3, 0),
        (1, 2),
    ]
    out: List[NodePortfolioSpec] = []
    for n_prot, n_srna in canonical:
        if n_prot > 0 and not library.allow_proteins:
            continue
        if n_srna > 0 and not library.allow_srna:
            continue
        if n_prot + n_srna > library.max_nodes:
            continue
        out.append(NodePortfolioSpec(protein=n_prot, srna=n_srna))
    if not out and library.direct_sensor_actuation:
        out.append(NodePortfolioSpec(protein=0, srna=0))
    return out


@dataclass
class SupergraphSpec:
    layout: str = "flat"              # 'flat' | 'layered' (future extension hook)
    growth_mode: str = "fixed"        # 'fixed' | 'auto_grow' (future extension hook)
    max_layers: int = 1
    node_portfolios: List[NodePortfolioSpec] = field(default_factory=list)
    prune_threshold: float = 0.08
    ablation_tol_rel: float = 0.03
    denoising: DenoisingSpec = field(default_factory=DenoisingSpec)


@dataclass
class InterfaceSpec:
    sensors: List[str]
    actuators: List[ActuatorSpec]
    library: LibrarySpec
    forbidden_sensors: List[str] = field(default_factory=list)
    design_mode: str = "synthesize"   # 'synthesize' | 'scaffold' | 'retune' | 'evaluate'
    controller: Optional[ControllerSeedSpec] = None
    supergraph: SupergraphSpec = field(default_factory=SupergraphSpec)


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
    cell_failure_mode: str = "tag"    # 'tag' | 'safety_only' | 'cvar'
    safety_violation_max_frac: float = 0.05
    cvar_alpha: float = 0.25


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
        lib_raw.setdefault("pairing_mode", "prefer")
        lib_raw.setdefault("extra_parts_lib", [])
        lib_raw.setdefault("pin_parts", {})
        lib_raw.setdefault("exclude_parts", [])
        library = LibrarySpec(**lib_raw)

        ctrl_raw = data["interface"].get("controller")
        controller_seed: Optional[ControllerSeedSpec] = None
        if ctrl_raw is not None:
            controller_seed = ControllerSeedSpec(
                nodes=[ControllerNodeSpec(**n) for n in ctrl_raw.get("nodes", [])],
                edges=[ControllerEdgeSpec(**e) for e in ctrl_raw.get("edges", [])],
                sequestration=[
                    ControllerSequestrationSpec(**sq)
                    for sq in ctrl_raw.get("sequestration", [])
                ],
                from_json=ctrl_raw.get("from_json"),
                select_rank=int(ctrl_raw.get("select_rank", 1)),
            )

        sg_raw = data["interface"].get("supergraph")
        if sg_raw is not None:
            dn_raw = dict(sg_raw.get("denoising") or {})
            denoising = DenoisingSpec(
                enabled=bool(dn_raw.get("enabled", True)),
                top_k_candidates=int(dn_raw.get("top_k_candidates", 8)),
                warmstart_lna=bool(dn_raw.get("warmstart_lna", True)),
                crn_cells=int(dn_raw.get("crn_cells", 24)),
                track_anchor_weight=float(dn_raw.get("track_anchor_weight", 10.0)),
            )
            port_raw = sg_raw.get("node_portfolios")
            portfolios = (
                [NodePortfolioSpec(**p) for p in port_raw]
                if port_raw is not None
                else default_node_portfolios(library)
            )
            supergraph = SupergraphSpec(
                layout=str(sg_raw.get("layout", "flat")),
                growth_mode=str(sg_raw.get("growth_mode", "fixed")),
                max_layers=int(sg_raw.get("max_layers", 1)),
                node_portfolios=portfolios,
                prune_threshold=float(sg_raw.get("prune_threshold", 0.08)),
                ablation_tol_rel=float(sg_raw.get("ablation_tol_rel", 0.03)),
                denoising=denoising,
            )
        else:
            supergraph = SupergraphSpec(node_portfolios=default_node_portfolios(library))

        interface = InterfaceSpec(
            sensors=list(data["interface"]["sensors"]),
            actuators=actuators,
            library=library,
            forbidden_sensors=list(data["interface"].get("forbidden_sensors", [])),
            design_mode=str(data["interface"].get("design_mode", "synthesize")),
            controller=controller_seed,
            supergraph=supergraph,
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
            cell_failure_mode=str(data["objective"].get("cell_failure_mode", "tag")),
            safety_violation_max_frac=float(data["objective"].get("safety_violation_max_frac", 0.05)),
            cvar_alpha=float(data["objective"].get("cvar_alpha", 0.25)),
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
# 3. YAML LOADER, CSV TABLE READER, CONTROLLER SEED & CONTROLLABILITY AUDIT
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


def _resolve_optional_path(raw_path: str, base_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    rel = (base_dir / p).resolve()
    if rel.exists():
        return rel
    return p.resolve()


def _load_circuit_from_json(
    json_path: Path, select_rank: int, design_mode: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not json_path.exists():
        raise SpecValidationError(f"controller.from_json file not found: {json_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    keep_parts = design_mode != "retune"

    # Case 1: pareto_front_circuits.json
    if "pareto_front" in payload:
        front = payload["pareto_front"]
        entry = next((r for r in front if int(r.get("pareto_rank", -1)) == select_rank), None)
        if entry is None:
            raise SpecValidationError(
                f"pareto_rank={select_rank} not found in {json_path} "
                f"(available: {[r.get('pareto_rank') for r in front]})."
            )
        circ = (
            entry.get("quantized_circuit")
            or entry.get("post_denoise_circuit")
            or entry.get("continuous_circuit")
        )
        bom = entry.get("bill_of_materials", {})
        bom_node_pids = {b["node_id"]: b.get("part_id") for b in bom.get("nodes", [])}
        bom_edge_pids = {b["edge"]: b.get("part_id") for b in bom.get("edges", [])}

        nodes: List[Dict[str, Any]] = []
        for nd in circ.get("nodes", []):
            item = dict(nd)
            if keep_parts:
                item.setdefault("part_id", bom_node_pids.get(nd["id"]))
            else:
                item["part_id"] = None
            nodes.append(item)

        edges: List[Dict[str, Any]] = []
        for ed in circ.get("edges", []):
            item = dict(ed)
            label = f"{ed['source']} --({ed['mode']})--> {ed['target']}"
            if keep_parts:
                item.setdefault("part_id", bom_edge_pids.get(label))
            else:
                item["part_id"] = None
            edges.append(item)

        seq = [dict(sq) for sq in circ.get("sequestration", [])]
        return nodes, edges, seq

    # Case 2: candidates_*.json
    if "candidates" in payload:
        cands = payload["candidates"]
        idx = select_rank - 1
        if not (0 <= idx < len(cands)):
            raise SpecValidationError(f"select_rank={select_rank} out of range for {json_path}.")
        circ = cands[idx].get("post_denoise_circuit") or cands[idx]["circuit"]
        return (
            [dict(n) for n in circ.get("nodes", [])],
            [dict(e) for e in circ.get("edges", [])],
            [dict(sq) for sq in circ.get("sequestration", [])],
        )

    # Case 3: direct circuit JSON {"nodes": [...], "edges": [...], ...}
    if "nodes" in payload or "edges" in payload:
        return (
            [dict(n) for n in payload.get("nodes", [])],
            [dict(e) for e in payload.get("edges", [])],
            [dict(sq) for sq in payload.get("sequestration", [])],
        )

    raise SpecValidationError(f"Unrecognized controller JSON format in {json_path}.")


def _parse_controller_seed(
    ctrl_raw: Optional[Dict[str, Any]],
    design_mode: str,
    sensors: List[str],
    active_actuators: List[ActuatorSpec],
    yaml_dir: Path,
    parts_lib: Optional[Dict[str, Any]] = None,
) -> Optional[ControllerSeedSpec]:
    if not ctrl_raw:
        if design_mode in ("retune", "evaluate"):
            raise SpecValidationError(
                f"interface.design_mode='{design_mode}' requires an 'interface.controller' block."
            )
        return None

    default_lock = "all" if design_mode == "evaluate" else "topology"
    raw_nodes: List[Dict[str, Any]] = []
    raw_edges: List[Dict[str, Any]] = []
    raw_seq: List[Dict[str, Any]] = []

    from_json_raw = ctrl_raw.get("from_json")
    select_rank = int(ctrl_raw.get("select_rank", 1))
    from_json_resolved: Optional[str] = None

    if from_json_raw:
        json_path = _resolve_optional_path(str(from_json_raw), yaml_dir)
        from_json_resolved = str(json_path)
        raw_nodes, raw_edges, raw_seq = _load_circuit_from_json(json_path, select_rank, design_mode)

    # Inline YAML nodes/edges/sequestration override or extend JSON-loaded seed
    if ctrl_raw.get("nodes"):
        node_idx = {n["id"]: i for i, n in enumerate(raw_nodes)}
        for nd in ctrl_raw["nodes"]:
            nd_copy = dict(nd)
            if nd_copy["id"] in node_idx:
                raw_nodes[node_idx[nd_copy["id"]]].update(nd_copy)
            else:
                raw_nodes.append(nd_copy)

    if ctrl_raw.get("edges"):
        edge_idx = {(e["source"], e["target"]): i for i, e in enumerate(raw_edges)}
        for ed in ctrl_raw["edges"]:
            ed_copy = dict(ed)
            key = (ed_copy["source"], ed_copy["target"])
            if key in edge_idx:
                raw_edges[edge_idx[key]].update(ed_copy)
            else:
                raw_edges.append(ed_copy)

    if ctrl_raw.get("sequestration"):
        seq_idx = {
            tuple(sorted((sq["species_a"], sq["species_b"]))): i
            for i, sq in enumerate(raw_seq)
        }
        for sq in ctrl_raw["sequestration"]:
            sq_copy = dict(sq)
            key = tuple(sorted((sq_copy["species_a"], sq_copy["species_b"])))
            if key in seq_idx:
                raw_seq[seq_idx[key]].update(sq_copy)
            else:
                raw_seq.append(sq_copy)

    # Resolve part_id parameters if parts_lib is available
    if parts_lib is not None:
        from lib.parts_lib import PartsCatalog
        catalog = PartsCatalog(parts_lib)
        resolved = catalog.resolve_controller_spec({"nodes": raw_nodes, "edges": raw_edges})
        raw_nodes = resolved["nodes"]
        raw_edges = resolved["edges"]

    nodes: List[ControllerNodeSpec] = []
    seen_node_ids: Set[str] = set()
    for nd in raw_nodes:
        nid = str(nd["id"]).strip()
        if nid in seen_node_ids:
            raise SpecValidationError(f"Duplicate controller node id '{nid}'.")
        seen_node_ids.add(nid)

        lock = str(nd.get("lock", default_lock)).strip()
        if lock not in VALID_LOCK_LEVELS:
            raise SpecValidationError(f"Invalid lock='{lock}' on node '{nid}'. Expected {VALID_LOCK_LEVELS}.")

        fam = nd.get("family")
        if fam is not None and fam not in ("srna", "protein"):
            raise SpecValidationError(f"Invalid family='{fam}' on node '{nid}'. Expected 'srna' or 'protein'.")

        layer_id = int(nd.get("layer_id", 0))
        if layer_id < 0:
            raise SpecValidationError(f"Invalid layer_id={layer_id} on node '{nid}'. Must be >= 0.")

        nodes.append(
            ControllerNodeSpec(
                id=nid,
                family=fam,
                tau_min=float(nd["tau_min"]) if nd.get("tau_min") is not None else None,
                alpha_0=float(nd["alpha_0"]) if nd.get("alpha_0") is not None else None,
                alpha_max=float(nd["alpha_max"]) if nd.get("alpha_max") is not None else None,
                w_tx=float(nd["w_tx"]) if nd.get("w_tx") is not None else None,
                w_tl=float(nd["w_tl"]) if nd.get("w_tl") is not None else None,
                part_id=str(nd["part_id"]) if nd.get("part_id") else None,
                tf_family=str(nd["tf_family"]) if nd.get("tf_family") else None,
                lock=lock,
                layer_id=layer_id,
            )
        )

    valid_sources = set(sensors) | seen_node_ids
    valid_act_targets = {f"act:{i}" for i in range(len(active_actuators))}
    valid_targets = seen_node_ids | valid_act_targets

    edges: List[ControllerEdgeSpec] = []
    for ed in raw_edges:
        src = str(ed["source"]).strip()
        dst = str(ed["target"]).strip()
        mode = str(ed.get("mode", "activate")).strip()
        lock = str(ed.get("lock", default_lock)).strip()

        if src not in valid_sources:
            raise SpecValidationError(
                f"Controller edge '{src} -> {dst}' references unknown source '{src}'. "
                f"Valid sources: {sorted(valid_sources)}"
            )
        if dst not in valid_targets:
            raise SpecValidationError(
                f"Controller edge '{src} -> {dst}' references unknown target '{dst}'. "
                f"Valid targets: {sorted(valid_targets)}"
            )
        if mode not in ("activate", "repress"):
            raise SpecValidationError(f"Invalid edge mode '{mode}' on '{src} -> {dst}'.")
        if lock not in VALID_LOCK_LEVELS:
            raise SpecValidationError(f"Invalid lock='{lock}' on edge '{src} -> {dst}'.")

        edges.append(
            ControllerEdgeSpec(
                source=src,
                target=dst,
                mode=mode,
                k_half=float(ed["k_half"]) if ed.get("k_half") is not None else None,
                hill_n=float(ed["hill_n"]) if ed.get("hill_n") is not None else None,
                part_id=str(ed["part_id"]) if ed.get("part_id") else None,
                lock=lock,
            )
        )

    sequestration: List[ControllerSequestrationSpec] = []
    for sq in raw_seq:
        sp_a = str(sq["species_a"]).strip()
        sp_b = str(sq["species_b"]).strip()
        lock = str(sq.get("lock", default_lock)).strip()
        if sp_a not in seen_node_ids or sp_b not in seen_node_ids or sp_a == sp_b:
            raise SpecValidationError(
                f"Invalid sequestration pair ({sp_a}, {sp_b}). Must reference two distinct controller nodes."
            )
        if lock not in VALID_LOCK_LEVELS:
            raise SpecValidationError(f"Invalid lock='{lock}' on sequestration ({sp_a}, {sp_b}).")
        k_seq_val = float(sq["k_seq"]) if sq.get("k_seq") is not None else None
        if k_seq_val is not None and k_seq_val < 0.0:
            raise SpecValidationError(f"k_seq must be >= 0 for sequestration ({sp_a}, {sp_b}).")
        sequestration.append(
            ControllerSequestrationSpec(
                species_a=sp_a,
                species_b=sp_b,
                k_seq=k_seq_val,
                lock=lock,
            )
        )

    if design_mode in ("retune", "evaluate") and not any(e.target.startswith("act:") for e in edges):
        raise SpecValidationError(
            f"interface.design_mode='{design_mode}' requires at least one edge targeting an actuator ('act:0', ...)."
        )

    return ControllerSeedSpec(
        nodes=nodes,
        edges=edges,
        sequestration=sequestration,
        from_json=from_json_resolved,
        select_rank=select_rank,
    )


def _parse_supergraph_spec(
    sg_raw: Optional[Dict[str, Any]],
    library: LibrarySpec,
) -> SupergraphSpec:
    if not sg_raw:
        return SupergraphSpec(node_portfolios=default_node_portfolios(library))

    layout = str(sg_raw.get("layout", "flat")).strip()
    if layout not in VALID_SUPERGRAPH_LAYOUTS:
        raise SpecValidationError(
            f"Invalid interface.supergraph.layout '{layout}'. Expected {VALID_SUPERGRAPH_LAYOUTS}."
        )
    growth_mode = str(sg_raw.get("growth_mode", "fixed")).strip()
    if growth_mode not in VALID_GROWTH_MODES:
        raise SpecValidationError(
            f"Invalid interface.supergraph.growth_mode '{growth_mode}'. Expected {VALID_GROWTH_MODES}."
        )
    max_layers = int(sg_raw.get("max_layers", 1))
    if max_layers < 1:
        raise SpecValidationError("interface.supergraph.max_layers must be >= 1.")

    prune_threshold = float(sg_raw.get("prune_threshold", 0.08))
    if not (0.0 <= prune_threshold < 1.0):
        raise SpecValidationError("interface.supergraph.prune_threshold must be in [0.0, 1.0).")

    ablation_tol_rel = float(sg_raw.get("ablation_tol_rel", 0.03))
    if ablation_tol_rel < 0.0:
        raise SpecValidationError("interface.supergraph.ablation_tol_rel must be >= 0.0.")

    port_raw = sg_raw.get("node_portfolios")
    if port_raw is None:
        portfolios = default_node_portfolios(library)
    else:
        portfolios = []
        for idx, p in enumerate(port_raw):
            n_prot = int(p.get("protein", 0))
            n_srna = int(p.get("srna", 0))
            if n_prot < 0 or n_srna < 0:
                raise SpecValidationError(f"supergraph.node_portfolios[{idx}] counts must be >= 0.")
            if n_prot > 0 and not library.allow_proteins:
                raise SpecValidationError(
                    f"supergraph.node_portfolios[{idx}] requests protein={n_prot} while allow_proteins=false."
                )
            if n_srna > 0 and not library.allow_srna:
                raise SpecValidationError(
                    f"supergraph.node_portfolios[{idx}] requests srna={n_srna} while allow_srna=false."
                )
            if n_prot + n_srna == 0 and not library.direct_sensor_actuation:
                raise SpecValidationError(
                    f"supergraph.node_portfolios[{idx}] has 0 nodes while direct_sensor_actuation=false."
                )
            if n_prot + n_srna > library.max_nodes:
                raise SpecValidationError(
                    f"supergraph.node_portfolios[{idx}] has {n_prot + n_srna} nodes > max_nodes={library.max_nodes}."
                )
            portfolios.append(NodePortfolioSpec(protein=n_prot, srna=n_srna))
        if not portfolios:
            raise SpecValidationError("supergraph.node_portfolios must not be empty if explicitly specified.")

    dn_raw = sg_raw.get("denoising") or {}
    denoising = DenoisingSpec(
        enabled=bool(dn_raw.get("enabled", True)),
        top_k_candidates=int(dn_raw.get("top_k_candidates", 8)),
        warmstart_lna=bool(dn_raw.get("warmstart_lna", True)),
        crn_cells=int(dn_raw.get("crn_cells", 24)),
        track_anchor_weight=float(dn_raw.get("track_anchor_weight", 10.0)),
    )
    if denoising.top_k_candidates < 1 or denoising.crn_cells < 2 or denoising.track_anchor_weight < 0.0:
        raise SpecValidationError("Invalid interface.supergraph.denoising bounds.")

    return SupergraphSpec(
        layout=layout,
        growth_mode=growth_mode,
        max_layers=max_layers,
        node_portfolios=portfolios,
        prune_threshold=prune_threshold,
        ablation_tol_rel=ablation_tol_rel,
        denoising=denoising,
    )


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
        "design_mode": spec.interface.design_mode,
        "cell_failure_mode": spec.objective.cell_failure_mode,
        "supergraph_layout": spec.interface.supergraph.layout,
        "allowed_sensors": list(spec.interface.sensors),
        "forbidden_sensors": list(spec.interface.forbidden_sensors),
        "active_actuators": [
            f"{a.mode}:{a.reaction or a.target_species}" for a in active_acts
        ],
        "actuated_species": sorted(actuated_roots),
        "reachable_species": sorted(reachable),
        "sensors_in_closed_loop": sensors_downstream,
    }


def load_and_validate_spec(
    yaml_path: str | Path,
    base_parts_lib: Optional[str | Path] = None,
) -> ProblemSpec:
    path = Path(yaml_path).resolve()
    if not path.exists():
        raise SpecValidationError(f"Spec YAML file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecValidationError("Top-level YAML structure must be a mapping.")

    # 1. Host
    h_raw = raw.get("host") or {}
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
    parameters = {str(k): float(v) for k, v in (raw.get("parameters") or {}).items()}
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

        reactants = {str(k): int(v) for k, v in (r_raw.get("reactants") or {}).items()}
        products = {str(k): int(v) for k, v in (r_raw.get("products") or {}).items()}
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
    iface_raw = raw.get("interface") or {}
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

    design_mode = str(iface_raw.get("design_mode", "synthesize")).strip()
    if design_mode not in VALID_DESIGN_MODES:
        raise SpecValidationError(
            f"Invalid interface.design_mode '{design_mode}'. Expected one of {VALID_DESIGN_MODES}."
        )

    lib_raw = iface_raw.get("library") or {}
    n_bounds = lib_raw.get("hill_n_bounds", [1.2, 3.8])
    pairing_mode = str(lib_raw.get("pairing_mode", "prefer")).strip()
    if pairing_mode not in VALID_PAIRING_MODES:
        raise SpecValidationError(
            f"Invalid interface.library.pairing_mode '{pairing_mode}'. Expected one of {VALID_PAIRING_MODES}."
        )

    raw_extra = lib_raw.get("extra_parts_lib")
    if not raw_extra:
        extra_libs: List[str] = []
    elif isinstance(raw_extra, str):
        extra_libs = [str(_resolve_optional_path(raw_extra, path.parent))]
    else:
        extra_libs = [str(_resolve_optional_path(str(p), path.parent)) for p in raw_extra if p]

    library = LibrarySpec(
        allow_srna=bool(lib_raw.get("allow_srna", True)),
        allow_proteins=bool(lib_raw.get("allow_proteins", True)),
        direct_sensor_actuation=bool(lib_raw.get("direct_sensor_actuation", False)),
        max_nodes=int(lib_raw.get("max_nodes", 3)),
        max_edges=int(lib_raw.get("max_edges", 5)),
        hill_n_bounds=(float(n_bounds[0]), float(n_bounds[1])),
        ctrl_param_uncertainty=float(lib_raw.get("ctrl_param_uncertainty", 0.15)),
        pairing_mode=pairing_mode,
        extra_parts_lib=extra_libs,
        pin_parts={str(k): str(v) for k, v in (lib_raw.get("pin_parts") or {}).items()},
        exclude_parts=[str(x) for x in (lib_raw.get("exclude_parts") or [])],
    )

    if not library.allow_srna and not library.allow_proteins and not library.direct_sensor_actuation:
        raise SpecValidationError(
            "Invalid library configuration: if both allow_srna and allow_proteins are false, "
            "direct_sensor_actuation must be true."
        )

    loaded_parts_lib: Optional[Dict[str, Any]] = None
    if base_parts_lib is not None:
        from lib.parts_lib import load_parts_library
        loaded_parts_lib = load_parts_library(base_parts_lib, extra_paths=library.extra_parts_lib)

    active_acts_preview = [
        a for a in actuators
        if a.enabled and not (a.mode == "srna_degrade" and not library.allow_srna)
    ]
    controller_seed = _parse_controller_seed(
        ctrl_raw=iface_raw.get("controller"),
        design_mode=design_mode,
        sensors=sensors,
        active_actuators=active_acts_preview,
        yaml_dir=path.parent,
        parts_lib=loaded_parts_lib,
    )

    if controller_seed is not None:
        if design_mode in ("retune", "evaluate"):
            library.max_nodes = max(library.max_nodes, len(controller_seed.nodes))
            library.max_edges = max(library.max_edges, len(controller_seed.edges))
        else:
            if len(controller_seed.nodes) > library.max_nodes:
                raise SpecValidationError(
                    f"Scaffold controller has {len(controller_seed.nodes)} nodes, "
                    f"exceeding library.max_nodes={library.max_nodes}."
                )
            if len(controller_seed.edges) > library.max_edges:
                raise SpecValidationError(
                    f"Scaffold controller has {len(controller_seed.edges)} edges, "
                    f"exceeding library.max_edges={library.max_edges}."
                )

    supergraph = _parse_supergraph_spec(iface_raw.get("supergraph"), library)

    interface = InterfaceSpec(
        sensors=sensors,
        actuators=actuators,
        library=library,
        forbidden_sensors=forbidden_sensors,
        design_mode=design_mode,
        controller=controller_seed,
        supergraph=supergraph,
    )

    # 6. Objective
    obj_raw = raw.get("objective") or {}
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
    for sp_name, ceil_val in (obj_raw.get("safety_ceilings") or {}).items():
        if sp_name not in seen_species:
            raise SpecValidationError(f"Safety ceiling references unknown species '{sp_name}'.")
        val = float(ceil_val)
        if val <= 0.0:
            raise SpecValidationError(f"Safety ceiling for '{sp_name}' must be > 0.")
        safety_ceilings[sp_name] = val

    min_free_ribosomes = float(obj_raw.get("min_free_ribosomes", 0.50))
    if not (0.0 <= min_free_ribosomes < 1.0):
        raise SpecValidationError("objective.min_free_ribosomes must be in [0.0, 1.0).")

    cell_failure_mode = str(obj_raw.get("cell_failure_mode", "tag")).strip()
    if cell_failure_mode not in VALID_CELL_FAILURE_MODES:
        raise SpecValidationError(
            f"Invalid objective.cell_failure_mode '{cell_failure_mode}'. "
            f"Expected one of {VALID_CELL_FAILURE_MODES}."
        )
    safety_violation_max_frac = float(obj_raw.get("safety_violation_max_frac", 0.05))
    if not (0.0 <= safety_violation_max_frac <= 1.0):
        raise SpecValidationError("objective.safety_violation_max_frac must be in [0.0, 1.0].")
    cvar_alpha = float(obj_raw.get("cvar_alpha", 0.25))
    if not (0.0 < cvar_alpha <= 1.0):
        raise SpecValidationError("objective.cvar_alpha must be in (0.0, 1.0].")

    objective = ObjectiveSpec(
        t_horizon_min=t_horizon_min,
        targets=targets,
        safety_ceilings=safety_ceilings,
        min_free_ribosomes=min_free_ribosomes,
        cell_failure_mode=cell_failure_mode,
        safety_violation_max_frac=safety_violation_max_frac,
        cvar_alpha=cvar_alpha,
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
