"""Schema definitions and safe AST expression utilities for Newton-RL Physical Worlds.

Includes MIT-attributed schema abstractions for parameterized physical laws derived
from HKUST-KnowComp/NewtonBench.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np

AST_ALLOWED_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "tanh": math.tanh,
    "sinh": math.sinh,
    "cosh": math.cosh,
}

AST_EXTRA_TRIG_FUNCS: dict[str, Callable[[float], float]] = {
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
}

VALID_DIFFICULTIES = ("easy", "medium", "hard")
VALID_VERSIONS = ("v0", "v1", "v2")
VALID_SPLITS = (
    "train",
    "train_pilot",
    "cal_g1",
    "val_id",
    "test_id",
    "test_structural",
)


def _validate_ast_node(
    node: ast.AST,
    allowed_vars: set[str],
    allowed_funcs: set[str],
) -> None:
    """Recursively validate an AST node against the strict Newton-RL whitelist."""
    if isinstance(node, ast.Expression):
        _validate_ast_node(node.body, allowed_vars, allowed_funcs)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        return
    if isinstance(node, ast.Name):
        if node.id not in allowed_vars:
            raise ValueError(f"Disallowed variable name: {node.id!r}")
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        _validate_ast_node(node.left, allowed_vars, allowed_funcs)
        _validate_ast_node(node.right, allowed_vars, allowed_funcs)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        _validate_ast_node(node.operand, allowed_vars, allowed_funcs)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs:
            func_name = getattr(node.func, "id", type(node.func).__name__)
            raise ValueError(f"Disallowed function call: {func_name!r}")
        if node.keywords or len(node.args) != 1:
            raise ValueError("Whitelisted functions accept exactly 1 positional argument")
        _validate_ast_node(node.args[0], allowed_vars, allowed_funcs)
        return
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def validate_ast_expr(
    expr: str,
    allowed_vars: Iterable[str],
    extra_funcs: Iterable[str] = (),
) -> ast.Expression:
    """Parse and validate `expr` against the Newton-RL AST whitelist."""
    tree = ast.parse(expr, mode="eval")
    allowed_func_set = set(AST_ALLOWED_FUNCS) | set(extra_funcs)
    _validate_ast_node(tree, set(allowed_vars), allowed_func_set)
    return tree


def _eval_ast_node(
    node: ast.AST,
    inputs: Mapping[str, float],
    func_map: Mapping[str, Callable[[float], float]],
) -> float:
    """Evaluate a validated AST node deterministically using float64 math."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, inputs, func_map)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return float(inputs[node.id])
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_node(node.operand, inputs, func_map)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, inputs, func_map)
        right = _eval_ast_node(node.right, inputs, func_map)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
    if isinstance(node, ast.Call):
        arg = _eval_ast_node(node.args[0], inputs, func_map)
        return float(func_map[node.func.id](arg))  # type: ignore[attr-defined]
    raise ValueError(f"Unexpected AST node: {type(node).__name__}")


def eval_ast_expr(
    expr: str,
    inputs: Mapping[str, float],
    extra_funcs: Mapping[str, Callable[[float], float]] | None = None,
) -> float:
    """Validate and evaluate an expression string on `inputs`."""
    func_map = dict(AST_ALLOWED_FUNCS)
    if extra_funcs:
        func_map.update(extra_funcs)
    tree = validate_ast_expr(
        expr,
        allowed_vars=inputs.keys(),
        extra_funcs=extra_funcs.keys() if extra_funcs else (),
    )
    return float(_eval_ast_node(tree, inputs, func_map))


@dataclass(frozen=True)
class LawTemplate:
    """Parameterized physical law template derived from NewtonBench."""

    template_id: str
    domain: str
    difficulty: str
    version: str
    input_vars: list[str]
    physical_vars: list[str]
    bounds: dict[str, tuple[float, float]]
    canonical_params: dict[str, float]
    mechanism_tags: list[str]
    eval_fn: Callable[[Mapping[str, float], Mapping[str, float]], float]
    expr_fn: Callable[[Mapping[str, float]], str]
    ast_whitelisted: bool = True
    required_extra_funcs: tuple[str, ...] = ()
    param_scale_range: tuple[float, float] = (0.3, 3.0)
    log_sampling_vars: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.difficulty not in VALID_DIFFICULTIES:
            raise ValueError(f"Invalid difficulty: {self.difficulty!r}")
        if self.version not in VALID_VERSIONS:
            raise ValueError(f"Invalid version: {self.version!r}")
        if len(self.input_vars) != len(self.physical_vars):
            raise ValueError("input_vars and physical_vars must have the same length")
        if set(self.bounds.keys()) != set(self.input_vars):
            raise ValueError("bounds keys must match input_vars exactly")
        for var, (lo, hi) in self.bounds.items():
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"Invalid bounds for {var}: {(lo, hi)}")

    def sample_params(self, rng: np.random.Generator) -> dict[str, float]:
        """Sample continuous parameters log-uniformly around canonical values."""
        lo_mult, hi_mult = self.param_scale_range
        log_lo, log_hi = math.log(lo_mult), math.log(hi_mult)
        return {
            name: float(base_val * math.exp(float(rng.uniform(log_lo, log_hi))))
            for name, base_val in self.canonical_params.items()
        }


@dataclass
class PhysicalWorld:
    """Concrete, self-contained physical discovery world instance."""

    world_id: str
    domain: str
    difficulty: str
    version: str
    split: str
    input_vars: list[str]
    bounds: dict[str, tuple[float, float]]
    ground_truth_expr: str
    params: dict[str, float]
    mechanism_tags: list[str]
    verif_X: list[list[float]]
    verif_y: list[float]
    verif_is_extrap: list[bool]
    noise_std_rel: float = 0.0
    template_id: str = ""
    physical_vars: list[str] = field(default_factory=list)
    param_seed: int = 0
    mse_null: float = 0.0

    def __post_init__(self) -> None:
        if self.mse_null == 0.0 and self.verif_y:
            self.mse_null = float(np.var(np.asarray(self.verif_y, dtype=np.float64)))
        self._compiled_tree: ast.Expression | None = None

    def _get_tree(self) -> ast.Expression:
        if self._compiled_tree is None:
            self._compiled_tree = validate_ast_expr(
                self.ground_truth_expr,
                allowed_vars=self.input_vars,
            )
        return self._compiled_tree

    def evaluate(
        self,
        inputs: Mapping[str, float],
        rng: np.random.Generator | None = None,
    ) -> float:
        """Evaluate the ground-truth law at `inputs` (keyed by `input_vars`)."""
        missing = [v for v in self.input_vars if v not in inputs]
        if missing:
            raise ValueError(f"Missing input variables: {missing}")
        clean_inputs = {v: float(inputs[v]) for v in self.input_vars}
        y = float(_eval_ast_node(self._get_tree(), clean_inputs, AST_ALLOWED_FUNCS))
        if self.noise_std_rel > 0.0:
            generator = rng if rng is not None else np.random.default_rng()
            y = float(y * (1.0 + float(generator.normal(0.0, self.noise_std_rel))))
        return y

    def to_dict(self) -> dict[str, Any]:
        """Serialize world to a JSON-compatible dictionary."""
        return {
            "world_id": self.world_id,
            "template_id": self.template_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "version": self.version,
            "split": self.split,
            "input_vars": list(self.input_vars),
            "physical_vars": list(self.physical_vars),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "ground_truth_expr": self.ground_truth_expr,
            "params": {k: float(v) for k, v in self.params.items()},
            "mechanism_tags": list(self.mechanism_tags),
            "verif_X": [[float(x) for x in row] for row in self.verif_X],
            "verif_y": [float(y) for y in self.verif_y],
            "verif_is_extrap": [bool(b) for b in self.verif_is_extrap],
            "noise_std_rel": float(self.noise_std_rel),
            "param_seed": int(self.param_seed),
            "mse_null": float(self.mse_null),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhysicalWorld:
        """Deserialize world from a dictionary produced by `to_dict()`."""
        bounds = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in data["bounds"].items()
        }
        return cls(
            world_id=str(data["world_id"]),
            template_id=str(data.get("template_id", "")),
            domain=str(data["domain"]),
            difficulty=str(data["difficulty"]),
            version=str(data["version"]),
            split=str(data["split"]),
            input_vars=[str(v) for v in data["input_vars"]],
            physical_vars=[str(v) for v in data.get("physical_vars", [])],
            bounds=bounds,
            ground_truth_expr=str(data["ground_truth_expr"]),
            params={str(k): float(v) for k, v in data["params"].items()},
            mechanism_tags=[str(t) for t in data["mechanism_tags"]],
            verif_X=[[float(x) for x in row] for row in data["verif_X"]],
            verif_y=[float(y) for y in data["verif_y"]],
            verif_is_extrap=[bool(b) for b in data["verif_is_extrap"]],
            noise_std_rel=float(data.get("noise_std_rel", 0.0)),
            param_seed=int(data.get("param_seed", 0)),
            mse_null=float(data.get("mse_null", 0.0)),
        )
