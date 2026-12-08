"""Dataset-agnostic deterministic mathematical expression sandbox, fitter, and verifier."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import re
import signal
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares
import sympy

MAX_EXPR_LEN = 512
MAX_AST_DEPTH = 20
MAX_AST_NODES = 64
DEFAULT_MAX_PARAMS = 6
OVERFLOW_LIMIT = 1e12

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {"sin", "cos", "tan", "exp", "log", "sqrt", "abs", "tanh", "sinh", "cosh"}
)
ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}
IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")

_NUMPY_UNARY_FUNCS: dict[str, Callable[[Any], Any]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
}

_SYMPY_UNARY_FUNCS: dict[str, Any] = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "exp": sympy.exp,
    "log": sympy.log,
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
    "tanh": sympy.tanh,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
}

_ALLOWED_BINOPS: tuple[type[ast.operator], ...] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
)
_ALLOWED_UNARYOPS: tuple[type[ast.unaryop], ...] = (ast.UAdd, ast.USub)


class VerificationError(ValueError):
    """Raised when an expression, input array, or parameter budget violates sandbox/spec rules."""


class _SympyTimeoutError(TimeoutError):
    """Internal timeout exception for bounded symbolic simplification."""


@dataclass(frozen=True)
class ValidatedExpression:
    """Validated AST and extracted symbol metadata for a mathematical expression."""

    expression: str
    tree: ast.Expression
    input_vars: tuple[str, ...]
    referenced_input_vars: tuple[str, ...]
    param_names: tuple[str, ...]
    node_count: int
    depth: int


@dataclass(frozen=True)
class CompiledExpression:
    """Safe vectorized NumPy evaluator backed directly by a validated AST."""

    expression: str
    tree: ast.Expression
    input_vars: tuple[str, ...]
    referenced_input_vars: tuple[str, ...]
    param_names: tuple[str, ...]

    def __call__(
        self,
        X: ArrayLike,
        params: Mapping[str, float] | Sequence[float] | NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate the expression over input matrix X without eval/exec/lambdify."""
        X_arr = _coerce_input_matrix(X, len(self.input_vars))
        n = X_arr.shape[0]
        param_map = _resolve_param_map(self.param_names, params)

        env: dict[str, Any] = {
            name: np.float64(val) for name, val in ALLOWED_CONSTANTS.items()
        }
        for idx, var_name in enumerate(self.input_vars):
            env[var_name] = X_arr[:, idx]
        for pname, pval in param_map.items():
            env[pname] = np.float64(pval)

        with np.errstate(all="ignore"):
            raw = _eval_ast_node(self.tree.body, env)
            sanitized = _sanitize_array(raw)
            out = np.broadcast_to(sanitized, (n,)).astype(np.float64, copy=True)
        return _sanitize_array(out)


@dataclass(frozen=True)
class FitResult:
    """Result of fitting free parameters strictly on episode-collected observations."""

    valid: bool
    expression: str
    param_names: tuple[str, ...]
    fitted_params: tuple[float, ...] | None
    train_mse: float | None
    error_reason: str | None = None

    @property
    def params_dict(self) -> dict[str, float]:
        """Return mapping from parameter names to fitted scalar values."""
        if self.fitted_params is None:
            return {}
        return {name: val for name, val in zip(self.param_names, self.fitted_params)}


@dataclass(frozen=True)
class ScoreResult:
    """Complete deterministic grading output for a submitted expression."""

    valid: bool
    expression: str
    param_names: tuple[str, ...]
    fitted_params: tuple[float, ...] | None
    train_mse: float | None
    verif_mse: float | None
    verif_null_mse: float | None
    nmse: float | None
    predictive_skill_r0: float
    predictive_skill_r2: float
    in_domain_skill_r0: float | None = None
    in_domain_skill_r2: float | None = None
    extrap_skill_r0: float | None = None
    extrap_skill_r2: float | None = None
    structural_recovery: bool = False
    error_reason: str | None = None


def _validate_input_vars(input_vars: Sequence[str]) -> tuple[str, ...]:
    if not input_vars:
        raise VerificationError("input_vars must be non-empty")
    seen: set[str] = set()
    cleaned: list[str] = []
    for var in input_vars:
        if not isinstance(var, str) or not IDENTIFIER_RE.match(var):
            raise VerificationError(f"Invalid input variable name: {var!r}")
        if var in ALLOWED_FUNCTIONS:
            raise VerificationError(
                f"Input variable {var!r} conflicts with whitelisted math function"
            )
        if var in seen:
            raise VerificationError(f"Duplicate input variable name: {var!r}")
        seen.add(var)
        cleaned.append(var)
    return tuple(cleaned)


def _validate_ast_node(
    node: ast.AST,
    input_vars_set: frozenset[str],
    referenced_inputs: set[str],
    param_names: set[str],
) -> tuple[int, int]:
    """Recursively enforce AST whitelist and return (subtree_depth, semantic_node_count)."""
    if isinstance(node, ast.Expression):
        d, c = _validate_ast_node(
            node.body, input_vars_set, referenced_inputs, param_names
        )
        return 1 + d, 1 + c

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise VerificationError(
                f"Disallowed binary operator: {type(node.op).__name__}"
            )
        left_d, left_c = _validate_ast_node(
            node.left, input_vars_set, referenced_inputs, param_names
        )
        right_d, right_c = _validate_ast_node(
            node.right, input_vars_set, referenced_inputs, param_names
        )
        return 1 + max(left_d, right_d), 1 + left_c + right_c

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise VerificationError(
                f"Disallowed unary operator: {type(node.op).__name__}"
            )
        op_d, op_c = _validate_ast_node(
            node.operand, input_vars_set, referenced_inputs, param_names
        )
        return 1 + op_d, 1 + op_c

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            func_desc = (
                node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
            )
            raise VerificationError(f"Disallowed function call: {func_desc!r}")
        if node.keywords:
            raise VerificationError("Keyword arguments are not allowed in function calls")
        if len(node.args) != 1:
            raise VerificationError(
                f"Function {node.func.id!r} requires exactly 1 positional argument"
            )
        arg_d, arg_c = _validate_ast_node(
            node.args[0], input_vars_set, referenced_inputs, param_names
        )
        # Count Call + its function Name node (without counting Load boilerplate).
        return 1 + arg_d, 2 + arg_c

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise VerificationError("Only load context is permitted for identifiers")
        ident = node.id
        if not IDENTIFIER_RE.match(ident):
            raise VerificationError(f"Invalid identifier: {ident!r}")
        if ident in ALLOWED_FUNCTIONS:
            raise VerificationError(
                f"Function name {ident!r} cannot be used as a variable"
            )
        if ident in input_vars_set:
            referenced_inputs.add(ident)
        elif ident not in ALLOWED_CONSTANTS:
            param_names.add(ident)
        return 1, 1

    if isinstance(node, ast.Constant):
        # Reject bool explicitly (bool is a subclass of int in Python).
        if type(node.value) not in (int, float):
            raise VerificationError(
                f"Disallowed constant type: {type(node.value).__name__}"
            )
        val = float(node.value)
        if not math.isfinite(val):
            raise VerificationError("Non-finite numeric literal is not allowed")
        return 1, 1

    raise VerificationError(f"Disallowed AST node: {type(node).__name__}")


def validate_expression(
    expr: str,
    input_vars: Sequence[str],
    *,
    require_input_var: bool = True,
) -> ValidatedExpression:
    """Validate an expression against the zero-eval AST sandbox and variable rules."""
    if not isinstance(expr, str):
        raise VerificationError("Expression must be a string")
    stripped = expr.strip()
    if not stripped:
        raise VerificationError("Expression must be non-empty")
    if len(expr) > MAX_EXPR_LEN:
        raise VerificationError(
            f"Expression length {len(expr)} exceeds limit {MAX_EXPR_LEN}"
        )

    cleaned_vars = _validate_input_vars(input_vars)
    input_vars_set = frozenset(cleaned_vars)

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise VerificationError(f"Syntax error in expression: {exc.msg}") from exc

    referenced_inputs: set[str] = set()
    param_names: set[str] = set()
    depth, node_count = _validate_ast_node(
        tree, input_vars_set, referenced_inputs, param_names
    )
    if depth > MAX_AST_DEPTH:
        raise VerificationError(
            f"Expression AST depth {depth} exceeds limit {MAX_AST_DEPTH}"
        )

    if node_count > MAX_AST_NODES:
        raise VerificationError(
            f"Expression AST node count {node_count} exceeds limit {MAX_AST_NODES}"
        )

    if require_input_var and not referenced_inputs:
        raise VerificationError(
            "Expression must reference at least one input variable (anti-constant guard)"
        )

    return ValidatedExpression(
        expression=expr,
        tree=tree,
        input_vars=cleaned_vars,
        referenced_input_vars=tuple(sorted(referenced_inputs)),
        param_names=tuple(sorted(param_names)),
        node_count=node_count,
        depth=depth,
    )


def compile_expression(
    expr: str,
    input_vars: Sequence[str],
    *,
    require_input_var: bool = True,
) -> CompiledExpression:
    """Validate and compile an expression into a safe vectorized NumPy evaluator."""
    validated = validate_expression(
        expr, input_vars, require_input_var=require_input_var
    )
    return CompiledExpression(
        expression=validated.expression,
        tree=validated.tree,
        input_vars=validated.input_vars,
        referenced_input_vars=validated.referenced_input_vars,
        param_names=validated.param_names,
    )


def _sanitize_array(val: Any) -> Any:
    """Convert complex, non-finite, or >OVERFLOW_LIMIT values to float64 NaN."""
    if np.iscomplexobj(val):
        return np.full(np.shape(val), np.nan, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    bad = (~np.isfinite(arr)) | (np.abs(arr) > OVERFLOW_LIMIT)
    if np.any(bad):
        if arr.ndim == 0:
            return np.float64(np.nan)
        out = arr.copy()
        out[bad] = np.nan
        return out
    return arr


def _eval_ast_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    """Evaluate a pre-validated AST node directly in NumPy float64."""
    if isinstance(node, ast.Constant):
        return np.float64(node.value)

    if isinstance(node, ast.Name):
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +operand
        return -operand

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, env)
        right = _eval_ast_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return _sanitize_array(left + right)
        if isinstance(node.op, ast.Sub):
            return _sanitize_array(left - right)
        if isinstance(node.op, ast.Mult):
            return _sanitize_array(left * right)
        if isinstance(node.op, ast.Div):
            return _sanitize_array(np.divide(left, right))
        if isinstance(node.op, ast.Pow):
            return _sanitize_array(np.power(left, right))

    if isinstance(node, ast.Call):
        func_name = node.func.id  # type: ignore[union-attr]
        arg = _eval_ast_node(node.args[0], env)
        return _sanitize_array(_NUMPY_UNARY_FUNCS[func_name](arg))

    raise VerificationError(f"Unexpected AST node during evaluation: {type(node).__name__}")


def _coerce_input_matrix(X: ArrayLike, num_vars: int) -> NDArray[np.float64]:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        if num_vars != 1:
            raise VerificationError(
                f"Expected 2D input array of shape (k, {num_vars}), got 1D shape {arr.shape}"
            )
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise VerificationError(f"Expected 2D input array, got {arr.ndim}D")
    if arr.shape[0] == 0:
        raise VerificationError("Input array X must contain at least 1 row")
    if arr.shape[1] != num_vars:
        raise VerificationError(
            f"Expected {num_vars} input columns, got {arr.shape[1]}"
        )
    if not np.all(np.isfinite(arr)):
        raise VerificationError("Input array X contains non-finite values")
    return arr


def _coerce_target_vector(y: ArrayLike, expected_len: int) -> NDArray[np.float64]:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise VerificationError(f"Expected 1D target vector, got {arr.ndim}D")
    if arr.shape[0] != expected_len:
        raise VerificationError(
            f"Target length {arr.shape[0]} does not match X rows {expected_len}"
        )
    if not np.all(np.isfinite(arr)):
        raise VerificationError("Target vector y contains non-finite values")
    return arr


def _resolve_param_map(
    param_names: tuple[str, ...],
    params: Mapping[str, float] | Sequence[float] | NDArray[np.floating] | None,
) -> dict[str, float]:
    if not param_names:
        if params is not None and len(params) != 0:
            raise VerificationError(
                f"Expression has 0 free parameters, but got {len(params)}"
            )
        return {}
    if params is None:
        raise VerificationError(
            f"Expression requires {len(param_names)} parameters {param_names}, got None"
        )
    if isinstance(params, Mapping):
        missing = [p for p in param_names if p not in params]
        if missing:
            raise VerificationError(f"Missing parameters: {missing}")
        out = {p: float(params[p]) for p in param_names}
    else:
        if len(params) != len(param_names):
            raise VerificationError(
                f"Expected {len(param_names)} parameters {param_names}, got {len(params)}"
            )
        out = {p: float(v) for p, v in zip(param_names, params)}

    for k, v in out.items():
        if not math.isfinite(v):
            raise VerificationError(f"Non-finite value for parameter {k!r}: {v}")
    return out


def count_unique_inputs(X: ArrayLike, tol_decimals: int = 9) -> int:
    """Count unique input vectors in X after rounding to 10**(-tol_decimals)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0
    if not np.all(np.isfinite(arr)):
        raise VerificationError("Input array X contains non-finite values")
    # Adding 0.0 normalizes -0.0 to +0.0 before deduplication.
    rounded = np.round(arr, tol_decimals) + 0.0
    return int(np.unique(rounded, axis=0).shape[0])


def _deterministic_starts(expr: str, num_params: int, n_starts: int) -> list[NDArray[np.float64]]:
    """Build deterministic initial guesses seeded by sha256(f'{expr}:{num_params}')."""
    anchors = [
        np.full(num_params, 1.0, dtype=np.float64),
        np.full(num_params, 0.1, dtype=np.float64),
        np.full(num_params, -1.0, dtype=np.float64),
    ]
    if n_starts <= len(anchors):
        return anchors[: max(1, n_starts)]

    digest = hashlib.sha256(f"{expr}:{num_params}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)

    starts = list(anchors)
    extra = n_starts - len(anchors)
    log_scales = np.linspace(-1.5, 1.5, max(extra, 2))
    for i in range(extra):
        if i == 0:
            exponents = rng.uniform(-1.5, 1.5, size=num_params)
        else:
            base_scale = log_scales[i % len(log_scales)]
            exponents = base_scale + rng.uniform(-0.35, 0.35, size=num_params)
        signs = rng.choice([-1.0, 1.0], size=num_params)
        starts.append((signs * (10.0 ** exponents)).astype(np.float64))
    return starts


def fit_expression(
    expr: str,
    input_vars: Sequence[str],
    collected_X: ArrayLike,
    collected_y: ArrayLike,
    *,
    max_params: int = DEFAULT_MAX_PARAMS,
    n_starts: int = 4,
    max_nfev: int = 200,
) -> FitResult:
    """Fit free parameters strictly on collected_X and collected_y using deterministic TRF."""
    param_names: tuple[str, ...] = ()
    try:
        compiled = compile_expression(expr, input_vars, require_input_var=True)
        param_names = compiled.param_names
        X_arr = _coerce_input_matrix(collected_X, len(compiled.input_vars))
        y_arr = _coerce_target_vector(collected_y, X_arr.shape[0])

        k_unique = count_unique_inputs(X_arr, tol_decimals=9)
        cap = min(max_params, k_unique)
        num_params = len(param_names)
        if num_params > cap:
            raise VerificationError(
                f"Parameter count {num_params} exceeds cap min(max_params={max_params}, "
                f"k_unique={k_unique}) = {cap}"
            )
    except VerificationError as exc:
        return FitResult(
            valid=False,
            expression=expr,
            param_names=param_names,
            fitted_params=None,
            train_mse=None,
            error_reason=str(exc),
        )

    if len(param_names) == 0:
        y_pred = compiled(X_arr, None)
        if not np.all(np.isfinite(y_pred)):
            return FitResult(
                valid=False,
                expression=expr,
                param_names=param_names,
                fitted_params=None,
                train_mse=None,
                error_reason="Non-finite or overflow prediction on training observations",
            )
        mse = float(np.mean((y_pred - y_arr) ** 2))
        return FitResult(
            valid=True,
            expression=expr,
            param_names=param_names,
            fitted_params=(),
            train_mse=mse,
            error_reason=None,
        )

    def residuals(p: NDArray[np.float64]) -> NDArray[np.float64]:
        y_pred = compiled(X_arr, p)
        if not np.all(np.isfinite(y_pred)):
            raise ValueError("Non-finite prediction during optimization")
        return y_pred - y_arr

    best_mse = math.inf
    best_params: tuple[float, ...] | None = None

    for x0 in _deterministic_starts(expr, len(param_names), n_starts):
        try:
            res = least_squares(
                residuals,
                x0=x0,
                method="trf",
                max_nfev=max_nfev,
            )
            y_pred = compiled(X_arr, res.x)
            if not np.all(np.isfinite(y_pred)):
                continue
            mse = float(np.mean((y_pred - y_arr) ** 2))
            if math.isfinite(mse) and mse < best_mse:
                best_mse = mse
                best_params = tuple(float(v) for v in res.x)
        except Exception:
            continue

    if best_params is None:
        return FitResult(
            valid=False,
            expression=expr,
            param_names=param_names,
            fitted_params=None,
            train_mse=None,
            error_reason="Optimization failed or produced non-finite values across all starts",
        )

    return FitResult(
        valid=True,
        expression=expr,
        param_names=param_names,
        fitted_params=best_params,
        train_mse=best_mse,
        error_reason=None,
    )


def _ast_to_sympy(node: ast.AST, sym_env: Mapping[str, sympy.Expr]) -> sympy.Expr:
    """Translate a validated Python AST into a SymPy expression without eval/sympify."""
    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return sympy.Integer(node.value)
        return sympy.Float(float(node.value))

    if isinstance(node, ast.Name):
        return sym_env[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _ast_to_sympy(node.operand, sym_env)
        return operand if isinstance(node.op, ast.UAdd) else -operand

    if isinstance(node, ast.BinOp):
        left = _ast_to_sympy(node.left, sym_env)
        right = _ast_to_sympy(node.right, sym_env)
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
        func_name = node.func.id  # type: ignore[union-attr]
        arg = _ast_to_sympy(node.args[0], sym_env)
        return _SYMPY_UNARY_FUNCS[func_name](arg)

    raise VerificationError(f"Unsupported AST node for SymPy conversion: {type(node).__name__}")


@contextmanager
def _sympy_timeout(seconds: float) -> Iterator[None]:
    """Best-effort wall-clock timeout guard for SymPy operations on POSIX main thread."""
    use_alarm = (
        seconds > 0
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        yield
        return

    def _handler(_signum: int, _frame: Any) -> None:
        raise _SympyTimeoutError("SymPy symbolic check timed out")

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])


def _is_sympy_real_number(expr: sympy.Expr) -> bool:
    return bool(expr.is_Number)


def _sympy_numbers_close(a: sympy.Expr, b: sympy.Expr, tol: float) -> bool:
    try:
        ca = complex(a.evalf())
        cb = complex(b.evalf())
    except (TypeError, ValueError):
        return False
    if abs(ca.imag) > 1e-12 or abs(cb.imag) > 1e-12:
        return False
    fa, fb = ca.real, cb.real
    return abs(fa - fb) <= tol * max(1.0, abs(fb))


def _strip_unit_mul_factor(expr: sympy.Expr, tol: float) -> sympy.Expr:
    """Strip a leading numeric factor within tol of 1.0 in a Mul node."""
    if isinstance(expr, sympy.Mul) and expr.args and _is_sympy_real_number(expr.args[0]):
        if _sympy_numbers_close(expr.args[0], sympy.Integer(1), tol):
            rest = expr.args[1:]
            return rest[0] if len(rest) == 1 else sympy.Mul(*rest, evaluate=False)
    return expr


def _sympy_trees_close(a: sympy.Expr, b: sympy.Expr, tol: float) -> bool:
    """Compare two SymPy expression trees allowing numeric constants within tol."""
    if _is_sympy_real_number(a) and _is_sympy_real_number(b):
        return _sympy_numbers_close(a, b, tol)

    a_norm = _strip_unit_mul_factor(a, tol)
    b_norm = _strip_unit_mul_factor(b, tol)

    if type(a_norm) is not type(b_norm):
        return False
    if isinstance(a_norm, sympy.Symbol):
        return a_norm == b_norm
    if len(a_norm.args) != len(b_norm.args):
        return False
    if not a_norm.args:
        return a_norm == b_norm

    if isinstance(a_norm, (sympy.Add, sympy.Mul)):
        # Match args greedily/backtracking for commutative ops in case ordering differs
        used = [False] * len(b_norm.args)

        def _match_idx(idx: int) -> bool:
            if idx == len(a_norm.args):
                return True
            arg_a = a_norm.args[idx]
            for j, arg_b in enumerate(b_norm.args):
                if not used[j] and _sympy_trees_close(arg_a, arg_b, tol):
                    used[j] = True
                    if _match_idx(idx + 1):
                        return True
                    used[j] = False
            return False

        return _match_idx(0)

    return all(
        _sympy_trees_close(ca, cb, tol)
        for ca, cb in zip(a_norm.args, b_norm.args)
    )


def _numerical_equivalence_fallback(
    submitted_compiled: CompiledExpression,
    gt_compiled: CompiledExpression,
    param_map: Mapping[str, float],
    eval_points: ArrayLike | None,
    tol: float,
) -> bool:
    """Fast deterministic numerical check on verification or multi-scale probe points."""
    d = len(gt_compiled.input_vars)
    if eval_points is not None:
        pts = _coerce_input_matrix(eval_points, d)
    else:
        rng = np.random.default_rng(0)
        pos = rng.uniform(0.25, 2.5, size=(32, d))
        neg = rng.uniform(-2.5, -0.25, size=(32, d))
        pts = np.vstack([pos, neg])

    gt_vals = gt_compiled(pts, None)
    valid_gt = np.isfinite(gt_vals)
    if int(np.sum(valid_gt)) < min(8, len(pts)):
        return False

    sub_vals = submitted_compiled(pts[valid_gt], param_map)
    if not np.all(np.isfinite(sub_vals)):
        return False

    gt_valid_vals = gt_vals[valid_gt]
    rel_err = np.abs(sub_vals - gt_valid_vals) / np.maximum(np.abs(gt_valid_vals), 1.0)
    return bool(np.all(rel_err <= tol))


def structural_recovery(
    submitted_expr: str,
    ground_truth_expr: str,
    input_vars: Sequence[str],
    fitted_params: Mapping[str, float] | Sequence[float] | None = None,
    *,
    tol: float = 1e-2,
    timeout_seconds: float = 2.0,
    eval_points: ArrayLike | None = None,
) -> bool:
    """Check symbolic/structural equivalence up to numeric tolerance tol.

    Strategy (all AST-sandboxed without sympy.sympify on raw strings):
      1. Validate both expressions via AST sandbox and convert ASTs directly to SymPy.
      2. Substitute fitted_params into the submitted expression.
      3. Within a wall-clock timeout, test exact symbolic difference == 0, symbolic
         ratio == 1 (within tol), and constant-tolerant SymPy tree equivalence
         on raw and expanded forms.
      4. If SymPy is inconclusive (e.g., transcendental identities with float constants),
         fall back to fast numerical equivalence across verification or probe points.
    """
    try:
        sub_compiled = compile_expression(
            submitted_expr, input_vars, require_input_var=True
        )
        gt_compiled = compile_expression(
            ground_truth_expr, input_vars, require_input_var=True
        )
        if gt_compiled.param_names:
            raise VerificationError(
                f"ground_truth_expr must not have unbound parameters: {gt_compiled.param_names}"
            )
        param_map = _resolve_param_map(sub_compiled.param_names, fitted_params)
    except VerificationError:
        return False

    base_env: dict[str, sympy.Expr] = {
        "pi": sympy.pi,
        "e": sympy.E,
    }
    for v in sub_compiled.input_vars:
        base_env[v] = sympy.Symbol(v, real=True)

    sub_env = dict(base_env)
    for pname, pval in param_map.items():
        sub_env[pname] = sympy.Float(pval)

    sub_sym = _ast_to_sympy(sub_compiled.tree.body, sub_env)
    gt_sym = _ast_to_sympy(gt_compiled.tree.body, base_env)

    try:
        with _sympy_timeout(timeout_seconds):
            diff = sympy.simplify(sub_sym - gt_sym)
            if diff == 0:
                return True
            if _is_sympy_real_number(diff) and _sympy_numbers_close(
                diff, sympy.Integer(0), tol
            ):
                return True

            if gt_sym != 0:
                ratio = sympy.simplify(sub_sym / gt_sym)
                if _is_sympy_real_number(ratio) and _sympy_numbers_close(
                    ratio, sympy.Integer(1), tol
                ):
                    return True

            if _sympy_trees_close(sub_sym, gt_sym, tol):
                return True

            sub_exp = sympy.expand(sub_sym)
            gt_exp = sympy.expand(gt_sym)
            if _sympy_trees_close(sub_exp, gt_exp, tol):
                return True
    except _SympyTimeoutError:
        pass
    except Exception:
        pass

    return _numerical_equivalence_fallback(
        sub_compiled, gt_compiled, param_map, eval_points, tol
    )


def _compute_skill_metrics(
    y_pred: NDArray[np.float64], y_true: NDArray[np.float64]
) -> tuple[float, float, float, float, float]:
    """Return (mse, null_mse, nmse, r0, r2) for finite predictions and targets."""
    verif_mse = float(np.mean((y_pred - y_true) ** 2))
    verif_null_mse = float(np.var(y_true))
    eps = float(1e-12 * (1.0 + float(np.mean(y_true)) ** 2))
    nmse = float(verif_mse / (verif_null_mse + eps))
    if not (math.isfinite(verif_mse) and math.isfinite(nmse)):
        return verif_mse, verif_null_mse, math.inf, 0.0, 0.0
    r0 = float(np.clip(1.0 - nmse, 0.0, 1.0))
    r2 = float((1.0 + nmse) ** (-2))
    return verif_mse, verif_null_mse, nmse, r0, r2


def score_submission(
    expr: str,
    input_vars: Sequence[str],
    collected_X: ArrayLike,
    collected_y: ArrayLike,
    verif_X: ArrayLike,
    verif_y: ArrayLike,
    *,
    verif_in_mask: ArrayLike | None = None,
    verif_extrap_mask: ArrayLike | None = None,
    ground_truth_expr: str | None = None,
    max_params: int = DEFAULT_MAX_PARAMS,
    n_starts: int = 8,
    max_nfev: int = 200,
) -> ScoreResult:
    """Fit strictly on collected observations and score on hidden verification points."""
    fit_res = fit_expression(
        expr,
        input_vars,
        collected_X,
        collected_y,
        max_params=max_params,
        n_starts=n_starts,
        max_nfev=max_nfev,
    )
    if not fit_res.valid or fit_res.fitted_params is None:
        return ScoreResult(
            valid=False,
            expression=expr,
            param_names=fit_res.param_names,
            fitted_params=None,
            train_mse=fit_res.train_mse,
            verif_mse=None,
            verif_null_mse=None,
            nmse=None,
            predictive_skill_r0=0.0,
            predictive_skill_r2=0.0,
            structural_recovery=False,
            error_reason=fit_res.error_reason,
        )

    try:
        compiled = compile_expression(expr, input_vars, require_input_var=True)
        verif_X_arr = _coerce_input_matrix(verif_X, len(compiled.input_vars))
        verif_y_arr = _coerce_target_vector(verif_y, verif_X_arr.shape[0])
    except VerificationError as exc:
        return ScoreResult(
            valid=False,
            expression=expr,
            param_names=fit_res.param_names,
            fitted_params=fit_res.fitted_params,
            train_mse=fit_res.train_mse,
            verif_mse=None,
            verif_null_mse=None,
            nmse=None,
            predictive_skill_r0=0.0,
            predictive_skill_r2=0.0,
            structural_recovery=False,
            error_reason=str(exc),
        )

    verif_pred = compiled(verif_X_arr, fit_res.fitted_params)
    if not np.all(np.isfinite(verif_pred)):
        return ScoreResult(
            valid=False,
            expression=expr,
            param_names=fit_res.param_names,
            fitted_params=fit_res.fitted_params,
            train_mse=fit_res.train_mse,
            verif_mse=None,
            verif_null_mse=None,
            nmse=None,
            predictive_skill_r0=0.0,
            predictive_skill_r2=0.0,
            structural_recovery=False,
            error_reason="Non-finite or overflow prediction on verification configurations",
        )

    verif_mse, verif_null_mse, nmse, r0, r2 = _compute_skill_metrics(
        verif_pred, verif_y_arr
    )
    if not math.isfinite(nmse):
        return ScoreResult(
            valid=False,
            expression=expr,
            param_names=fit_res.param_names,
            fitted_params=fit_res.fitted_params,
            train_mse=fit_res.train_mse,
            verif_mse=None,
            verif_null_mse=verif_null_mse,
            nmse=None,
            predictive_skill_r0=0.0,
            predictive_skill_r2=0.0,
            structural_recovery=False,
            error_reason="Non-finite NMSE on verification configurations",
        )

    in_r0: float | None = None
    in_r2: float | None = None
    if verif_in_mask is not None:
        mask = np.asarray(verif_in_mask, dtype=bool)
        if mask.shape != (verif_X_arr.shape[0],):
            raise VerificationError("verif_in_mask shape must match verif_X rows")
        if np.any(mask):
            _, _, _, in_r0, in_r2 = _compute_skill_metrics(
                verif_pred[mask], verif_y_arr[mask]
            )

    extrap_r0: float | None = None
    extrap_r2: float | None = None
    if verif_extrap_mask is not None:
        mask = np.asarray(verif_extrap_mask, dtype=bool)
        if mask.shape != (verif_X_arr.shape[0],):
            raise VerificationError("verif_extrap_mask shape must match verif_X rows")
        if np.any(mask):
            _, _, _, extrap_r0, extrap_r2 = _compute_skill_metrics(
                verif_pred[mask], verif_y_arr[mask]
            )

    recovered = False
    if ground_truth_expr is not None:
        recovered = structural_recovery(
            expr,
            ground_truth_expr,
            input_vars,
            fit_res.params_dict,
            eval_points=verif_X_arr,
        )

    return ScoreResult(
        valid=True,
        expression=expr,
        param_names=fit_res.param_names,
        fitted_params=fit_res.fitted_params,
        train_mse=fit_res.train_mse,
        verif_mse=verif_mse,
        verif_null_mse=verif_null_mse,
        nmse=nmse,
        predictive_skill_r0=r0,
        predictive_skill_r2=r2,
        in_domain_skill_r0=in_r0,
        in_domain_skill_r2=in_r2,
        extrap_skill_r0=extrap_r0,
        extrap_skill_r2=extrap_r2,
        structural_recovery=recovered,
        error_reason=None,
    )
