"""Strict TDD test suite for newton_rl.verifier."""

from __future__ import annotations

import numpy as np
import pytest

from newton_rl.verifier import (
    ALLOWED_CONSTANTS,
    ALLOWED_FUNCTIONS,
    DEFAULT_MAX_PARAMS,
    FitResult,
    ScoreResult,
    VerificationError,
    compile_expression,
    fit_expression,
    score_submission,
    structural_recovery,
    validate_expression,
)


class TestASTSandbox:
    """Validate strict zero-eval AST whitelist and resource bounds."""

    @pytest.mark.parametrize(
        "bad_expr",
        [
            "__import__('os').system('echo pwned')",
            "__builtins__",
            "x.__class__",
            "x.real",
            "x[0]",
            "(lambda z: z)(x)",
            "[x for x in range(3)]",
            "{x for x in range(3)}",
            "{x: x for x in range(3)}",
            "True + x",
            "False * x",
            "1j + x",
            "x + (2 + 3j)",
            "'hello'",
            "None",
            "eval('x')",
            "exec('x=1')",
            "foo(x)",
            "sin(x, 1)",
            "sin(x=1)",
            "sin()",
            "sin + x",
            "x == 1",
            "x > 0",
            "x and y",
            "x if x > 0 else -x",
            "1e500 * x",
            "",
            "   ",
            "a_very_long_identifier_name_over_16 * x",
            "_hidden * x",
        ],
    )
    def test_rejects_unsafe_or_disallowed_expressions(self, bad_expr: str) -> None:
        with pytest.raises(VerificationError):
            validate_expression(bad_expr, ["x", "y"])

    def test_rejects_oversized_length(self) -> None:
        expr = " + ".join(["x"] * 130)  # > 512 chars
        assert len(expr) > 512
        with pytest.raises(VerificationError, match="length"):
            validate_expression(expr, ["x"])

    def test_rejects_excessive_ast_depth(self) -> None:
        # 22 nested unary/sin calls -> depth > 20, length < 512, nodes <= 64
        expr = "x"
        for _ in range(21):
            expr = f"sin({expr})"
        assert len(expr) <= 512
        with pytest.raises(VerificationError, match="depth"):
            validate_expression(expr, ["x"])

    def test_rejects_excessive_ast_nodes(self) -> None:
        # Balanced binary tree of 40 x terms -> depth ~7 (<= 20), len <= 512, nodes > 64
        terms = ["x"] * 40
        while len(terms) > 1:
            next_level = []
            for i in range(0, len(terms), 2):
                if i + 1 < len(terms):
                    next_level.append(f"({terms[i]}+{terms[i + 1]})")
                else:
                    next_level.append(terms[i])
            terms = next_level
        expr = terms[0]
        assert len(expr) <= 512
        with pytest.raises(VerificationError, match="node"):
            validate_expression(expr, ["x"])

    def test_allows_all_whitelisted_functions_and_constants(self) -> None:
        assert ALLOWED_FUNCTIONS == {
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
            "tanh",
            "sinh",
            "cosh",
        }
        assert set(ALLOWED_CONSTANTS.keys()) == {"pi", "e"}
        expr = "c0 * (sin(x) + cos(x) + tan(x) + exp(-x) + log(x + 2) + sqrt(abs(x)) + tanh(x) + sinh(x) + cosh(x)) + pi + e"
        validated = validate_expression(expr, ["x"])
        assert validated.param_names == ("c0",)
        assert validated.referenced_input_vars == ("x",)

    def test_vectorized_compile_expression_matches_numpy(self) -> None:
        expr = "c0 * exp(-c1 * r) / r**2 + pi * sin(r)"
        compiled = compile_expression(expr, ["r"])
        assert compiled.param_names == ("c0", "c1")
        r = np.array([[0.5], [1.0], [2.5], [4.0]])
        y = compiled(r, [2.5, 0.8])
        expected = 2.5 * np.exp(-0.8 * r[:, 0]) / (r[:, 0] ** 2) + np.pi * np.sin(r[:, 0])
        assert y.shape == (4,)
        assert y.dtype == np.float64
        np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)


class TestGuardsAndParameterCap:
    """Validate anti-constant guard and parameter cap enforcement."""

    @pytest.mark.parametrize("const_expr", ["3.14", "c0", "c0 + pi * e", "sin(1.0) + c0"])
    def test_anti_constant_guard_returns_zero_reward(self, const_expr: str) -> None:
        X_col = np.array([[0.5], [1.0], [2.0], [3.0]])
        y_col = 2.5 * X_col[:, 0] ** 2
        X_ver = np.array([[0.7], [1.5], [3.5], [5.0]])
        y_ver = 2.5 * X_ver[:, 0] ** 2

        score = score_submission(const_expr, ["x"], X_col, y_col, X_ver, y_ver)
        assert isinstance(score, ScoreResult)
        assert score.valid is False
        assert score.predictive_skill_r0 == 0.0
        assert score.predictive_skill_r2 == 0.0
        assert score.structural_recovery is False
        assert score.error_reason is not None

    def test_parameter_cap_global_max(self) -> None:
        # 7 free parameters exceeds default max_params=6 even with 20 unique points
        expr = "a*x + b*x**2 + c*sin(x) + d*cos(x) + f*exp(x) + g*tanh(x) + h"
        X = np.linspace(0.5, 5.0, 20).reshape(-1, 1)
        y = X[:, 0] ** 2

        fit_res = fit_expression(expr, ["x"], X, y)
        assert fit_res.valid is False
        assert "parameter" in (fit_res.error_reason or "").lower()

        score = score_submission(expr, ["x"], X, y, X, y)
        assert score.valid is False
        assert score.predictive_skill_r0 == 0.0
        assert score.predictive_skill_r2 == 0.0

    def test_parameter_cap_k_unique_points(self) -> None:
        # 5 parameters on 4 unique points (with duplicates within 1e-9) -> rejected
        expr = "a*x + b*x**2 + c*x**3 + d*sin(x) + f"
        X = np.array([[1.0], [1.0 + 1e-11], [2.0], [3.0], [4.0]])
        y = np.array([1.0, 1.0, 4.0, 9.0, 16.0])

        fit_res = fit_expression(expr, ["x"], X, y, max_params=DEFAULT_MAX_PARAMS)
        assert fit_res.valid is False
        assert "parameter" in (fit_res.error_reason or "").lower()

        score = score_submission(expr, ["x"], X, y, X, y)
        assert score.valid is False
        assert score.predictive_skill_r0 == 0.0
        assert score.predictive_skill_r2 == 0.0


class TestExactRecoveryAndDeterminism:
    """Validate deterministic nonlinear fitting, scoring, and structural recovery."""

    def test_1d_screened_inverse_square_recovery_and_determinism(self) -> None:
        gt_expr = "2.5 * exp(-0.8 * r) / r**2"
        rng = np.random.default_rng(42)
        collected_X = np.array([[0.5], [1.0], [1.5], [2.2], [3.0], [4.0]])
        collected_y = (
            2.5 * np.exp(-0.8 * collected_X[:, 0]) / (collected_X[:, 0] ** 2)
        )

        verif_X = rng.uniform(0.4, 6.0, size=(32, 1))
        verif_y = 2.5 * np.exp(-0.8 * verif_X[:, 0]) / (verif_X[:, 0] ** 2)

        submitted = "c0 * exp(-c1 * r) / r**2"
        s1 = score_submission(
            submitted,
            ["r"],
            collected_X,
            collected_y,
            verif_X,
            verif_y,
            ground_truth_expr=gt_expr,
        )
        s2 = score_submission(
            submitted,
            ["r"],
            collected_X,
            collected_y,
            verif_X,
            verif_y,
            ground_truth_expr=gt_expr,
        )

        assert s1.valid is True
        assert s1.predictive_skill_r0 > 0.999
        assert s1.predictive_skill_r2 > 0.999
        assert s1.structural_recovery is True
        assert s1.fitted_params is not None
        np.testing.assert_allclose(s1.fitted_params, (2.5, 0.8), atol=1e-4)
        # Strict determinism across repeated calls
        assert s1 == s2

    def test_2d_nonlinear_law_recovery(self) -> None:
        gt_expr = "1.8 * x**2 + 2.4 * sin(1.3 * y)"
        collected_X = np.array(
            [
                [0.5, 0.3],
                [1.2, 0.7],
                [2.0, 1.1],
                [-1.1, 1.8],
                [-2.2, -0.6],
                [1.7, -1.3],
                [0.2, -2.0],
                [2.5, 2.1],
            ]
        )
        collected_y = 1.8 * collected_X[:, 0] ** 2 + 2.4 * np.sin(
            1.3 * collected_X[:, 1]
        )

        rng = np.random.default_rng(7)
        verif_X = rng.uniform(-3.0, 3.0, size=(40, 2))
        verif_y = 1.8 * verif_X[:, 0] ** 2 + 2.4 * np.sin(1.3 * verif_X[:, 1])

        submitted = "a * x**2 + b * sin(c * y)"
        score = score_submission(
            submitted,
            ["x", "y"],
            collected_X,
            collected_y,
            verif_X,
            verif_y,
            ground_truth_expr=gt_expr,
        )

        assert score.valid is True
        assert score.predictive_skill_r0 > 0.999
        assert score.predictive_skill_r2 > 0.999
        assert score.structural_recovery is True

    def test_zero_parameter_exact_law(self) -> None:
        gt_expr = "3.0 * x**2 + 1.0"
        X_col = np.array([[1.0], [2.0], [3.0]])
        y_col = 3.0 * X_col[:, 0] ** 2 + 1.0
        X_ver = np.array([[0.5], [4.0], [5.0]])
        y_ver = 3.0 * X_ver[:, 0] ** 2 + 1.0

        fit_res = fit_expression("3.0 * x**2 + 1.0", ["x"], X_col, y_col)
        assert isinstance(fit_res, FitResult)
        assert fit_res.valid is True
        assert fit_res.param_names == ()
        assert fit_res.fitted_params == ()
        assert fit_res.train_mse == pytest.approx(0.0, abs=1e-12)

        score = score_submission(
            "x * (3.0 * x) + 1.0",
            ["x"],
            X_col,
            y_col,
            X_ver,
            y_ver,
            ground_truth_expr=gt_expr,
        )
        assert score.valid is True
        assert score.predictive_skill_r0 == pytest.approx(1.0)
        assert score.predictive_skill_r2 == pytest.approx(1.0)
        assert score.structural_recovery is True


class TestExtrapolationAndOverflow:
    """Validate extrapolation failure detection, masks, and NaN/Inf/overflow handling."""

    def test_polynomial_overfitting_fails_extrapolation(self) -> None:
        # True law: exp(-x); collected at 4 points in [0, 1.5], degree-3 poly fits 4 points exactly
        gt_expr = "exp(-x)"
        collected_X = np.array([[0.0], [0.5], [1.0], [1.5]])
        collected_y = np.exp(-collected_X[:, 0])

        verif_in = np.linspace(0.1, 1.4, 10).reshape(-1, 1)
        verif_extrap = np.linspace(3.0, 6.0, 10).reshape(-1, 1)
        verif_X = np.vstack([verif_in, verif_extrap])
        verif_y = np.exp(-verif_X[:, 0])
        in_mask = np.array([True] * 10 + [False] * 10)
        extrap_mask = ~in_mask

        poly_expr = "a + b*x + c*x**2 + d*x**3"
        score = score_submission(
            poly_expr,
            ["x"],
            collected_X,
            collected_y,
            verif_X,
            verif_y,
            verif_in_mask=in_mask,
            verif_extrap_mask=extrap_mask,
            ground_truth_expr=gt_expr,
        )

        assert score.valid is True
        assert score.train_mse is not None and score.train_mse < 1e-10
        assert score.in_domain_skill_r0 is not None and score.in_domain_skill_r0 > 0.99
        assert score.extrap_skill_r0 is not None and score.extrap_skill_r0 == 0.0
        assert score.extrap_skill_r2 is not None and score.extrap_skill_r2 < 0.05
        assert score.predictive_skill_r0 < 0.5
        assert score.structural_recovery is False

    @pytest.mark.parametrize(
        "bad_math_expr",
        [
            "exp(1000 * x)",
            "9**9**9**9 * x",
            "log(-x)",
            "sqrt(-x)",
            "x / (x - x)",
        ],
    )
    def test_nan_inf_overflow_returns_zero_cleanly(self, bad_math_expr: str) -> None:
        X_col = np.array([[1.0], [2.0], [3.0], [4.0]])
        y_col = np.array([1.0, 4.0, 9.0, 16.0])
        X_ver = np.array([[1.5], [2.5], [3.5]])
        y_ver = np.array([2.25, 6.25, 12.25])

        score = score_submission(bad_math_expr, ["x"], X_col, y_col, X_ver, y_ver)
        assert score.valid is False
        assert score.predictive_skill_r0 == 0.0
        assert score.predictive_skill_r2 == 0.0
        assert score.structural_recovery is False

    def test_zero_variance_verif_y_uses_eps_safely(self) -> None:
        X_col = np.array([[1.0], [2.0], [3.0]])
        y_col = np.array([1.0, 2.0, 3.0])
        X_ver = np.array([[4.0], [5.0]])
        y_ver = np.array([4.0, 4.0])  # zero variance

        score = score_submission("c0 * x", ["x"], X_col, y_col, X_ver, y_ver)
        assert score.valid is True
        assert score.verif_null_mse == 0.0
        assert np.isfinite(score.nmse)
        assert 0.0 <= score.predictive_skill_r0 <= 1.0
        assert 0.0 <= score.predictive_skill_r2 <= 1.0

    def test_structural_recovery_checks_tolerance_and_negative_cases(self) -> None:
        assert (
            structural_recovery(
                "c0 * exp(-c1 * r) / r**2",
                "2.5 * exp(-0.8 * r) / r**2",
                ["r"],
                {"c0": 2.501, "c1": 0.799},
            )
            is True
        )
        assert (
            structural_recovery(
                "c0 * r + c1",
                "2.5 * exp(-0.8 * r) / r**2",
                ["r"],
                [1.0, 2.0],
            )
            is False
        )
