"""Parameterized physical law templates derived from HKUST-KnowComp/NewtonBench.

MIT License Attribution:
    The physical law structures and domain definitions in this module are derived
    from HKUST-KnowComp/NewtonBench (https://github.com/HKUST-KnowComp/NewtonBench),
    Copyright (c) 2025 HKUST-KnowComp, licensed under the MIT License.

All active Newton-RL templates use pure Python/math/numpy operations, include
anonymized input variable names (`x1, x2, ...`) alongside physical variable
metadata, support deterministic continuous parameter resampling, and render
exact symbolic expressions matching the Newton-RL AST whitelist.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping

from .schema import LawTemplate

_E = math.e

# Four domains held out completely for the Structural Holdout split
HELD_OUT_DOMAINS: tuple[str, ...] = (
    "m6_underdamped_harmonic",
    "m9_hooke_law",
    "m10_be_distribution",
    "m14_screened_drag",
)


def _fmt(val: float) -> str:
    """Format a float64 constant with full round-trip precision."""
    return repr(float(val))


def _make_template(
    *,
    domain: str,
    difficulty: str,
    version: str,
    physical_vars: list[str],
    bounds_list: list[tuple[float, float]],
    canonical_params: dict[str, float],
    mechanism_tags: list[str],
    eval_fn: Callable[[Mapping[str, float], Mapping[str, float]], float],
    expr_fn: Callable[[Mapping[str, float]], str],
    ast_whitelisted: bool = True,
    required_extra_funcs: tuple[str, ...] = (),
    log_sampling_vars: tuple[str, ...] | None = None,
) -> LawTemplate:
    input_vars = [f"x{i + 1}" for i in range(len(physical_vars))]
    bounds = {var: b for var, b in zip(input_vars, bounds_list)}
    computed_log_vars = (
        tuple(
            var
            for var, (lo, hi) in bounds.items()
            if lo > 0.0 and (hi / lo) >= 10.0
        )
        if log_sampling_vars is None
        else log_sampling_vars
    )
    return LawTemplate(
        template_id=f"{domain}__{difficulty}_{version}",
        domain=domain,
        difficulty=difficulty,
        version=version,
        input_vars=input_vars,
        physical_vars=list(physical_vars),
        bounds=bounds,
        canonical_params=dict(canonical_params),
        mechanism_tags=list(mechanism_tags),
        eval_fn=eval_fn,
        expr_fn=expr_fn,
        ast_whitelisted=ast_whitelisted,
        required_extra_funcs=required_extra_funcs,
        log_sampling_vars=computed_log_vars,
    )


def _build_m0_gravity() -> list[LawTemplate]:
    domain = "m0_gravity"
    pvars = ["mass1", "mass2", "distance"]
    bounds = [(1.0, 100.0), (1.0, 100.0), (0.2, 20.0)]
    c = {"c0": 6.674e-2}
    specs = [
        (
            "easy",
            "v0",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] / (x["x3"] ** 1.5),
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 / (x3 ** 1.5)",
        ),
        (
            "medium",
            "v0",
            ["power_law", "inverse_power", "multiplicative_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x2"]) ** 2) / (x["x3"] ** 1.5),
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x2) ** 2) / (x3 ** 1.5)",
        ),
        (
            "hard",
            "v0",
            ["power_law", "inverse_power", "additive_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] + x["x2"]) ** 2) / (x["x3"] ** 1.5),
            lambda p: f"{_fmt(p['c0'])} * ((x1 + x2) ** 2) / (x3 ** 1.5)",
        ),
        (
            "easy",
            "v1",
            ["power_law", "inverse_power", "unused_variable"],
            lambda x, p: p["c0"] * x["x1"] / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 / (x3 ** 2)",
        ),
        (
            "medium",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * x["x1"] / (x["x3"] ** 2.6),
            lambda p: f"{_fmt(p['c0'])} * x1 / (x3 ** 2.6)",
        ),
        (
            "hard",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.3) / (x["x3"] ** 2.6),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.3) / (x3 ** 2.6)",
        ),
        (
            "easy",
            "v2",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * ((x["x1"] ** 2) * (x["x2"] ** 2)) / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * ((x1 ** 2) * (x2 ** 2)) / (x3 ** 2)",
        ),
        (
            "medium",
            "v2",
            ["power_law", "multiplicative_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] ** 2) * (x["x2"] ** 2)) * (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * ((x1 ** 2) * (x2 ** 2)) * (x3 ** 2)",
        ),
        (
            "hard",
            "v2",
            ["power_law", "additive_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] ** 2) + (x["x2"] ** 2)) * (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * ((x1 ** 2) + (x2 ** 2)) * (x3 ** 2)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m1_coulomb_force() -> list[LawTemplate]:
    domain = "m1_coulomb_force"
    pvars = ["q1", "q2", "distance"]
    bounds = [(0.2, 5.0), (0.2, 5.0), (0.1, 10.0)]
    c = {"c0": 2.0}
    specs = [
        (
            "easy",
            "v0",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] / (x["x3"] ** 3),
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 / (x3 ** 3)",
        ),
        (
            "medium",
            "v0",
            ["power_law", "inverse_power", "additive_coupling"],
            lambda x, p: p["c0"] * (x["x1"] * x["x2"]) * (x["x1"] + x["x2"]) / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * (x1 * x2) * (x1 + x2) / (x3 ** 2)",
        ),
        (
            "hard",
            "v0",
            ["power_law", "inverse_power", "additive_coupling", "transcendental_exponent"],
            lambda x, p: p["c0"] * (x["x1"] * x["x2"]) * (x["x1"] + x["x2"]) / (x["x3"] ** _E),
            lambda p: f"{_fmt(p['c0'])} * (x1 * x2) * (x1 + x2) / (x3 ** exp(1))",
        ),
        (
            "easy",
            "v1",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x2"]) ** 3) / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x2) ** 3) / (x3 ** 2)",
        ),
        (
            "medium",
            "v1",
            ["power_law", "inverse_power", "additive_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] + x["x2"]) ** 3) / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * ((x1 + x2) ** 3) / (x3 ** 2)",
        ),
        (
            "hard",
            "v1",
            ["power_law", "inverse_power", "additive_coupling"],
            lambda x, p: p["c0"] * (x["x2"] ** 2) * ((x["x1"] + x["x2"]) ** 3) / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * (x2 ** 2) * ((x1 + x2) ** 3) / (x3 ** 2)",
        ),
        (
            "easy",
            "v2",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * (x["x1"] ** 3) * x["x2"] / (x["x3"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 3) * x2 / (x3 ** 2)",
        ),
        (
            "medium",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 3) * (x["x2"] ** 2) / (x["x3"] ** 2.5),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 3) * (x2 ** 2) / (x3 ** 2.5)",
        ),
        (
            "hard",
            "v2",
            ["power_law", "inverse_power", "transcendental_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 3) * (x["x2"] ** 2) / (x["x3"] ** _E),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 3) * (x2 ** 2) / (x3 ** exp(1))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m2_magnetic_force() -> list[LawTemplate]:
    domain = "m2_magnetic_force"
    pvars = ["current1", "current2", "distance"]
    bounds = [(0.2, 5.0), (0.2, 5.0), (0.1, 10.0)]
    c = {"c0": 0.478}
    specs = [
        (
            "easy",
            "v0",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] / (x["x3"] ** 3),
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 / (x3 ** 3)",
        ),
        (
            "medium",
            "v0",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x2"]) ** 1.5) / (x["x3"] ** 3),
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x2) ** 1.5) / (x3 ** 3)",
        ),
        (
            "hard",
            "v0",
            ["power_law", "inverse_power", "additive_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] + x["x2"]) ** 1.5) / (x["x3"] ** 3),
            lambda p: f"{_fmt(p['c0'])} * ((x1 + x2) ** 1.5) / (x3 ** 3)",
        ),
        (
            "easy",
            "v1",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x2"]) ** 2) / x["x3"],
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x2) ** 2) / x3",
        ),
        (
            "medium",
            "v1",
            ["power_law", "multiplicative_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x2"]) ** 2) * x["x3"],
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x2) ** 2) * x3",
        ),
        (
            "hard",
            "v1",
            ["power_law", "difference_coupling"],
            lambda x, p: p["c0"] * ((x["x1"] - x["x2"]) ** 2) * x["x3"],
            lambda p: f"{_fmt(p['c0'])} * ((x1 - x2) ** 2) * x3",
        ),
        (
            "easy",
            "v2",
            ["power_law", "inverse_power", "unused_variable"],
            lambda x, p: p["c0"] * x["x2"] / x["x3"],
            lambda p: f"{_fmt(p['c0'])} * x2 / x3",
        ),
        (
            "medium",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * x["x2"] / (x["x3"] ** 3.8),
            lambda p: f"{_fmt(p['c0'])} * x2 / (x3 ** 3.8)",
        ),
        (
            "hard",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * (x["x2"] ** 0.9) / (x["x3"] ** 3.8),
            lambda p: f"{_fmt(p['c0'])} * (x2 ** 0.9) / (x3 ** 3.8)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m3_fourier_law() -> list[LawTemplate]:
    domain = "m3_fourier_law"
    pvars = ["k", "A", "delta_T", "d"]
    bounds = [(0.2, 5.0), (0.1, 2.0), (1.0, 25.0), (0.2, 2.0)]
    c = {"c0": 1.0}
    specs = [
        (
            "easy",
            "v0",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] * x["x3"] / (x["x4"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 * x3 / (x4 ** 2)",
        ),
        (
            "medium",
            "v0",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x2"] ** 0.5) * x["x3"] / (x["x4"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * (x2 ** 0.5) * x3 / (x4 ** 2)",
        ),
        (
            "hard",
            "v0",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x2"] ** 0.5) * (x["x3"] ** 1.3) / (x["x4"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * (x2 ** 0.5) * (x3 ** 1.3) / (x4 ** 2)",
        ),
        (
            "easy",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x2"] ** 0.5) * x["x3"] / x["x4"],
            lambda p: f"{_fmt(p['c0'])} * x1 * (x2 ** 0.5) * x3 / x4",
        ),
        (
            "medium",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x2"] ** 0.5) * (x["x3"] ** 2.7) / x["x4"],
            lambda p: f"{_fmt(p['c0'])} * x1 * (x2 ** 0.5) * (x3 ** 2.7) / x4",
        ),
        (
            "hard",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x2"] ** 0.5) * (x["x3"] ** 2.7) / (x["x4"] ** (3 / 7)),
            lambda p: f"{_fmt(p['c0'])} * x1 * (x2 ** 0.5) * (x3 ** 2.7) / (x4 ** (3 / 7))",
        ),
        (
            "easy",
            "v2",
            ["power_law", "inverse_power"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] * (x["x3"] ** 2) / x["x4"],
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 * (x3 ** 2) / x4",
        ),
        (
            "medium",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (x["x3"] ** 2) / (x["x4"] * (x["x2"] ** 3.4)),
            lambda p: f"{_fmt(p['c0'])} * x1 * (x3 ** 2) / (x4 * (x2 ** 3.4))",
        ),
        (
            "hard",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent", "radical"],
            lambda x, p: p["c0"] * x["x1"] * (x["x3"] ** 2) / (math.sqrt(x["x4"]) * (x["x2"] ** 3.4)),
            lambda p: f"{_fmt(p['c0'])} * x1 * (x3 ** 2) / (sqrt(x4) * (x2 ** 3.4))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m4_snell_law() -> list[LawTemplate]:
    """Catalog Snell's Law templates (flagged ast_whitelisted=False; require asin/acos/atan)."""
    domain = "m4_snell_law"
    pvars = ["n1", "n2", "angle1"]
    # Restricted domain bounds where arguments to acos/asin stay in [-1, 1] for v0/v1,
    # and angle1 away from 90 deg for tan in v2.
    deg_to_rad = math.pi / 180.0
    rad_to_deg = 180.0 / math.pi
    c = {"c0": 1.0}
    specs = [
        (
            "easy",
            "v0",
            [(1.0, 1.2), (1.3, 1.6), (10.0, 45.0)],
            ("acos",),
            lambda x, p: p["c0"] * rad_to_deg * math.acos(x["x1"] * math.sin(x["x3"] * deg_to_rad) / x["x2"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * acos(x1 * sin(x3 * {_fmt(deg_to_rad)}) / x2)",
        ),
        (
            "medium",
            "v0",
            [(1.0, 1.15), (1.35, 1.6), (35.0, 75.0)],
            ("acos",),
            lambda x, p: p["c0"] * rad_to_deg * math.acos(x["x1"] * math.cos(x["x3"] * deg_to_rad) / x["x2"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * acos(x1 * cos(x3 * {_fmt(deg_to_rad)}) / x2)",
        ),
        (
            "hard",
            "v0",
            [(1.0, 1.15), (1.45, 1.7), (45.0, 75.0)],
            ("acos",),
            lambda x, p: p["c0"] * rad_to_deg * math.acos((x["x1"] ** 2) * math.cos(x["x3"] * deg_to_rad) / x["x2"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * acos((x1 ** 2) * cos(x3 * {_fmt(deg_to_rad)}) / x2)",
        ),
        (
            "easy",
            "v1",
            [(1.35, 1.6), (1.0, 1.2), (10.0, 45.0)],
            ("asin",),
            lambda x, p: p["c0"] * rad_to_deg * math.asin(x["x2"] * math.sin(x["x3"] * deg_to_rad) / x["x1"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * asin(x2 * sin(x3 * {_fmt(deg_to_rad)}) / x1)",
        ),
        (
            "medium",
            "v1",
            [(1.35, 1.6), (1.0, 1.2), (10.0, 45.0)],
            ("acos",),
            lambda x, p: p["c0"] * rad_to_deg * math.acos(x["x2"] * math.sin(x["x3"] * deg_to_rad) / x["x1"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * acos(x2 * sin(x3 * {_fmt(deg_to_rad)}) / x1)",
        ),
        (
            "hard",
            "v1",
            [(1.25, 1.6), (1.0, 1.2), (10.0, 45.0)],
            ("acos",),
            lambda x, p: p["c0"] * rad_to_deg * math.acos(x["x2"] * math.sin(x["x3"] * deg_to_rad) / (x["x1"] ** 2.5)),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * acos(x2 * sin(x3 * {_fmt(deg_to_rad)}) / (x1 ** 2.5))",
        ),
        (
            "easy",
            "v2",
            [(1.0, 1.5), (1.0, 1.5), (10.0, 70.0)],
            ("atan",),
            lambda x, p: p["c0"] * rad_to_deg * math.atan(x["x1"] * math.sin(x["x3"] * deg_to_rad) / x["x2"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * atan(x1 * sin(x3 * {_fmt(deg_to_rad)}) / x2)",
        ),
        (
            "medium",
            "v2",
            [(1.0, 1.5), (1.0, 1.5), (10.0, 70.0)],
            ("atan",),
            lambda x, p: p["c0"] * rad_to_deg * math.atan(x["x1"] * math.tan(x["x3"] * deg_to_rad) / x["x2"]),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * atan(x1 * tan(x3 * {_fmt(deg_to_rad)}) / x2)",
        ),
        (
            "hard",
            "v2",
            [(1.0, 1.5), (1.0, 1.5), (10.0, 70.0)],
            ("atan",),
            lambda x, p: p["c0"] * rad_to_deg * math.atan(((x["x1"] / x["x2"]) ** 2) * math.tan(x["x3"] * deg_to_rad)),
            lambda p: f"{_fmt(p['c0'])} * {_fmt(rad_to_deg)} * atan(((x1 / x2) ** 2) * tan(x3 * {_fmt(deg_to_rad)}))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=["trigonometric", "inverse_trigonometric"],
            eval_fn=efn,
            expr_fn=xfn,
            ast_whitelisted=False,
            required_extra_funcs=extra,
        )
        for d, v, bounds, extra, efn, xfn in specs
    ]


def _build_m5_radioactive_decay() -> list[LawTemplate]:
    domain = "m5_radioactive_decay"
    pvars = ["N0", "lambda_constant", "t"]
    bounds = [(1.0, 100.0), (0.05, 0.5), (0.1, 12.0)]
    c = {"c0": 1.0, "c1": 1.0}
    specs = [
        (
            "easy",
            "v0",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * math.exp(-p["c1"] * x["x2"] * (x["x3"] ** 1.5)),
            lambda p: f"{_fmt(p['c0'])} * x1 * exp(-{_fmt(p['c1'])} * x2 * (x3 ** 1.5))",
        ),
        (
            "medium",
            "v0",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.2) * math.exp(-p["c1"] * x["x2"] * (x["x3"] ** 1.5)),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.2) * exp(-{_fmt(p['c1'])} * x2 * (x3 ** 1.5))",
        ),
        (
            "hard",
            "v0",
            ["exponential_decay", "transcendental_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.2) * math.exp(-p["c1"] * (x["x2"] ** _E) * (x["x3"] ** 1.5)),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.2) * exp(-{_fmt(p['c1'])} * (x2 ** exp(1)) * (x3 ** 1.5))",
        ),
        (
            "easy",
            "v1",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * math.exp(-p["c1"] * (x["x2"] ** 1.5) * x["x3"]),
            lambda p: f"{_fmt(p['c0'])} * x1 * exp(-{_fmt(p['c1'])} * (x2 ** 1.5) * x3)",
        ),
        (
            "medium",
            "v1",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.4) * math.exp(-p["c1"] * (x["x2"] ** 1.5) * x["x3"]),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.4) * exp(-{_fmt(p['c1'])} * (x2 ** 1.5) * x3)",
        ),
        (
            "hard",
            "v1",
            ["exponential_decay", "transcendental_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.4) * math.exp(-p["c1"] * (x["x2"] ** 1.5) * (x["x3"] ** _E)),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.4) * exp(-{_fmt(p['c1'])} * (x2 ** 1.5) * (x3 ** exp(1)))",
        ),
        (
            "easy",
            "v2",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * math.exp(-((p["c1"] * x["x2"] * x["x3"]) ** 1.5)),
            lambda p: f"{_fmt(p['c0'])} * x1 * exp(-((({_fmt(p['c1'])} * x2 * x3)) ** 1.5))",
        ),
        (
            "medium",
            "v2",
            ["exponential_decay", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.8) * math.exp(-((p["c1"] * x["x2"] * x["x3"]) ** 1.5)),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.8) * exp(-((({_fmt(p['c1'])} * x2 * x3)) ** 1.5))",
        ),
        (
            "hard",
            "v2",
            ["exponential_decay", "transcendental_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 1.8) * math.exp(-((p["c1"] * x["x2"] * x["x3"]) ** (_E + 1.5))),
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 1.8) * exp(-((({_fmt(p['c1'])} * x2 * x3)) ** (exp(1) + 1.5)))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m6_underdamped_harmonic() -> list[LawTemplate]:
    domain = "m6_underdamped_harmonic"
    pvars = ["k", "m", "b"]
    bounds = [(25.0, 500.0), (0.5, 5.0), (0.2, 4.0)]
    c = {"c0": 1.0, "c1": 1.0}
    specs = [
        (
            "easy",
            "v0",
            ["damped_radical", "difference_coupling"],
            lambda x, p: math.sqrt(p["c0"] * x["x1"] / x["x2"] - p["c1"] * x["x3"] / (2.0 * x["x2"])),
            lambda p: f"sqrt({_fmt(p['c0'])} * x1 / x2 - {_fmt(p['c1'])} * x3 / (2 * x2))",
        ),
        (
            "medium",
            "v0",
            ["damped_radical", "difference_coupling", "inverse_power"],
            lambda x, p: math.sqrt(p["c0"] * x["x1"] / x["x2"] - p["c1"] * x["x3"] / (2.0 * (x["x2"] ** 2))),
            lambda p: f"sqrt({_fmt(p['c0'])} * x1 / x2 - {_fmt(p['c1'])} * x3 / (2 * (x2 ** 2)))",
        ),
        (
            "hard",
            "v0",
            ["damped_radical", "difference_coupling", "fractional_exponent"],
            lambda x, p: (p["c0"] * x["x1"] / x["x2"] - p["c1"] * x["x3"] / (2.0 * (x["x2"] ** 2))) ** 1.5,
            lambda p: f"({_fmt(p['c0'])} * x1 / x2 - {_fmt(p['c1'])} * x3 / (2 * (x2 ** 2))) ** 1.5",
        ),
        (
            "easy",
            "v1",
            ["damped_polynomial", "difference_coupling"],
            lambda x, p: (p["c0"] * x["x1"] / x["x2"] - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 2)) ** 2,
            lambda p: f"({_fmt(p['c0'])} * x1 / x2 - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 2)) ** 2",
        ),
        (
            "medium",
            "v1",
            ["damped_polynomial", "difference_coupling", "inverse_power"],
            lambda x, p: (p["c0"] * x["x1"] / (x["x2"] ** 2) - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 2)) ** 2,
            lambda p: f"({_fmt(p['c0'])} * x1 / (x2 ** 2) - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 2)) ** 2",
        ),
        (
            "hard",
            "v1",
            ["damped_polynomial", "difference_coupling"],
            lambda x, p: (p["c0"] * x["x1"] * (x["x2"] ** 2) - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 2)) ** 2,
            lambda p: f"({_fmt(p['c0'])} * x1 * (x2 ** 2) - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 2)) ** 2",
        ),
        (
            "easy",
            "v2",
            ["rational_difference", "difference_coupling"],
            lambda x, p: p["c0"] * x["x1"] / x["x2"] - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 / x2 - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 2)",
        ),
        (
            "medium",
            "v2",
            ["rational_difference", "difference_coupling", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] / (x["x2"] ** 1.3) - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 / (x2 ** 1.3) - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 2)",
        ),
        (
            "hard",
            "v2",
            ["rational_difference", "difference_coupling", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] / (x["x2"] ** 1.3) - p["c1"] * ((x["x3"] / (2.0 * x["x2"])) ** 0.7),
            lambda p: f"{_fmt(p['c0'])} * x1 / (x2 ** 1.3) - {_fmt(p['c1'])} * ((x3 / (2 * x2)) ** 0.7)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m7_malus_law() -> list[LawTemplate]:
    domain = "m7_malus_law"
    pvars = ["I_0", "theta"]
    bounds_v0 = [(10.0, 200.0), (0.1, 3.0)]
    bounds_v12 = [(10.0, 200.0), (0.05, 1.25)]
    specs = [
        (
            "easy",
            "v0",
            bounds_v0,
            {"c0": 1.0},
            ["trigonometric", "additive_coupling"],
            lambda x, p: p["c0"] * x["x1"] * ((math.sin(x["x2"]) + math.cos(x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * ((sin(x2) + cos(x2)) ** 2)",
        ),
        (
            "medium",
            "v0",
            bounds_v0,
            {"c0": 1.0, "c1": 2.0},
            ["trigonometric", "additive_coupling"],
            lambda x, p: p["c0"] * x["x1"] * ((p["c1"] * math.sin(x["x2"]) + math.cos(x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * (({_fmt(p['c1'])} * sin(x2) + cos(x2)) ** 2)",
        ),
        (
            "hard",
            "v0",
            bounds_v0,
            {"c0": 1.0, "c1": 2.0, "c2": 1.5},
            ["trigonometric", "additive_coupling"],
            lambda x, p: p["c0"] * x["x1"] * ((p["c1"] * math.sin(x["x2"]) + p["c2"] * math.cos(x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * (({_fmt(p['c1'])} * sin(x2) + {_fmt(p['c2'])} * cos(x2)) ** 2)",
        ),
        (
            "easy",
            "v1",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio"],
            lambda x, p: p["c0"] * x["x1"] * ((math.sin(x["x2"]) / math.cos(x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * ((sin(x2) / cos(x2)) ** 2)",
        ),
        (
            "medium",
            "v1",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio"],
            lambda x, p: p["c0"] * x["x1"] * (math.sin(x["x2"]) ** 2) / (math.cos(x["x2"]) ** 3),
            lambda p: f"{_fmt(p['c0'])} * x1 * (sin(x2) ** 2) / (cos(x2) ** 3)",
        ),
        (
            "hard",
            "v1",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (((math.sin(x["x2"]) ** 2) / (math.cos(x["x2"]) ** 3)) ** _E),
            lambda p: f"{_fmt(p['c0'])} * x1 * (((sin(x2) ** 2) / (cos(x2) ** 3)) ** exp(1))",
        ),
        (
            "easy",
            "v2",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio"],
            lambda x, p: p["c0"] * x["x1"] * ((math.cos(x["x2"]) / math.sin(x["x2"])) ** 2),
            lambda p: f"{_fmt(p['c0'])} * x1 * ((cos(x2) / sin(x2)) ** 2)",
        ),
        (
            "medium",
            "v2",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x1"] * ((math.cos(x["x2"]) / math.sin(x["x2"])) ** _E),
            lambda p: f"{_fmt(p['c0'])} * x1 * ((cos(x2) / sin(x2)) ** exp(1))",
        ),
        (
            "hard",
            "v2",
            bounds_v12,
            {"c0": 1.0},
            ["trigonometric", "trig_ratio", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x1"] * (((math.sin(x["x2"]) ** 2) / math.cos(x["x2"])) ** _E),
            lambda p: f"{_fmt(p['c0'])} * x1 * (((sin(x2) ** 2) / cos(x2)) ** exp(1))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=b,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, b, c, tags, efn, xfn in specs
    ]


def _build_m8_sound_speed() -> list[LawTemplate]:
    domain = "m8_sound_speed"
    pvars = ["gamma", "T", "M"]
    bounds = [(1.3, 1.7), (10.0, 500.0), (0.01, 0.2)]
    c = {"c0": 351.6}
    specs = [
        (
            "easy",
            "v0",
            ["radical", "inverse_power"],
            bounds,
            c,
            lambda x, p: math.sqrt(x["x1"] * p["c0"] * (x["x2"] ** 2) / x["x3"]),
            lambda p: f"sqrt(x1 * {_fmt(p['c0'])} * (x2 ** 2) / x3)",
        ),
        (
            "medium",
            "v0",
            ["radical", "inverse_power", "fractional_exponent"],
            bounds,
            c,
            lambda x, p: math.sqrt(x["x1"] * p["c0"] * (x["x2"] ** 2) / (x["x3"] ** 1.5)),
            lambda p: f"sqrt(x1 * {_fmt(p['c0'])} * (x2 ** 2) / (x3 ** 1.5))",
        ),
        (
            "hard",
            "v0",
            ["radical", "exponential_coupling", "inverse_power"],
            bounds,
            c,
            lambda x, p: math.sqrt(math.exp(x["x1"]) * p["c0"] * (x["x2"] ** 2) / (x["x3"] ** 1.5)),
            lambda p: f"sqrt(exp(x1) * {_fmt(p['c0'])} * (x2 ** 2) / (x3 ** 1.5))",
        ),
        (
            "easy",
            "v1",
            ["power_law", "inverse_power"],
            bounds,
            c,
            lambda x, p: x["x1"] * p["c0"] * x["x2"] / x["x3"],
            lambda p: f"x1 * {_fmt(p['c0'])} * x2 / x3",
        ),
        (
            "medium",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent"],
            bounds,
            c,
            lambda x, p: x["x1"] * x["x2"] * p["c0"] / (x["x3"] ** (1 / 3)),
            lambda p: f"x1 * x2 * {_fmt(p['c0'])} / (x3 ** (1 / 3))",
        ),
        (
            "hard",
            "v1",
            ["logarithmic_coupling", "inverse_power", "fractional_exponent"],
            bounds,
            c,
            lambda x, p: math.log(x["x1"]) * x["x2"] * p["c0"] / (x["x3"] ** (1 / 3)),
            lambda p: f"log(x1) * x2 * {_fmt(p['c0'])} / (x3 ** (1 / 3))",
        ),
        (
            "easy",
            "v2",
            ["radical", "inverse_power", "unused_variable"],
            bounds,
            c,
            lambda x, p: math.sqrt(p["c0"] * x["x2"] / x["x3"]),
            lambda p: f"sqrt({_fmt(p['c0'])} * x2 / x3)",
        ),
        (
            "medium",
            "v2",
            ["radical", "fractional_exponent", "unused_variable"],
            bounds,
            c,
            lambda x, p: math.sqrt(p["c0"] * x["x2"] * (x["x3"] ** 1.5)),
            lambda p: f"sqrt({_fmt(p['c0'])} * x2 * (x3 ** 1.5))",
        ),
        (
            "hard",
            "v2",
            ["inverse_power", "fractional_exponent", "unused_variable"],
            [(1.3, 1.7), (1.0, 20.0), (0.05, 0.4)],
            {"c0": 1.0},
            lambda x, p: (p["c0"] * x["x2"] * (x["x3"] ** 1.5)) ** -2.8,
            lambda p: f"({_fmt(p['c0'])} * x2 * (x3 ** 1.5)) ** -2.8",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=b,
            canonical_params=cp,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, b, cp, efn, xfn in specs
    ]


def _build_m9_hooke_law() -> list[LawTemplate]:
    domain = "m9_hooke_law"
    pvars = ["x"]
    bounds = [(0.02, 2.0)]
    c1 = {"c0": 231.141}
    c2 = {"c0": 231.141, "c1": 1241.9012}
    c3 = {"c0": 231.141, "c1": 1241.9012, "c2": 12.578}
    specs = [
        (
            "easy",
            "v0",
            c1,
            ["power_law"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 2),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 2)",
        ),
        (
            "medium",
            "v0",
            c2,
            ["multi_term_polynomial"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 2) + p["c1"] * x["x1"],
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 2) + {_fmt(p['c1'])} * x1",
        ),
        (
            "hard",
            "v0",
            c3,
            ["multi_term_polynomial", "inverse_sqrt_singularity"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 2) + p["c1"] * x["x1"] + p["c2"] / math.sqrt(x["x1"]),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 2) + {_fmt(p['c1'])} * x1 + {_fmt(p['c2'])} / sqrt(x1)",
        ),
        (
            "easy",
            "v1",
            c1,
            ["power_law", "fractional_exponent"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 0.5),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 0.5)",
        ),
        (
            "medium",
            "v1",
            c2,
            ["multi_term_polynomial", "fractional_exponent"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 0.5) + p["c1"] * (x["x1"] ** 3),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 0.5) + {_fmt(p['c1'])} * (x1 ** 3)",
        ),
        (
            "hard",
            "v1",
            c3,
            ["multi_term_polynomial", "inverse_fractional_power"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 0.5) + p["c1"] * (x["x1"] ** 3) + p["c2"] / (x["x1"] ** 0.3),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 0.5) + {_fmt(p['c1'])} * (x1 ** 3) + {_fmt(p['c2'])} / (x1 ** 0.3)",
        ),
        (
            "easy",
            "v2",
            c1,
            ["power_law", "fractional_exponent"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 3.4),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 3.4)",
        ),
        (
            "medium",
            "v2",
            c2,
            ["multi_term_polynomial", "fractional_exponent"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 3.4) + p["c1"] * (x["x1"] ** 0.5),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 3.4) + {_fmt(p['c1'])} * (x1 ** 0.5)",
        ),
        (
            "hard",
            "v2",
            c3,
            ["multi_term_polynomial", "inverse_fractional_power"],
            lambda x, p: 2.0 * p["c0"] * (x["x1"] ** 3.4) + p["c1"] * (x["x1"] ** 0.5) + p["c2"] / (x["x1"] ** (10 / 3)),
            lambda p: f"2 * {_fmt(p['c0'])} * (x1 ** 3.4) + {_fmt(p['c1'])} * (x1 ** 0.5) + {_fmt(p['c2'])} / (x1 ** (10 / 3))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, c, tags, efn, xfn in specs
    ]


def _build_m10_be_distribution() -> list[LawTemplate]:
    domain = "m10_be_distribution"
    pvars = ["omega", "T"]
    bounds_wide = [(0.4, 8.0), (0.5, 10.0)]
    bounds_hard_v2 = [(1.0, 4.0), (1.5, 5.0)]
    specs = [
        (
            "easy",
            "v0",
            bounds_wide,
            {"c0": 1.2},
            ["exponential_rational", "fermi_dirac"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * x["x1"] / x["x2"]) + 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * x1 / x2) + 1)",
        ),
        (
            "medium",
            "v0",
            bounds_wide,
            {"c0": 0.6},
            ["exponential_rational", "fermi_dirac", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * (x["x1"] ** 1.5) / x["x2"]) + 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * (x1 ** 1.5) / x2) + 1)",
        ),
        (
            "hard",
            "v0",
            bounds_wide,
            {"c0": 1.2},
            ["exponential_rational", "fermi_dirac", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * (x["x1"] ** 1.5) / (x["x2"] ** 2)) + 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * (x1 ** 1.5) / (x2 ** 2)) + 1)",
        ),
        (
            "easy",
            "v1",
            bounds_wide,
            {"c0": 1.2},
            ["exponential_rational", "bose_einstein", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * (x["x1"] ** 0.5) / x["x2"]) - 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * (x1 ** 0.5) / x2) - 1)",
        ),
        (
            "medium",
            "v1",
            bounds_wide,
            {"c0": 0.25},
            ["exponential_rational", "bose_einstein", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * (x["x1"] ** 0.5) * x["x2"]) - 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * (x1 ** 0.5) * x2) - 1)",
        ),
        (
            "hard",
            "v1",
            bounds_wide,
            {"c0": 0.08},
            ["exponential_rational", "bose_einstein", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * ((x["x1"] ** 0.5) * (x["x2"] ** 2.3))) - 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * ((x1 ** 0.5) * (x2 ** 2.3))) - 1)",
        ),
        (
            "easy",
            "v2",
            bounds_wide,
            {"c0": 3.5},
            ["exponential_rational", "bose_einstein"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * x["x1"] / (x["x2"] ** 3)) - 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * x1 / (x2 ** 3)) - 1)",
        ),
        (
            "medium",
            "v2",
            bounds_wide,
            {"c0": 2.0},
            ["exponential_rational", "bose_einstein", "fractional_exponent"],
            lambda x, p: 1.0 / (math.exp(p["c0"] * (x["x1"] ** 1.5) / (x["x2"] ** 3)) - 1.0),
            lambda p: f"1 / (exp({_fmt(p['c0'])} * (x1 ** 1.5) / (x2 ** 3)) - 1)",
        ),
        (
            "hard",
            "v2",
            bounds_hard_v2,
            {"c0": 0.01},
            ["logarithmic_rational", "fractional_exponent"],
            lambda x, p: 1.0 / (-math.log(p["c0"] * (x["x1"] ** 1.5) / (x["x2"] ** 3)) - 1.0),
            lambda p: f"1 / (-log({_fmt(p['c0'])} * (x1 ** 1.5) / (x2 ** 3)) - 1)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=b,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, b, c, tags, efn, xfn in specs
    ]


def _build_m11_heat_transfer() -> list[LawTemplate]:
    domain = "m11_heat_transfer"
    pvars = ["m", "c", "delta_T"]
    bounds = [(0.1, 10.0), (0.5, 10.0), (0.2, 10.0)]
    c = {"c0": 1.0}
    specs = [
        (
            "easy",
            "v0",
            ["power_law", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x1"] * x["x2"] * (x["x3"] ** 2.5),
            lambda p: f"{_fmt(p['c0'])} * x1 * x2 * (x3 ** 2.5)",
        ),
        (
            "medium",
            "v0",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x2"] / (x["x1"] * (x["x3"] ** 2.5)),
            lambda p: f"{_fmt(p['c0'])} * x2 / (x1 * (x3 ** 2.5))",
        ),
        (
            "hard",
            "v0",
            ["power_law", "inverse_power", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x2"] / ((x["x1"] ** (_E + 1.0)) * (x["x3"] ** 2.5)),
            lambda p: f"{_fmt(p['c0'])} * x2 / ((x1 ** (exp(1) + 1)) * (x3 ** 2.5))",
        ),
        (
            "easy",
            "v1",
            ["power_law", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x1"] ** 2.5) * x["x2"] * x["x3"],
            lambda p: f"{_fmt(p['c0'])} * (x1 ** 2.5) * x2 * x3",
        ),
        (
            "medium",
            "v1",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x2"] / ((x["x1"] ** 2.5) * x["x3"]),
            lambda p: f"{_fmt(p['c0'])} * x2 / ((x1 ** 2.5) * x3)",
        ),
        (
            "hard",
            "v1",
            ["power_law", "inverse_power", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x2"] / ((x["x1"] ** 2.5) * (x["x3"] ** (_E + 1.0))),
            lambda p: f"{_fmt(p['c0'])} * x2 / ((x1 ** 2.5) * (x3 ** (exp(1) + 1)))",
        ),
        (
            "easy",
            "v2",
            ["power_law", "fractional_exponent"],
            lambda x, p: p["c0"] * ((x["x1"] * x["x3"]) ** 2.5) * x["x2"],
            lambda p: f"{_fmt(p['c0'])} * ((x1 * x3) ** 2.5) * x2",
        ),
        (
            "medium",
            "v2",
            ["power_law", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x2"] / ((x["x1"] ** 2.5) * (x["x3"] ** 2.5)),
            lambda p: f"{_fmt(p['c0'])} * x2 / ((x1 ** 2.5) * (x3 ** 2.5))",
        ),
        (
            "hard",
            "v2",
            ["power_law", "inverse_power", "transcendental_exponent"],
            lambda x, p: p["c0"] * x["x2"] / ((x["x1"] * x["x3"]) ** (_E + 1.0)),
            lambda p: f"{_fmt(p['c0'])} * x2 / ((x1 * x3) ** (exp(1) + 1))",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, tags, efn, xfn in specs
    ]


def _build_m12_fluid_drag() -> list[LawTemplate]:
    """Build coupled Stokes + quadratic fluid drag templates (4 train laws)."""
    domain = "m12_fluid_drag"
    c = {"c0": 2.0, "c1": 0.2}
    pvars_v0 = ["rho", "v", "mu"]
    bounds_v0 = [(0.2, 5.0), (0.2, 20.0), (0.1, 10.0)]
    pvars_v1 = ["rho", "v", "mu", "L"]
    bounds_v1 = [(0.2, 5.0), (0.2, 20.0), (0.1, 10.0), (0.5, 10.0)]
    specs = [
        (
            "easy",
            "v0",
            pvars_v0,
            bounds_v0,
            ["fluid_drag", "additive_coupling", "power_law"],
            lambda x, p: p["c0"] * x["x3"] * x["x2"] + p["c1"] * x["x1"] * (x["x2"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x3 * x2 + {_fmt(p['c1'])} * x1 * (x2 ** 2)",
        ),
        (
            "medium",
            "v0",
            pvars_v0,
            bounds_v0,
            ["fluid_drag", "additive_coupling", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x3"] * x["x2"] + p["c1"] * (x["x1"] ** 0.8) * (x["x2"] ** 2.2),
            lambda p: f"{_fmt(p['c0'])} * x3 * x2 + {_fmt(p['c1'])} * (x1 ** 0.8) * (x2 ** 2.2)",
        ),
        (
            "easy",
            "v1",
            pvars_v1,
            bounds_v1,
            ["fluid_drag", "additive_coupling", "power_law", "unused_variable"],
            lambda x, p: p["c0"] * x["x3"] * x["x2"] + p["c1"] * x["x1"] * (x["x2"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x3 * x2 + {_fmt(p['c1'])} * x1 * (x2 ** 2)",
        ),
        (
            "medium",
            "v1",
            pvars_v1,
            bounds_v1,
            ["fluid_drag", "additive_coupling", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * x["x4"] * x["x2"] + p["c1"] * x["x1"] * (x["x2"] ** 1.8),
            lambda p: f"{_fmt(p['c0'])} * x4 * x2 + {_fmt(p['c1'])} * x1 * (x2 ** 1.8)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pv,
            bounds_list=b,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, pv, b, tags, efn, xfn in specs
    ]


def _build_m13_screened_force() -> list[LawTemplate]:
    """Build Yukawa / screened force templates (4 train laws)."""
    domain = "m13_screened_force"
    c = {"c0": 5.0, "c1": 0.4}
    pvars_v0 = ["r", "q"]
    bounds_v0 = [(0.2, 5.0), (0.5, 10.0)]
    pvars_v1 = ["r", "q", "T_env"]
    bounds_v1 = [(0.2, 5.0), (0.5, 10.0), (0.5, 10.0)]
    specs = [
        (
            "easy",
            "v0",
            pvars_v0,
            bounds_v0,
            ["screened_exponential", "inverse_power", "exponential_decay"],
            lambda x, p: p["c0"] * x["x2"] * math.exp(-p["c1"] * x["x1"]) / (x["x1"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x2 * exp(-{_fmt(p['c1'])} * x1) / (x1 ** 2)",
        ),
        (
            "medium",
            "v0",
            pvars_v0,
            bounds_v0,
            ["screened_exponential", "inverse_power", "fractional_exponent"],
            lambda x, p: p["c0"] * (x["x2"] ** 1.5) * math.exp(-p["c1"] * x["x1"]) / (x["x1"] ** 1.5),
            lambda p: f"{_fmt(p['c0'])} * (x2 ** 1.5) * exp(-{_fmt(p['c1'])} * x1) / (x1 ** 1.5)",
        ),
        (
            "easy",
            "v1",
            pvars_v1,
            bounds_v1,
            ["screened_exponential", "inverse_power", "unused_variable"],
            lambda x, p: p["c0"] * x["x2"] * math.exp(-p["c1"] * x["x1"]) / x["x1"],
            lambda p: f"{_fmt(p['c0'])} * x2 * exp(-{_fmt(p['c1'])} * x1) / x1",
        ),
        (
            "medium",
            "v1",
            pvars_v1,
            bounds_v1,
            ["screened_exponential", "inverse_power", "fractional_exponent", "unused_variable"],
            lambda x, p: p["c0"] * x["x3"] * math.exp(-p["c1"] * (x["x1"] ** 0.8)) / (x["x1"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x3 * exp(-{_fmt(p['c1'])} * (x1 ** 0.8)) / (x1 ** 2)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pv,
            bounds_list=b,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, pv, b, tags, efn, xfn in specs
    ]


def _build_m14_screened_drag() -> list[LawTemplate]:
    """Build held-out compositional screened-force + drag templates (3 laws)."""
    domain = "m14_screened_drag"
    pvars = ["r", "v", "m_probe"]
    bounds = [(0.2, 5.0), (0.2, 20.0), (0.5, 10.0)]
    specs = [
        (
            "easy",
            "v0",
            {"c0": 5.0, "c1": 0.4, "c2": 0.2},
            ["screened_exponential", "inverse_power", "additive_coupling", "power_law", "unused_variable"],
            lambda x, p: p["c0"] * math.exp(-p["c1"] * x["x1"]) / x["x1"] + p["c2"] * (x["x2"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * exp(-{_fmt(p['c1'])} * x1) / x1 + {_fmt(p['c2'])} * (x2 ** 2)",
        ),
        (
            "medium",
            "v0",
            {"c0": 2.0, "c1": 0.4, "c2": 0.5},
            ["screened_exponential", "inverse_power", "additive_coupling", "fractional_exponent"],
            lambda x, p: p["c0"] * x["x3"] * math.exp(-p["c1"] * x["x1"]) / (x["x1"] ** 2) + p["c2"] * (x["x2"] ** 1.5),
            lambda p: f"{_fmt(p['c0'])} * x3 * exp(-{_fmt(p['c1'])} * x1) / (x1 ** 2) + {_fmt(p['c2'])} * (x2 ** 1.5)",
        ),
        (
            "hard",
            "v0",
            {"c0": 3.0, "c1": 0.4, "c2": 0.5, "c3": 0.15},
            ["screened_exponential", "inverse_power", "additive_coupling", "fractional_exponent", "fluid_drag"],
            lambda x, p: p["c0"] * x["x3"] * math.exp(-p["c1"] * x["x1"]) / (x["x1"] ** 1.5) + p["c2"] * x["x3"] * x["x2"] + p["c3"] * (x["x2"] ** 2),
            lambda p: f"{_fmt(p['c0'])} * x3 * exp(-{_fmt(p['c1'])} * x1) / (x1 ** 1.5) + {_fmt(p['c2'])} * x3 * x2 + {_fmt(p['c3'])} * (x2 ** 2)",
        ),
    ]
    return [
        _make_template(
            domain=domain,
            difficulty=d,
            version=v,
            physical_vars=pvars,
            bounds_list=bounds,
            canonical_params=c,
            mechanism_tags=tags,
            eval_fn=efn,
            expr_fn=xfn,
        )
        for d, v, c, tags, efn, xfn in specs
    ]


ALL_NEWTONBENCH_TEMPLATES: list[LawTemplate] = (
    _build_m0_gravity()
    + _build_m1_coulomb_force()
    + _build_m2_magnetic_force()
    + _build_m3_fourier_law()
    + _build_m4_snell_law()
    + _build_m5_radioactive_decay()
    + _build_m6_underdamped_harmonic()
    + _build_m7_malus_law()
    + _build_m8_sound_speed()
    + _build_m9_hooke_law()
    + _build_m10_be_distribution()
    + _build_m11_heat_transfer()
)

NEWTONBENCH_TEMPLATES: list[LawTemplate] = [
    t for t in ALL_NEWTONBENCH_TEMPLATES if t.ast_whitelisted
]

NON_WHITELISTED_TEMPLATES: list[LawTemplate] = [
    t for t in ALL_NEWTONBENCH_TEMPLATES if not t.ast_whitelisted
]

COUPLED_MECHANISM_TEMPLATES: list[LawTemplate] = (
    _build_m12_fluid_drag()
    + _build_m13_screened_force()
    + _build_m14_screened_drag()
)

ALL_TEMPLATES: list[LawTemplate] = (
    ALL_NEWTONBENCH_TEMPLATES + COUPLED_MECHANISM_TEMPLATES
)

WHITELISTED_TEMPLATES: list[LawTemplate] = [
    t for t in ALL_TEMPLATES if t.ast_whitelisted
]

TEMPLATE_REGISTRY: dict[str, LawTemplate] = {
    t.template_id: t for t in ALL_TEMPLATES
}


def get_templates(
    *,
    domains: set[str] | None = None,
    difficulties: set[str] | None = None,
    versions: set[str] | None = None,
    ast_whitelisted_only: bool = True,
    include_coupled: bool = True,
) -> list[LawTemplate]:
    """Filter law templates by domain, difficulty, version, AST whitelist, and coupled set."""
    if include_coupled:
        pool = WHITELISTED_TEMPLATES if ast_whitelisted_only else ALL_TEMPLATES
    else:
        pool = NEWTONBENCH_TEMPLATES if ast_whitelisted_only else ALL_NEWTONBENCH_TEMPLATES
    out: list[LawTemplate] = []
    for t in pool:
        if domains is not None and t.domain not in domains:
            continue
        if difficulties is not None and t.difficulty not in difficulties:
            continue
        if versions is not None and t.version not in versions:
            continue
        out.append(t)
    return out
