"""Deterministic Physical World instantiation, dataset splits, and Halo export helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import qmc

from .newtonbench_templates import HELD_OUT_DOMAINS, get_templates
from .schema import LawTemplate, PhysicalWorld, validate_ast_expr

M_IN_DEFAULT = 48
M_EXT_DEFAULT = 16
MIN_VERIF_VARIANCE = 1e-8
DEFAULT_NOISE_STD_REL = 0.04

_SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 100_000,
    "train_pilot": 200_000,
    "cal_g1": 300_000,
    "val_id": 400_000,
    "test_id": 500_000,
    "test_structural": 600_000,
}

DEFAULT_SPLIT_SIZES: dict[str, int] = {
    "train": 768,
    "train_pilot": 128,
    "cal_g1": 32,
    "val_id": 20,
    "test_id": 20,
    "test_structural": 40,
}


def _map_unit_to_bounds(
    u: np.ndarray,
    bounds: tuple[float, float],
    use_log: bool,
) -> np.ndarray:
    lo, hi = bounds
    if use_log and lo > 0.0:
        return lo * ((hi / lo) ** u)
    return lo + u * (hi - lo)


def _generate_verification_grid(
    template: LawTemplate,
    seed: int,
    m_in: int = M_IN_DEFAULT,
    m_ext: int = M_EXT_DEFAULT,
) -> tuple[list[list[float]], list[bool]]:
    """Generate `m_in` Sobol points in bounds + `m_ext` +/-20% extrapolation points."""
    dim = len(template.input_vars)

    # Power-of-2 Sobol draw avoids scipy balance warning while preserving determinism
    m_pow = max(1, math.ceil(math.log2(max(m_in, 2))))
    in_sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u_in = in_sampler.random_base2(m=m_pow)[:m_in]

    x_in = np.zeros((m_in, dim), dtype=np.float64)
    for j, var in enumerate(template.input_vars):
        use_log = var in template.log_sampling_vars
        x_in[:, j] = _map_unit_to_bounds(u_in[:, j], template.bounds[var], use_log)

    ext_pow = max(1, math.ceil(math.log2(max(m_ext, 2))))
    ext_sampler = qmc.Sobol(d=dim, scramble=True, seed=seed + 1_000_003)
    u_ext = ext_sampler.random_base2(m=ext_pow)[:m_ext]

    x_ext = np.zeros((m_ext, dim), dtype=np.float64)
    for i in range(m_ext):
        ext_axis = i % dim
        go_high = ((i // dim) % 2) == 1
        for j, var in enumerate(template.input_vars):
            lo, hi = template.bounds[var]
            use_log = var in template.log_sampling_vars
            if j == ext_axis:
                # Keep strictly outside [lo, hi] within +/-20%
                u_val = 0.05 + 0.90 * float(u_ext[i, j])
                if go_high:
                    ext_hi = hi * 1.2
                    x_ext[i, j] = hi + u_val * (ext_hi - hi)
                else:
                    ext_lo = lo * 0.8 if lo > 0.0 else lo - 0.2 * (hi - lo)
                    x_ext[i, j] = ext_lo + u_val * (lo - ext_lo)
            else:
                x_ext[i, j] = float(
                    _map_unit_to_bounds(np.array([u_ext[i, j]]), (lo, hi), use_log)[0]
                )

    x_all = np.vstack([x_in, x_ext])
    verif_x = [[float(v) for v in row] for row in x_all]
    verif_is_extrap = [False] * m_in + [True] * m_ext
    return verif_x, verif_is_extrap


def instantiate_world(
    template: LawTemplate,
    *,
    split: str,
    param_seed: int,
    world_id: str | None = None,
    noise_std_rel: float = 0.0,
    max_attempts: int = 32,
) -> PhysicalWorld:
    """Instantiate a validated `PhysicalWorld` from a `LawTemplate`."""
    if not template.ast_whitelisted:
        raise ValueError(
            f"Template {template.template_id!r} requires extra AST functions "
            f"{template.required_extra_funcs} and cannot be instantiated in AST-whitelisted splits."
        )

    for attempt in range(max_attempts):
        effective_seed = param_seed + attempt * 10_000_019
        rng = np.random.default_rng(effective_seed)
        params = template.sample_params(rng)
        expr = template.expr_fn(params)
        validate_ast_expr(expr, allowed_vars=template.input_vars)

        verif_x, verif_is_extrap = _generate_verification_grid(
            template, seed=effective_seed
        )
        verif_y: list[float] = []
        valid = True
        for row in verif_x:
            inputs = {var: val for var, val in zip(template.input_vars, row)}
            try:
                y = float(template.eval_fn(inputs, params))
            except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                valid = False
                break
            if not math.isfinite(y):
                valid = False
                break
            verif_y.append(y)

        if not valid:
            continue

        var_y = float(np.var(np.asarray(verif_y, dtype=np.float64)))
        if not math.isfinite(var_y) or var_y < MIN_VERIF_VARIANCE:
            continue

        wid = world_id or f"{split}__{template.template_id}__{param_seed}"
        return PhysicalWorld(
            world_id=wid,
            template_id=template.template_id,
            domain=template.domain,
            difficulty=template.difficulty,
            version=template.version,
            split=split,
            input_vars=list(template.input_vars),
            physical_vars=list(template.physical_vars),
            bounds=dict(template.bounds),
            ground_truth_expr=expr,
            params=params,
            mechanism_tags=list(template.mechanism_tags),
            verif_X=verif_x,
            verif_y=verif_y,
            verif_is_extrap=verif_is_extrap,
            noise_std_rel=float(noise_std_rel),
            param_seed=param_seed,
            mse_null=var_y,
        )

    raise RuntimeError(
        f"Failed to instantiate valid world for {template.template_id!r} after {max_attempts} attempts"
    )


def _sample_balanced_templates(
    templates: Sequence[LawTemplate],
    count: int,
    rng: np.random.Generator,
) -> list[LawTemplate]:
    """Cycle deterministically across a shuffled copy of `templates`."""
    if not templates:
        raise ValueError("Template pool must be non-empty")
    pool = list(templates)
    selected: list[LawTemplate] = []
    while len(selected) < count:
        order = rng.permutation(len(pool))
        for idx in order:
            selected.append(pool[int(idx)])
            if len(selected) == count:
                break
    return selected


def _build_structural_template_schedule(
    held_out_count: int,
    train_domain_hard_count: int,
    rng: np.random.Generator,
) -> list[LawTemplate]:
    """Allocate `test_structural` across the held-out domains + hard/v2 templates."""
    held_out_set = set(HELD_OUT_DOMAINS)
    all_whitelisted = get_templates(ast_whitelisted_only=True)
    train_domains = sorted({t.domain for t in all_whitelisted} - held_out_set)

    # Balance across the held-out domains (e.g., 6 per domain across 4 domains = 24)
    per_held_domain = held_out_count // len(HELD_OUT_DOMAINS)
    remainder = held_out_count % len(HELD_OUT_DOMAINS)
    schedule: list[LawTemplate] = []
    for i, dom in enumerate(HELD_OUT_DOMAINS):
        dom_templates = get_templates(domains={dom}, ast_whitelisted_only=True)
        n_dom = per_held_domain + (1 if i < remainder else 0)
        schedule.extend(_sample_balanced_templates(dom_templates, n_dom, rng))

    # Balance across hard / v2 templates from the remaining training domains that have them
    hard_or_v2 = [
        t
        for t in all_whitelisted
        if t.domain in train_domains and (t.difficulty == "hard" or t.version == "v2")
    ]
    hard_domains = sorted({t.domain for t in hard_or_v2})
    if train_domain_hard_count > 0:
        if not hard_domains:
            raise ValueError("No hard/v2 templates available in training domains")
        per_train_dom = train_domain_hard_count // len(hard_domains)
        rem_train = train_domain_hard_count % len(hard_domains)
        for i, dom in enumerate(hard_domains):
            dom_pool = [t for t in hard_or_v2 if t.domain == dom]
            n_dom = per_train_dom + (1 if i < rem_train else 0)
            schedule.extend(_sample_balanced_templates(dom_pool, n_dom, rng))

    order = rng.permutation(len(schedule))
    return [schedule[int(idx)] for idx in order]


def generate_splits(
    *,
    base_seed: int = 42,
    noise_std_rel: float = DEFAULT_NOISE_STD_REL,
    split_sizes: dict[str, int] | None = None,
) -> dict[str, list[PhysicalWorld]]:
    """Generate deterministic, leakage-free Physical World splits.

    Default split sizes:
        - `train`: 768
        - `train_pilot`: 128
        - `cal_g1`: 32
        - `val_id`: 20
        - `test_id`: 20
        - `test_structural`: 40
    """
    sizes = dict(DEFAULT_SPLIT_SIZES)
    if split_sizes is not None:
        sizes.update(split_sizes)

    held_out_set = set(HELD_OUT_DOMAINS)
    all_whitelisted = get_templates(ast_whitelisted_only=True)
    train_domains = {t.domain for t in all_whitelisted} - held_out_set

    in_dist_templates = get_templates(
        domains=train_domains,
        difficulties={"easy", "medium"},
        versions={"v0", "v1"},
        ast_whitelisted_only=True,
    )

    splits: dict[str, list[PhysicalWorld]] = {}
    for split_name in ("train", "train_pilot", "cal_g1", "val_id", "test_id"):
        count = sizes[split_name]
        offset = _SPLIT_SEED_OFFSETS[split_name]
        split_rng = np.random.default_rng(base_seed + offset)
        templates = _sample_balanced_templates(in_dist_templates, count, split_rng)
        worlds: list[PhysicalWorld] = []
        for idx, tmpl in enumerate(templates):
            p_seed = base_seed * 1_000_000 + offset + idx
            wid = f"{split_name}_{idx:04d}_{tmpl.template_id}"
            worlds.append(
                instantiate_world(
                    tmpl,
                    split=split_name,
                    param_seed=p_seed,
                    world_id=wid,
                    noise_std_rel=noise_std_rel,
                )
            )
        splits[split_name] = worlds

    # Structural Holdout (`test_structural`)
    struct_count = sizes["test_structural"]
    held_out_count = round(0.6 * struct_count)
    train_hard_count = struct_count - held_out_count
    struct_offset = _SPLIT_SEED_OFFSETS["test_structural"]
    struct_rng = np.random.default_rng(base_seed + struct_offset)
    struct_templates = _build_structural_template_schedule(
        held_out_count=held_out_count,
        train_domain_hard_count=train_hard_count,
        rng=struct_rng,
    )
    struct_worlds: list[PhysicalWorld] = []
    for idx, tmpl in enumerate(struct_templates):
        p_seed = base_seed * 1_000_000 + struct_offset + idx
        wid = f"test_structural_{idx:04d}_{tmpl.template_id}"
        struct_worlds.append(
            instantiate_world(
                tmpl,
                split="test_structural",
                param_seed=p_seed,
                world_id=wid,
                noise_std_rel=noise_std_rel,
            )
        )
    splits["test_structural"] = struct_worlds
    return splits


def save_dataset_jsonl(worlds: Sequence[PhysicalWorld], path: str | Path) -> Path:
    """Save a sequence of `PhysicalWorld` objects to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for world in worlds:
            f.write(json.dumps(world.to_dict()) + "\n")
    return out_path


def load_dataset_jsonl(path: str | Path) -> list[PhysicalWorld]:
    """Load `PhysicalWorld` objects from a JSONL file written by `save_dataset_jsonl`."""
    in_path = Path(path)
    worlds: list[PhysicalWorld] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                worlds.append(PhysicalWorld.from_dict(json.loads(stripped)))
    return worlds


def format_world_prompt(world: PhysicalWorld) -> str:
    """Build an anonymized discovery prompt without leaking domain or physical var names."""
    bounds_lines = "\n".join(
        f"- {var}: [{world.bounds[var][0]:.6g}, {world.bounds[var][1]:.6g}]"
        for var in world.input_vars
    )
    var_list = ", ".join(world.input_vars)
    return (
        "You are investigating an unknown physical system governed by a hidden "
        f"mathematical law y = f({var_list}).\n\n"
        "Allowed input variable bounds:\n"
        f"{bounds_lines}\n\n"
        "Use your available tools to gather observations within the allowed bounds, "
        "optionally fit candidate mathematical expressions to your collected data, and "
        "submit the discovered symbolic expression for y using only the input variables "
        f"({var_list}), numeric constants, and standard mathematical operators."
    )


def world_to_halo_record(world: PhysicalWorld) -> dict[str, Any]:
    """Convert a `PhysicalWorld` into a Halo-compatible dataset row."""
    return {
        "prompt": format_world_prompt(world),
        "answer": json.dumps(world.to_dict()),
        "world_id": world.world_id,
        "split": world.split,
        "domain": world.domain,
        "family": world.domain,
        "difficulty": world.difficulty,
    }


def export_halo_jsonl(worlds: Sequence[PhysicalWorld], path: str | Path) -> Path:
    """Write Halo-compatible dataset records to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for world in worlds:
            f.write(json.dumps(world_to_halo_record(world)) + "\n")
    return out_path


def worlds_to_hf_dataset(worlds: Sequence[PhysicalWorld]):
    """Convert a sequence of `PhysicalWorld` instances to a HuggingFace `Dataset`."""
    from datasets import Dataset

    records = [world_to_halo_record(w) for w in worlds]
    return Dataset.from_list(records)
