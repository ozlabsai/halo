"""G4 statistical evaluation, Cross-Replay decomposition, and replay dataset builder.

Implements the statistical protocol and CSV/JSONL schemas specified in
`docs/research/MAIN-RESULT-FIGURE.md`:
- Cluster bootstrap over `world_id` after averaging evaluation seeds per world.
- Separate inter-seed standard deviation (`skill_seed_std`).
- Paired primary causal contrasts with Holm-Bonferroni correction.
- Bit-identical Cross-Replay dataset extraction from `E1`/`E2` active episodes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from newton_rl.worlds.schema import PhysicalWorld
from newton_rl.worlds.splits import world_to_halo_record

SUMMARY_CELL_COLUMNS: tuple[str, ...] = (
    "model_arm",
    "data_source",
    "split",
    "budget",
    "n_worlds",
    "n_seeds",
    "skill_mean",
    "skill_ci95_low",
    "skill_ci95_high",
    "skill_seed_std",
    "skill_in_domain_mean",
    "skill_extrap_mean",
    "struct_recovery_rate",
    "struct_recovery_ci95_low",
    "struct_recovery_ci95_high",
    "valid_submit_rate",
    "tool_error_rate",
    "mean_completion_tokens",
    "mean_experiments_used",
    "mean_intermediate_skill_auc",
)

PAIRED_CONTRAST_COLUMNS: tuple[str, ...] = (
    "contrast_name",
    "arm_a",
    "source_a",
    "arm_b",
    "source_b",
    "split",
    "budget",
    "n_worlds",
    "diff_mean",
    "diff_ci95_low",
    "diff_ci95_high",
    "p_value_raw",
    "p_value_holm",
    "significant_05",
)

# (contrast_name, arm_a, source_a, arm_b, source_b)
PRIMARY_CONTRASTS: tuple[tuple[str, str, str, str, str], ...] = (
    # Headline active advantage
    ("headline_E1_vs_B1", "E1", "self_selected", "B1", "random"),
    ("headline_E2_vs_B1", "E2", "self_selected", "B1", "random"),
    ("headline_E2_vs_E1", "E2", "self_selected", "E1", "self_selected"),
    # Pure data acquisition
    ("acq_B1_replay_e1_vs_random", "B1", "replay_e1", "B1", "random"),
    ("acq_B1_replay_e2_vs_random", "B1", "replay_e2", "B1", "random"),
    ("acq_B0_replay_e1_vs_random", "B0", "replay_e1", "B0", "random"),
    # Pure equation induction
    ("ind_E1_vs_B1_replay_e1", "E1", "replay_e1", "B1", "replay_e1"),
    ("ind_E1_vs_B1_random", "E1", "random", "B1", "random"),
    # Tool-affordance calibration control
    ("tool_E1_self_vs_replay_e1", "E1", "self_selected", "E1", "replay_e1"),
    ("tool_E2_self_vs_replay_e2", "E2", "self_selected", "E2", "replay_e2"),
)

_SKILL_EPS = 1e-12


def _seed_from_key(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def load_episodes(path_or_paths: str | Path | Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load raw episode JSON objects from one or more JSONL files."""
    if isinstance(path_or_paths, (str, Path)):
        paths = [Path(path_or_paths)]
    else:
        paths = [Path(p) for p in path_or_paths]

    if not paths:
        raise ValueError("At least one episodes JSONL path must be provided.")

    episodes: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Episodes file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected JSON object in {path}:{line_no}, got {type(record).__name__}"
                    )
                episodes.append(record)
    return episodes


def _cluster_bootstrap_means(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample world-level values with replacement and return bootstrap mean vector."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    n = int(values.shape[0])
    if n == 0:
        raise ValueError("Cannot bootstrap an empty array.")
    if n == 1:
        return np.full(n_bootstrap, float(values[0]), dtype=np.float64)

    max_batch = max(1, 5_000_000 // n)
    if n_bootstrap <= max_batch:
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        return values[idx].mean(axis=1)

    out = np.empty(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        step = min(max_batch, n_bootstrap - pos)
        idx = rng.integers(0, n, size=(step, n))
        out[pos : pos + step] = values[idx].mean(axis=1)
        pos += step
    return out


def _bootstrap_ci95(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) from cluster bootstrap over `values`."""
    mean_val = float(np.mean(values))
    boot_means = _cluster_bootstrap_means(values, n_bootstrap=n_bootstrap, rng=rng)
    low, high = np.quantile(boot_means, [0.025, 0.975])
    # Ensure numerical consistency so point estimate lies within quantile bounds on edge cases.
    low_f = min(mean_val, float(low))
    high_f = max(mean_val, float(high))
    return mean_val, low_f, high_f


def _extract_region_skill(record: Mapping[str, Any], region: str) -> float:
    """Extract clipped R0 Predictive Skill for `in_domain` or `extrap` region."""
    direct_key = f"{region}_skill_r0"
    if direct_key in record and record[direct_key] is not None:
        return float(np.clip(float(record[direct_key]), 0.0, 1.0))

    if not record.get("valid_submission", False):
        return 0.0

    mse_key = f"verif_mse_{region}"
    mse_val = record.get(mse_key)
    null_mse = record.get("verif_null_mse")
    if mse_val is None or null_mse is None:
        return float(np.clip(float(record.get("predictive_skill_r0", 0.0)), 0.0, 1.0))

    mse_f = float(mse_val)
    null_f = float(null_mse)
    if not (math.isfinite(mse_f) and math.isfinite(null_f)) or null_f < 0.0:
        return 0.0
    nmse = mse_f / (null_f + _SKILL_EPS)
    return float(np.clip(1.0 - nmse, 0.0, 1.0))


def _extract_intermediate_auc(record: Mapping[str, Any]) -> float:
    """Compute normalized intermediate skill AUC = mean(intermediate_skills)."""
    interm = record.get("intermediate_skills")
    if isinstance(interm, Sequence) and not isinstance(interm, (str, bytes)) and len(interm) > 0:
        return float(np.mean([float(x) for x in interm]))
    if record.get("mean_intermediate_skill") is not None:
        return float(record["mean_intermediate_skill"])
    return 0.0


def _write_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], output_csv: str | Path) -> Path:
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})
    return path


def _group_world_records(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str, int], dict[str, list[Mapping[str, Any]]]]:
    """Group episode records by `(model_arm, data_source, split, budget)` then `world_id`."""
    grouped: dict[tuple[str, str, str, int], dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in episodes:
        key = (
            str(rec["model_arm"]),
            str(rec["data_source"]),
            str(rec["split"]),
            int(rec["budget"]),
        )
        grouped[key][str(rec["world_id"])].append(rec)
    return grouped


def aggregate_cells(
    episodes: Sequence[Mapping[str, Any]],
    n_bootstrap: int = 10000,
    seed: int = 42,
    output_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Aggregate episodes into `summary_cells.csv` rows using world-cluster bootstrap.

    Seeds within each `world_id` are averaged first; `world_id`s are then resampled
    with replacement `n_bootstrap` times to estimate 95% confidence intervals.
    Inter-seed standard deviation (`skill_seed_std`) is computed separately.
    """
    grouped = _group_world_records(episodes)
    rows: list[dict[str, Any]] = []

    for cell_key in sorted(grouped.keys()):
        model_arm, data_source, split, budget = cell_key
        world_map = grouped[cell_key]
        world_ids = sorted(world_map.keys())

        all_seeds: set[int] = set()
        world_skills: list[float] = []
        world_seed_stds: list[float] = []
        world_in_domain: list[float] = []
        world_extrap: list[float] = []
        world_struct: list[float] = []
        world_valid: list[float] = []
        world_tool_err: list[float] = []
        world_tokens: list[float] = []
        world_exp_used: list[float] = []
        world_auc: list[float] = []

        for wid in world_ids:
            recs = world_map[wid]
            for r in recs:
                all_seeds.add(int(r["eval_seed"]))

            skills = [float(r.get("predictive_skill_r0", 0.0)) for r in recs]
            world_skills.append(float(np.mean(skills)))
            if len(skills) >= 2:
                world_seed_stds.append(float(np.std(skills, ddof=1)))

            world_in_domain.append(float(np.mean([_extract_region_skill(r, "in_domain") for r in recs])))
            world_extrap.append(float(np.mean([_extract_region_skill(r, "extrap") for r in recs])))
            world_struct.append(
                float(np.mean([1.0 if bool(r.get("structural_recovery", False)) else 0.0 for r in recs]))
            )
            world_valid.append(
                float(np.mean([1.0 if bool(r.get("valid_submission", False)) else 0.0 for r in recs]))
            )
            world_tool_err.append(
                float(np.mean([1.0 if int(r.get("tool_errors", 0)) > 0 else 0.0 for r in recs]))
            )
            world_tokens.append(float(np.mean([float(r.get("completion_tokens", 0)) for r in recs])))
            world_exp_used.append(float(np.mean([float(r.get("experiments_used", 0)) for r in recs])))
            world_auc.append(float(np.mean([_extract_intermediate_auc(r) for r in recs])))

        skill_arr = np.asarray(world_skills, dtype=np.float64)
        struct_arr = np.asarray(world_struct, dtype=np.float64)

        skill_rng = np.random.default_rng(
            _seed_from_key(f"cell_skill:{seed}:{model_arm}:{data_source}:{split}:{budget}")
        )
        struct_rng = np.random.default_rng(
            _seed_from_key(f"cell_struct:{seed}:{model_arm}:{data_source}:{split}:{budget}")
        )

        skill_mean, skill_low, skill_high = _bootstrap_ci95(
            skill_arr, n_bootstrap=n_bootstrap, rng=skill_rng
        )
        struct_mean, struct_low, struct_high = _bootstrap_ci95(
            struct_arr, n_bootstrap=n_bootstrap, rng=struct_rng
        )

        rows.append(
            {
                "model_arm": model_arm,
                "data_source": data_source,
                "split": split,
                "budget": budget,
                "n_worlds": len(world_ids),
                "n_seeds": len(all_seeds),
                "skill_mean": skill_mean,
                "skill_ci95_low": skill_low,
                "skill_ci95_high": skill_high,
                "skill_seed_std": float(np.mean(world_seed_stds)) if world_seed_stds else 0.0,
                "skill_in_domain_mean": float(np.mean(world_in_domain)),
                "skill_extrap_mean": float(np.mean(world_extrap)),
                "struct_recovery_rate": struct_mean,
                "struct_recovery_ci95_low": struct_low,
                "struct_recovery_ci95_high": struct_high,
                "valid_submit_rate": float(np.mean(world_valid)),
                "tool_error_rate": float(np.mean(world_tool_err)),
                "mean_completion_tokens": float(np.mean(world_tokens)),
                "mean_experiments_used": float(np.mean(world_exp_used)),
                "mean_intermediate_skill_auc": float(np.mean(world_auc)),
            }
        )

    if output_csv is not None:
        _write_csv(rows, SUMMARY_CELL_COLUMNS, output_csv)
    return rows


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni multiple-comparison adjustment to `p_values`."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        scaled = (m - rank) * p_raw
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = running_max
    return adjusted


def compute_paired_contrasts(
    episodes: Sequence[Mapping[str, Any]],
    n_bootstrap: int = 10000,
    seed: int = 42,
    output_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Compute paired world-cluster contrasts with 95% CIs and Holm-Bonferroni p-values."""
    grouped = _group_world_records(episodes)

    # Precompute world-level mean skill per cell
    cell_world_skills: dict[tuple[str, str, str, int], dict[str, float]] = {}
    split_budgets: set[tuple[str, int]] = set()
    for cell_key, world_map in grouped.items():
        _, _, split, budget = cell_key
        split_budgets.add((split, budget))
        cell_world_skills[cell_key] = {
            wid: float(np.mean([float(r.get("predictive_skill_r0", 0.0)) for r in recs]))
            for wid, recs in world_map.items()
        }

    rows: list[dict[str, Any]] = []
    for split, budget in sorted(split_budgets):
        for contrast_name, arm_a, source_a, arm_b, source_b in PRIMARY_CONTRASTS:
            key_a = (arm_a, source_a, split, budget)
            key_b = (arm_b, source_b, split, budget)
            if key_a not in cell_world_skills or key_b not in cell_world_skills:
                continue
            worlds_a = cell_world_skills[key_a]
            worlds_b = cell_world_skills[key_b]
            common_worlds = sorted(set(worlds_a.keys()) & set(worlds_b.keys()))
            if not common_worlds:
                continue

            diffs = np.asarray(
                [worlds_a[wid] - worlds_b[wid] for wid in common_worlds],
                dtype=np.float64,
            )
            rng = np.random.default_rng(
                _seed_from_key(
                    f"contrast:{seed}:{contrast_name}:{split}:{budget}:{arm_a}:{source_a}:{arm_b}:{source_b}"
                )
            )
            diff_mean = float(np.mean(diffs))
            boot_diffs = _cluster_bootstrap_means(diffs, n_bootstrap=n_bootstrap, rng=rng)
            ci_low, ci_high = np.quantile(boot_diffs, [0.025, 0.975])
            ci_low_f = min(diff_mean, float(ci_low))
            ci_high_f = max(diff_mean, float(ci_high))

            if np.allclose(diffs, 0.0, atol=1e-15):
                p_raw = 1.0
            else:
                centered = boot_diffs - diff_mean
                exceed = int(np.sum(np.abs(centered) >= abs(diff_mean) - 1e-15))
                p_raw = float((exceed + 1) / (n_bootstrap + 1))

            rows.append(
                {
                    "contrast_name": contrast_name,
                    "arm_a": arm_a,
                    "source_a": source_a,
                    "arm_b": arm_b,
                    "source_b": source_b,
                    "split": split,
                    "budget": budget,
                    "n_worlds": len(common_worlds),
                    "diff_mean": diff_mean,
                    "diff_ci95_low": ci_low_f,
                    "diff_ci95_high": ci_high_f,
                    "p_value_raw": p_raw,
                    "p_value_holm": p_raw,
                    "significant_05": False,
                }
            )

    if rows:
        holm_pvals = holm_bonferroni([float(r["p_value_raw"]) for r in rows])
        for row, p_holm in zip(rows, holm_pvals):
            row["p_value_holm"] = p_holm
            row["significant_05"] = bool(p_holm < 0.05)

    if output_csv is not None:
        _write_csv(rows, PAIRED_CONTRAST_COLUMNS, output_csv)
    return rows


def _load_worlds_index(worlds_jsonl: str | Path) -> dict[str, PhysicalWorld]:
    """Load `worlds_jsonl` (raw `PhysicalWorld` rows or Halo export rows) keyed by `world_id`."""
    path = Path(worlds_jsonl)
    if not path.exists():
        raise FileNotFoundError(f"Worlds JSONL file not found: {path}")

    worlds_by_id: dict[str, PhysicalWorld] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            if "answer" in row and "world_id" in row and "ground_truth_expr" not in row:
                raw_ans = row["answer"]
                ans_dict = json.loads(raw_ans) if isinstance(raw_ans, str) else raw_ans
                world = PhysicalWorld.from_dict(ans_dict)
            else:
                world = PhysicalWorld.from_dict(row)
            worlds_by_id[world.world_id] = world
    return worlds_by_id


def build_replay_dataset(
    source_episodes_jsonl: str | Path,
    worlds_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    source_arms: Sequence[str] | None = ("E1", "E2"),
    source_data_sources: Sequence[str] | None = ("self_selected", "active"),
) -> list[dict[str, Any]]:
    """Extract exact observations collected by `E1` or `E2` at `(world_id, eval_seed, budget)`.

    Writes Halo-compatible JSONL records containing `replay_observations`, `eval_seed`,
    `budget`, `source_model_arm`, and `data_source` (`replay_e1` / `replay_e2`) alongside
    `world_to_halo_record(world)` so `B0`/`B1`/`E1`/`E2` can execute in `replay` mode
    against bit-identical `(inputs, y)` trajectories.
    """
    episodes = load_episodes(source_episodes_jsonl)
    worlds_by_id = _load_worlds_index(worlds_jsonl)

    allowed_arms = set(source_arms) if source_arms is not None else None
    allowed_sources = set(source_data_sources) if source_data_sources is not None else None

    seen_keys: set[tuple[str, str, int, int]] = set()
    records: list[dict[str, Any]] = []

    for ep in episodes:
        arm = str(ep["model_arm"])
        src = str(ep["data_source"])
        if allowed_arms is not None and arm not in allowed_arms:
            continue
        if allowed_sources is not None and src not in allowed_sources:
            continue

        world_id = str(ep["world_id"])
        eval_seed = int(ep["eval_seed"])
        budget = int(ep["budget"])

        if world_id not in worlds_by_id:
            raise KeyError(f"world_id {world_id!r} from {source_episodes_jsonl} not found in {worlds_jsonl}.")
        world = worlds_by_id[world_id]

        dedup_key = (arm, world_id, eval_seed, budget)
        if dedup_key in seen_keys:
            raise ValueError(
                f"Duplicate source episode for (model_arm={arm!r}, world_id={world_id!r}, "
                f"eval_seed={eval_seed}, budget={budget})."
            )
        seen_keys.add(dedup_key)

        raw_obs = ep.get("observations")
        if not isinstance(raw_obs, list) or len(raw_obs) < budget:
            obs_len = len(raw_obs) if isinstance(raw_obs, list) else 0
            raise ValueError(
                f"Episode ({arm}, {world_id}, seed={eval_seed}, budget={budget}) has {obs_len} "
                f"observations, fewer than required budget {budget}."
            )

        clean_obs: list[dict[str, Any]] = []
        for idx, obs in enumerate(raw_obs[:budget], start=1):
            raw_inputs = obs["inputs"]
            clean_inputs = {var: float(raw_inputs[var]) for var in world.input_vars}
            clean_obs.append(
                {
                    "k": int(obs.get("k", idx)),
                    "inputs": clean_inputs,
                    "y": float(obs["y"]),
                }
            )

        halo_rec = world_to_halo_record(world)
        halo_rec["eval_seed"] = eval_seed
        halo_rec["budget"] = budget
        halo_rec["source_model_arm"] = arm
        halo_rec["data_source"] = f"replay_{arm.lower()}"
        halo_rec["replay_observations"] = clean_obs
        records.append(halo_rec)

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return records
