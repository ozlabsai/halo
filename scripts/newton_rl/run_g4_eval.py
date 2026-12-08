#!/usr/bin/env python3
"""Gate G4 one-command evaluation runner (and Halo eval_command) for Newton-RL.

Drives `DiscoveryEpisode` across splits (`test_id`, `test_structural`), budgets
(`{2, 4, 8}`), seeds (`{101, 202, 303}`), and modes (`random`, `self_selected`,
`replay_e1`, `replay_e2`) against any OpenAI-compatible vLLM endpoint. Writes
exact 38-key `episodes.jsonl` records incrementally, optionally runs the 60-item
General-Capability Check, and optionally uploads results to HF Dataset bundle.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping, Sequence

from huggingface_hub import HfApi, get_token
import numpy as np
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_general_capability  # noqa: E402
from newton_rl.episode import DiscoveryEpisode, EpisodeMode, ObjectiveKind  # noqa: E402
from newton_rl.worlds.schema import PhysicalWorld  # noqa: E402
from newton_rl.worlds.splits import format_world_prompt  # noqa: E402

DEFAULT_BUNDLE_REPO = "guychuk/newton-rl-bundle"
DEFAULT_SPLITS = "data/splits/test_id.jsonl,data/splits/test_structural.jsonl"
DEFAULT_BUDGETS = "2,4,8"
DEFAULT_SEEDS = "101,202,303"
DEFAULT_MODES = "random,self_selected"
NUDGE_USER_MESSAGE = (
    "Please call one of the provided tools (`experiment`/`observe`, `fit`, or `submit_model`) to continue."
)

_TRANSIENT_EXC_TYPES = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
    APIError,
    OSError,
    TimeoutError,
    json.JSONDecodeError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
)


@dataclass(frozen=True)
class ModeSpec:
    """Resolved evaluation mode mapping CLI mode name to DiscoveryEpisode mode & archive data_source."""

    cli_name: str
    ep_mode: EpisodeMode
    data_source: str


@dataclass(frozen=True)
class EvalTask:
    """Single deterministic evaluation episode specification."""

    world_idx: int
    world: PhysicalWorld
    ep_mode: EpisodeMode
    data_source: str
    budget: int
    eval_seed: int
    replay_observations: list[dict[str, Any]] | None = None


def _resolve_api_key(base_url: str, explicit_key: str | None = None) -> str:
    if explicit_key:
        return explicit_key
    if "openrouter" in base_url.lower():
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable must be set when using OpenRouter."
            )
        return key
    return os.environ.get("OPENAI_API_KEY", "EMPTY")


def _parse_int_csv(raw: str, *, flag_name: str, min_value: int | None = None) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        try:
            val = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{flag_name} must be comma-separated integers, got {stripped!r}.") from exc
        if min_value is not None and val < min_value:
            raise ValueError(f"{flag_name} entries must be >= {min_value}, got {val}.")
        if val not in values:
            values.append(val)
    if not values:
        raise ValueError(f"{flag_name} must specify at least one integer.")
    return values


def _parse_modes(raw: str) -> list[ModeSpec]:
    mapping: dict[str, ModeSpec] = {
        "random": ModeSpec("random", "passive", "random"),
        "passive": ModeSpec("passive", "passive", "random"),
        "self_selected": ModeSpec("self_selected", "active", "self_selected"),
        "active": ModeSpec("active", "active", "self_selected"),
        "replay_e1": ModeSpec("replay_e1", "replay", "replay_e1"),
        "replay_e2": ModeSpec("replay_e2", "replay", "replay_e2"),
        "replay": ModeSpec("replay", "replay", "replay"),
    }
    specs: list[ModeSpec] = []
    seen_sources: set[str] = set()
    for part in raw.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in mapping:
            raise ValueError(
                f"Unsupported mode {key!r}; expected a subset of {sorted(mapping.keys())}."
            )
        spec = mapping[key]
        if spec.data_source not in seen_sources:
            seen_sources.add(spec.data_source)
            specs.append(spec)
    if not specs:
        raise ValueError("At least one evaluation mode must be specified.")
    return specs


def _world_from_row(row: Mapping[str, Any]) -> PhysicalWorld:
    if "answer" in row and "ground_truth_expr" not in row:
        raw_ans = row["answer"]
        ans_dict = json.loads(raw_ans) if isinstance(raw_ans, str) else raw_ans
        return PhysicalWorld.from_dict(ans_dict)
    return PhysicalWorld.from_dict(dict(row))


def load_worlds_from_jsonl(path: Path, *, limit_worlds: int | None = None) -> list[PhysicalWorld]:
    """Load `PhysicalWorld` rows from either raw split JSONL or Halo-exported JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    worlds: list[PhysicalWorld] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}, got {type(row).__name__}.")
            worlds.append(_world_from_row(row))
            if limit_worlds is not None and len(worlds) >= limit_worlds:
                break
    return worlds


def load_replay_index(
    replay_path: Path,
) -> tuple[dict[tuple[str, str, int, int], list[dict[str, Any]]], dict[str, PhysicalWorld]]:
    """Load `analysis.build_replay_dataset` JSONL indexed by `(data_source, world_id, eval_seed, budget)`."""
    if not replay_path.is_file():
        raise FileNotFoundError(f"Replay file not found: {replay_path}")
    index: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    worlds_by_id: dict[str, PhysicalWorld] = {}
    with replay_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {replay_path}:{line_no}.")
            world = _world_from_row(row)
            worlds_by_id[world.world_id] = world
            data_source = str(row.get("data_source") or "replay")
            eval_seed = int(row["eval_seed"])
            budget = int(row["budget"])
            obs = row["replay_observations"]
            key = (data_source, world.world_id, eval_seed, budget)
            index[key] = list(obs)
    return index, worlds_by_id


def _dump_response(resp: Any) -> dict[str, Any]:
    if isinstance(resp, dict):
        return resp
    if hasattr(resp, "model_dump"):
        dumped = resp.model_dump()
        if isinstance(dumped, dict):
            return dumped
    raise ValueError(f"Unexpected completion response type: {type(resp).__name__}")


def _call_chat_completion_with_retry(
    client: Any,
    create_kwargs: dict[str, Any],
    *,
    max_retries: int = 2,
    retry_backoff_s: float = 0.5,
) -> tuple[dict[str, Any], bool]:
    """Call `client.chat.completions.create` with up to `max_retries` transient retries per turn.

    Returns `(response_dict, reasoning_effort_still_supported)`.
    """
    working_kwargs = dict(create_kwargs)
    reasoning_supported = "reasoning_effort" in working_kwargs
    last_exc: Exception | None = None

    attempt = 0
    while attempt <= max_retries:
        try:
            resp = client.chat.completions.create(**working_kwargs)
            resp_dict = _dump_response(resp)
            choices = resp_dict.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Malformed completion response: empty or missing 'choices'.")
            first_choice = choices[0]
            if not isinstance(first_choice, Mapping) or not isinstance(first_choice.get("message"), Mapping):
                raise ValueError("Malformed completion response: missing choices[0].message.")
            return resp_dict, reasoning_supported
        except (TypeError, BadRequestError) as exc:
            err_lower = str(exc).lower()
            if "reasoning_effort" in working_kwargs and (
                isinstance(exc, TypeError) or "reasoning_effort" in err_lower
            ):
                working_kwargs.pop("reasoning_effort", None)
                reasoning_supported = False
                continue
            if isinstance(exc, BadRequestError):
                raise
            last_exc = exc
        except _TRANSIENT_EXC_TYPES as exc:
            last_exc = exc

        if attempt < max_retries and retry_backoff_s > 0.0:
            time.sleep(retry_backoff_s * (2**attempt))
        attempt += 1

    assert last_exc is not None
    raise last_exc


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, None
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON in tool arguments: {exc}"
        if not isinstance(decoded, dict):
            return None, f"Tool arguments must decode to a JSON object, got {type(decoded).__name__}."
        return decoded, None
    if raw_args is None:
        return {}, None
    return None, f"Unsupported tool arguments type: {type(raw_args).__name__}."


def run_single_episode(
    task: EvalTask,
    *,
    base_url: str,
    api_key: str,
    model: str,
    checkpoint_ref: str,
    model_arm: str,
    run_id: str,
    fit_budget: int = 3,
    max_turns: int = 12,
    objective: ObjectiveKind = "r0",
    temperature: float = 0.7,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    max_retries: int = 2,
    retry_backoff_s: float = 0.5,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Execute one `DiscoveryEpisode` and return the exact 38-key archive record."""
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
    use_reasoning_effort = reasoning_effort != "none"

    ep = DiscoveryEpisode(
        world=task.world,
        mode=task.ep_mode,
        budget=task.budget,
        fit_budget=fit_budget,
        objective=objective,
        seed=task.eval_seed,
        replay_observations=task.replay_observations,
    )
    tools = ep.get_openai_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": ep.get_system_prompt()},
        {"role": "user", "content": format_world_prompt(task.world)},
    ]

    turn_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    api_error_reason: str | None = None

    t_start = time.perf_counter()

    effective_max_turns = max(max_turns, task.budget + fit_budget + 5)
    for _turn in range(effective_max_turns):
        turn_count += 1
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_reasoning_effort:
            create_kwargs["reasoning_effort"] = reasoning_effort

        try:
            resp_dict, use_reasoning_effort = _call_chat_completion_with_retry(
                client,
                create_kwargs,
                max_retries=max_retries,
                retry_backoff_s=retry_backoff_s,
            )
        except Exception as exc:  # noqa: BLE001 - record cleanly without crashing eval
            api_error_reason = f"turn {turn_count}: {type(exc).__name__}: {exc}"
            break

        choice = resp_dict["choices"][0]
        usage = resp_dict.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        completion_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens += int(completion_details.get("reasoning_tokens") or 0)

        assistant_msg = choice["message"]
        raw_tool_calls = assistant_msg.get("tool_calls") or []

        if raw_tool_calls:
            first_tc = raw_tool_calls[0]
            tc_id = first_tc.get("id") or f"call_{turn_count}"
            fn = first_tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                    "tool_calls": [first_tc],
                }
            )

            parsed_args, parse_err = _parse_tool_arguments(raw_args)
            if parse_err is not None:
                ep.tool_errors += 1
                result_str = json.dumps({"error": parse_err})
                episode_done = False
            else:
                result_str, _tool_error, episode_done = ep.execute_tool(fn_name, parsed_args)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": result_str,
                }
            )
            if episode_done:
                break
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                }
            )
            messages.append({"role": "user", "content": NUDGE_USER_MESSAGE})

    wall_time_s = time.perf_counter() - t_start
    result = ep.grade()
    kwargs: dict[str, Any] = {
        "run_id": run_id,
        "checkpoint_ref": checkpoint_ref,
        "model_arm": model_arm,
        "data_source": task.data_source,
        "eval_seed": task.eval_seed,
        "temperature": temperature,
        "turn_count": turn_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "wall_time_s": wall_time_s,
    }
    if api_error_reason is not None:
        kwargs["terminated_naturally"] = False
        kwargs["truncated"] = True

    record = result.to_archive_record(**kwargs)
    if api_error_reason is not None:
        record["error_reason"] = api_error_reason
    return record


def build_eval_tasks(
    *,
    split_paths: Sequence[Path],
    budgets: Sequence[int],
    seeds: Sequence[int],
    modes: Sequence[ModeSpec],
    replay_file: Path | None = None,
    limit_worlds: int | None = None,
) -> list[EvalTask]:
    """Build deterministic list of `EvalTask`s across `(mode, split, budget, world, seed)`."""
    needs_replay = any(m.ep_mode == "replay" for m in modes)
    replay_index: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    replay_worlds: dict[str, PhysicalWorld] = {}
    if needs_replay:
        if replay_file is None:
            raise ValueError("--replay-file is required when running replay modes (e.g. replay_e1 / replay_e2).")
        replay_index, replay_worlds = load_replay_index(replay_file)

    worlds: list[PhysicalWorld] = []
    seen_world_ids: set[str] = set()
    if split_paths:
        for sp in split_paths:
            for world in load_worlds_from_jsonl(sp, limit_worlds=limit_worlds):
                if world.world_id not in seen_world_ids:
                    seen_world_ids.add(world.world_id)
                    worlds.append(world)
    elif needs_replay:
        worlds = list(replay_worlds.values())
        if limit_worlds is not None:
            worlds = worlds[:limit_worlds]
    else:
        raise ValueError("At least one split file must be provided via --splits.")

    tasks: list[EvalTask] = []
    for mode_spec in modes:
        for budget in budgets:
            for w_idx, world in enumerate(worlds):
                for eval_seed in seeds:
                    if mode_spec.ep_mode == "replay":
                        if mode_spec.data_source == "replay":
                            matched = [
                                (ds, obs)
                                for (ds, wid, s, b), obs in replay_index.items()
                                if wid == world.world_id and s == eval_seed and b == budget
                            ]
                            if not matched:
                                raise ValueError(
                                    f"Missing replay entry for world_id={world.world_id!r}, "
                                    f"eval_seed={eval_seed}, budget={budget} in {replay_file}."
                                )
                            for ds, obs in sorted(matched, key=lambda item: item[0]):
                                tasks.append(
                                    EvalTask(
                                        world_idx=w_idx,
                                        world=world,
                                        ep_mode="replay",
                                        data_source=ds,
                                        budget=budget,
                                        eval_seed=eval_seed,
                                        replay_observations=obs,
                                    )
                                )
                        else:
                            key = (mode_spec.data_source, world.world_id, eval_seed, budget)
                            if key not in replay_index:
                                raise ValueError(
                                    f"Missing replay entry {key} in {replay_file}."
                                )
                            tasks.append(
                                EvalTask(
                                    world_idx=w_idx,
                                    world=world,
                                    ep_mode="replay",
                                    data_source=mode_spec.data_source,
                                    budget=budget,
                                    eval_seed=eval_seed,
                                    replay_observations=replay_index[key],
                                )
                            )
                    else:
                        tasks.append(
                            EvalTask(
                                world_idx=w_idx,
                                world=world,
                                ep_mode=mode_spec.ep_mode,
                                data_source=mode_spec.data_source,
                                budget=budget,
                                eval_seed=eval_seed,
                                replay_observations=None,
                            )
                        )
    return tasks


def format_summary_table(records: Sequence[Mapping[str, Any]]) -> str:
    """Format summary statistics grouped by `(split, mode, budget)`."""
    groups: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[(str(rec["split"]), str(rec["data_source"]), int(rec["budget"]))].append(rec)

    lines = [
        "",
        "=== Gate G4 Evaluation Summary ===",
        f"{'Split':<20} {'Mode':<15} {'Budget':>6} {'N':>5} {'Worlds':>6} "
        f"{'Valid%':>7} {'SkillR0':>8} {'Struct%':>8} {'Err%':>6} {'MeanTok':>8}",
        "-" * 96,
    ]
    for split, mode, budget in sorted(groups.keys()):
        recs = groups[(split, mode, budget)]
        n = len(recs)
        n_worlds = len({str(r["world_id"]) for r in recs})
        valid_rate = sum(1 for r in recs if r.get("valid_submission")) / n
        skill_mean = float(np.mean([float(r.get("predictive_skill_r0", 0.0)) for r in recs]))
        struct_rate = sum(1 for r in recs if r.get("structural_recovery")) / n
        err_rate = sum(1 for r in recs if r.get("error_reason")) / n
        mean_tok = float(np.mean([float(r.get("completion_tokens", 0)) for r in recs]))
        lines.append(
            f"{split:<20} {mode:<15} {budget:>6} {n:>5} {n_worlds:>6} "
            f"{valid_rate * 100:>6.1f}% {skill_mean:>8.4f} {struct_rate * 100:>7.1f}% "
            f"{err_rate * 100:>5.1f}% {mean_tok:>8.1f}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


def _upload_outputs_to_bundle(
    *,
    files: Sequence[Path],
    model_arm: str,
    bundle_repo: str,
) -> list[str]:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF_TOKEN must be set (or logged in via hf auth) to use --upload-to-bundle.")
    api = HfApi(token=token)
    arm_slug = model_arm.lower()
    uploaded: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        path_in_repo = f"results/g4/{arm_slug}/{path.name}"
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path_in_repo,
            repo_id=bundle_repo,
            repo_type="dataset",
            commit_message=f"Upload G4 {model_arm} {path.name}",
        )
        uploaded.append(path_in_repo)
    return uploaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible vLLM base URL (e.g. http://localhost:8000/v1).")
    parser.add_argument("--model", required=True, help="Served model ID for chat completions.")
    parser.add_argument("--model-arm", required=True, choices=["B0", "B1", "E1", "E2"])
    parser.add_argument(
        "--checkpoint-ref",
        default=None,
        help="Checkpoint identifier recorded in episodes.jsonl (defaults to --model).",
    )
    parser.add_argument("--run-id", default=None, help="Run ID recorded in episodes.jsonl.")
    parser.add_argument("--api-key", default=None, help="Optional API key override.")
    parser.add_argument(
        "--splits",
        default=DEFAULT_SPLITS,
        help="Comma-separated paths to world split JSONLs (raw or Halo format).",
    )
    parser.add_argument("--budgets", default=DEFAULT_BUDGETS, help="Comma-separated experiment budgets (default: 2,4,8).")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="Comma-separated eval seeds (default: 101,202,303).")
    parser.add_argument(
        "--modes",
        default=DEFAULT_MODES,
        help="Comma-separated modes: random,self_selected,replay_e1,replay_e2.",
    )
    parser.add_argument(
        "--replay-file",
        type=Path,
        default=None,
        help="Replay dataset JSONL produced by `analysis.build_replay_dataset` (for replay_e1/replay_e2).",
    )
    parser.add_argument("--fit-budget", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--objective", default="r0", choices=["r0", "r2"])
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        choices=["none", "low", "medium", "high"],
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-retries", type=int, default=2, help="Max transient API/JSON retries per turn.")
    parser.add_argument("--retry-backoff-s", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit-worlds", type=int, default=None, help="Optional cap on worlds per split.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write incremental 38-key episodes.jsonl records.",
    )
    parser.add_argument(
        "--general-eval-output",
        type=Path,
        default=None,
        help="Optional path to run `scripts/eval_general_capability.py` 60-item check and write JSON.",
    )
    parser.add_argument(
        "--general-eval-baseline",
        type=Path,
        default=None,
        help="Optional B0 baseline JSON for `eval_general_capability.py` comparison.",
    )
    parser.add_argument(
        "--upload-to-bundle",
        action="store_true",
        help="Upload output files to `guychuk/newton-rl-bundle` under `results/g4/<arm>/`.",
    )
    parser.add_argument("--bundle-repo", default=DEFAULT_BUNDLE_REPO)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    split_paths = [Path(p.strip()) for p in args.splits.split(",") if p.strip()]
    budgets = _parse_int_csv(args.budgets, flag_name="--budgets", min_value=1)
    seeds = _parse_int_csv(args.seeds, flag_name="--seeds")
    modes = _parse_modes(args.modes)

    tasks = build_eval_tasks(
        split_paths=split_paths,
        budgets=budgets,
        seeds=seeds,
        modes=modes,
        replay_file=args.replay_file,
        limit_worlds=args.limit_worlds,
    )
    if not tasks:
        raise ValueError("No evaluation tasks constructed.")

    api_key = _resolve_api_key(args.base_url, args.api_key)
    checkpoint_ref = args.checkpoint_ref or args.model
    run_id = args.run_id or f"g4_{args.model_arm.lower()}"

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting G4 eval: arm={args.model_arm} | model={args.model} | "
        f"tasks={len(tasks)} | modes={[m.data_source for m in modes]} | "
        f"budgets={budgets} | seeds={seeds} | concurrency={args.concurrency}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    write_lock = threading.Lock()
    t_all = time.perf_counter()

    with args.output.open("w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            future_to_task = {
                pool.submit(
                    run_single_episode,
                    task,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    checkpoint_ref=checkpoint_ref,
                    model_arm=args.model_arm,
                    run_id=run_id,
                    fit_budget=args.fit_budget,
                    max_turns=args.max_turns,
                    objective=args.objective,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    max_retries=args.max_retries,
                    retry_backoff_s=args.retry_backoff_s,
                    timeout=args.timeout,
                ): task
                for task in tasks
            }

            completed = 0
            for fut in as_completed(future_to_task):
                task = future_to_task[fut]
                try:
                    rec = fut.result()
                except Exception as exc:  # noqa: BLE001 - safety net so pool never aborts
                    ep = DiscoveryEpisode(
                        world=task.world,
                        mode=task.ep_mode,
                        budget=task.budget,
                        fit_budget=args.fit_budget,
                        objective=args.objective,
                        seed=task.eval_seed,
                        replay_observations=task.replay_observations,
                    )
                    rec = ep.to_archive_record(
                        run_id=run_id,
                        checkpoint_ref=checkpoint_ref,
                        model_arm=args.model_arm,
                        data_source=task.data_source,
                        eval_seed=task.eval_seed,
                        temperature=args.temperature,
                        terminated_naturally=False,
                        truncated=True,
                    )
                    rec["error_reason"] = f"worker_error: {type(exc).__name__}: {exc}"

                with write_lock:
                    completed += 1
                    records.append(rec)
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    if completed % 25 == 0 or completed == len(tasks):
                        print(
                            f"[{completed}/{len(tasks)}] {rec['split']} {rec['data_source']} "
                            f"b={rec['budget']} {rec['world_id']} seed={rec['eval_seed']} "
                            f"R0={rec['predictive_skill_r0']:.3f} valid={rec['valid_submission']}",
                            flush=True,
                        )

    total_wall_s = time.perf_counter() - t_all
    print(format_summary_table(records), flush=True)
    print(f"Finished {len(records)} episodes in {total_wall_s:.1f}s -> {args.output}", flush=True)

    outputs_to_upload: list[Path] = [args.output]

    if args.general_eval_output is not None:
        gen_argv = [
            "--base-url",
            args.base_url,
            "--model",
            args.model,
            "--reasoning-effort",
            args.reasoning_effort,
            "--concurrency",
            str(args.concurrency),
            "--output",
            str(args.general_eval_output),
        ]
        if args.api_key:
            gen_argv.extend(["--api-key", args.api_key])
        if args.general_eval_baseline is not None:
            gen_argv.extend(["--baseline", str(args.general_eval_baseline)])
        eval_general_capability.main(gen_argv)
        outputs_to_upload.append(args.general_eval_output)

    if args.upload_to_bundle:
        uploaded = _upload_outputs_to_bundle(
            files=outputs_to_upload,
            model_arm=args.model_arm,
            bundle_repo=args.bundle_repo,
        )
        print(f"Uploaded to {args.bundle_repo}: {uploaded}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
