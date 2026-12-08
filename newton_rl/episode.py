"""Standalone, deterministic DiscoveryEpisode state machine for Newton-RL.

Zero Halo, PyTorch, or Ray imports so it executes identically on macOS and inside
Linux/Hopper training containers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal

import numpy as np

from newton_rl.reference_fitter import compute_intermediate_skills
from newton_rl.verifier import (
    DEFAULT_MAX_PARAMS,
    VerificationError,
    compile_expression,
    count_unique_inputs,
    fit_expression,
    score_submission,
    validate_expression,
)
from newton_rl.worlds.schema import PhysicalWorld

EpisodeMode = Literal["active", "passive", "replay"]
ObjectiveKind = Literal["r0", "r2"]

_VALID_MODES: tuple[EpisodeMode, ...] = ("active", "passive", "replay")
_VALID_OBJECTIVES: tuple[ObjectiveKind, ...] = ("r0", "r2")


def _seed_from_key(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _split_to_archive_split(world_split: str) -> str:
    if world_split == "test_structural":
        return "structural_holdout"
    if world_split in ("val_id", "test_id"):
        return "in_dist"
    return world_split


def _mode_to_default_data_source(mode: EpisodeMode) -> str:
    if mode == "active":
        return "self_selected"
    if mode == "passive":
        return "random"
    return "replay"


@dataclass(frozen=True)
class EpisodeResult:
    """Complete graded outcome for a DiscoveryEpisode."""

    world_id: str
    equation_family: str
    mechanism_tags: tuple[str, ...]
    num_inputs: int
    num_true_params: int
    world_split: str
    mode: EpisodeMode
    budget: int
    seed: int
    objective: ObjectiveKind
    use_discovery_progress: bool
    progress_lambda: float
    experiments_used: int
    fit_calls_used: int
    tool_errors: int
    valid_submission: bool
    submitted_expr: str | None
    fitted_params: dict[str, float] | None
    train_mse: float | None
    verif_mse_in_domain: float | None
    verif_mse_extrap: float | None
    verif_mse_all: float | None
    verif_null_mse: float | None
    nmse_all: float | None
    predictive_skill_r0: float
    predictive_skill_r2: float
    in_domain_skill_r0: float | None
    in_domain_skill_r2: float | None
    extrap_skill_r0: float | None
    extrap_skill_r2: float | None
    intermediate_skills: tuple[float, ...]
    mean_intermediate_skill: float
    final_skill: float
    objective_score: float
    discovery_progress_shaping: float
    structural_recovery: bool
    observations: tuple[dict[str, Any], ...]
    error_reason: str | None = None

    def to_archive_record(
        self,
        *,
        run_id: str = "local",
        checkpoint_ref: str = "untrained",
        model_arm: str = "B0",
        data_source: str | None = None,
        split: str | None = None,
        eval_seed: int | None = None,
        temperature: float = 0.0,
        turn_count: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        wall_time_s: float = 0.0,
        terminated_naturally: bool | None = None,
        truncated: bool | None = None,
    ) -> dict[str, Any]:
        """Serialize to the exact `results/eval/episodes.jsonl` schema in MAIN-RESULT-FIGURE.md."""
        nat = self.valid_submission or (self.submitted_expr is not None) if terminated_naturally is None else terminated_naturally
        trunc = (not nat) if truncated is None else truncated
        train_obj = (
            self.objective_score + self.discovery_progress_shaping
            if self.use_discovery_progress
            else self.objective_score
        )
        return {
            "run_id": run_id,
            "checkpoint_ref": checkpoint_ref,
            "model_arm": model_arm,
            "data_source": data_source if data_source is not None else _mode_to_default_data_source(self.mode),
            "split": split if split is not None else _split_to_archive_split(self.world_split),
            "world_id": self.world_id,
            "equation_family": self.equation_family,
            "mechanism_tags": list(self.mechanism_tags),
            "num_inputs": self.num_inputs,
            "num_true_params": self.num_true_params,
            "budget": self.budget,
            "eval_seed": self.seed if eval_seed is None else eval_seed,
            "temperature": float(temperature),
            "experiments_used": self.experiments_used,
            "fit_calls_used": self.fit_calls_used,
            "tool_errors": self.tool_errors,
            "turn_count": int(turn_count),
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "reasoning_tokens": int(reasoning_tokens),
            "wall_time_s": float(wall_time_s),
            "terminated_naturally": bool(nat),
            "truncated": bool(trunc),
            "valid_submission": self.valid_submission,
            "submitted_expr": self.submitted_expr,
            "fitted_params": dict(self.fitted_params) if self.fitted_params is not None else None,
            "train_mse": self.train_mse,
            "verif_mse_in_domain": self.verif_mse_in_domain,
            "verif_mse_extrap": self.verif_mse_extrap,
            "verif_mse_all": self.verif_mse_all,
            "verif_null_mse": self.verif_null_mse,
            "nmse_all": self.nmse_all,
            "predictive_skill_r0": self.predictive_skill_r0,
            "train_objective_score": float(train_obj),
            "intermediate_skills": list(self.intermediate_skills),
            "structural_recovery": self.structural_recovery,
            "observations": [
                {"k": int(obs["k"]), "inputs": dict(obs["inputs"]), "y": float(obs["y"])}
                for obs in self.observations
            ],
            "error_reason": self.error_reason,
        }


class DiscoveryEpisode:
    """Deterministic multi-turn physical law discovery episode state machine."""

    def __init__(
        self,
        world: PhysicalWorld,
        mode: EpisodeMode = "active",
        budget: int = 4,
        fit_budget: int = 3,
        objective: ObjectiveKind = "r0",
        use_discovery_progress: bool = False,
        progress_lambda: float = 0.2,
        seed: int = 42,
        replay_observations: list[dict[str, Any]] | None = None,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {_VALID_MODES}.")
        if objective not in _VALID_OBJECTIVES:
            raise ValueError(f"Unknown objective {objective!r}; expected one of {_VALID_OBJECTIVES}.")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError(f"budget must be an integer >= 1, got {budget!r}.")
        if not isinstance(fit_budget, int) or isinstance(fit_budget, bool) or fit_budget < 0:
            raise ValueError(f"fit_budget must be an integer >= 0, got {fit_budget!r}.")
        if not math.isfinite(progress_lambda) or not (0.0 <= progress_lambda <= 1.0):
            raise ValueError(f"progress_lambda must be finite in [0.0, 1.0], got {progress_lambda!r}.")

        self.world = world
        self.mode: EpisodeMode = mode
        self.budget = budget
        self.fit_budget = fit_budget
        self.objective: ObjectiveKind = objective
        self.use_discovery_progress = bool(use_discovery_progress)
        self.progress_lambda = float(progress_lambda)
        self.seed = int(seed)

        self.experiments_used: int = 0
        self.fit_calls_used: int = 0
        self.tool_errors: int = 0
        self.observations: list[dict[str, Any]] = []
        self.submitted_expr: str | None = None
        self.done: bool = False

        self._active_rng = np.random.default_rng(
            _seed_from_key(f"{world.world_id}:{self.seed}:{self.budget}:active")
        )
        self._scheduled_observations: list[dict[str, Any]] = []
        if self.mode == "passive":
            self._scheduled_observations = self._build_passive_schedule()
        elif self.mode == "replay":
            self._scheduled_observations = self._normalize_replay_observations(replay_observations)

    def _build_passive_schedule(self) -> list[dict[str, Any]]:
        rng = np.random.default_rng(_seed_from_key(f"{self.world.world_id}:{self.seed}:{self.budget}"))
        schedule: list[dict[str, Any]] = []
        for idx in range(1, self.budget + 1):
            inputs: dict[str, float] = {}
            for var in self.world.input_vars:
                lo, hi = self.world.bounds[var]
                inputs[var] = float(rng.uniform(lo, hi))
            y_val = float(self.world.evaluate(inputs, rng=rng))
            schedule.append({"k": idx, "inputs": inputs, "y": y_val})
        return schedule

    def _normalize_replay_observations(
        self, replay_observations: list[dict[str, Any]] | None
    ) -> list[dict[str, Any]]:
        if replay_observations is None:
            raise ValueError("replay_observations must be provided when mode='replay'.")
        if len(replay_observations) < self.budget:
            raise ValueError(
                f"replay_observations length {len(replay_observations)} is less than budget {self.budget}."
            )
        normalized: list[dict[str, Any]] = []
        expected_vars = set(self.world.input_vars)
        for idx, entry in enumerate(replay_observations[: self.budget], start=1):
            if not isinstance(entry, Mapping):
                raise ValueError(f"replay_observations[{idx - 1}] must be a mapping.")
            raw_inputs = entry.get("inputs")
            if not isinstance(raw_inputs, Mapping):
                raise ValueError(f"replay_observations[{idx - 1}]['inputs'] must be a mapping.")
            if set(raw_inputs.keys()) != expected_vars:
                raise ValueError(
                    f"replay_observations[{idx - 1}]['inputs'] keys {sorted(raw_inputs.keys())} "
                    f"do not match world input_vars {self.world.input_vars}."
                )
            clean_inputs: dict[str, float] = {}
            for var in self.world.input_vars:
                val = raw_inputs[var]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"replay_observations[{idx - 1}] input {var!r} must be numeric.")
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"replay_observations[{idx - 1}] input {var!r} must be finite.")
                clean_inputs[var] = fval

            if "y" in entry:
                raw_y = entry["y"]
            elif "observation" in entry:
                raw_y = entry["observation"]
            else:
                raise ValueError(f"replay_observations[{idx - 1}] must contain 'y' or 'observation'.")
            if isinstance(raw_y, bool) or not isinstance(raw_y, (int, float)):
                raise ValueError(f"replay_observations[{idx - 1}] target y must be numeric.")
            fy = float(raw_y)
            if not math.isfinite(fy):
                raise ValueError(f"replay_observations[{idx - 1}] target y must be finite.")
            normalized.append({"k": idx, "inputs": clean_inputs, "y": fy})
        return normalized

    @property
    def experiment_tool_name(self) -> str:
        return "experiment" if self.mode == "active" else "observe"

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI-format tool schemas for the episode's mode."""
        var_list = ", ".join(self.world.input_vars)
        bounds_desc = ", ".join(
            f"{v} in [{self.world.bounds[v][0]:.6g}, {self.world.bounds[v][1]:.6g}]"
            for v in self.world.input_vars
        )
        if self.mode == "active":
            acquire_tool: dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": "experiment",
                    "description": (
                        f"Run a physical experiment at specified inputs ({bounds_desc}) "
                        "and observe the resulting output y."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "inputs": {
                                "type": "object",
                                "description": f"Input values for {var_list} within allowed bounds.",
                                "properties": {
                                    var: {
                                        "type": "number",
                                        "description": (
                                            f"Value for {var} in "
                                            f"[{self.world.bounds[var][0]:.6g}, {self.world.bounds[var][1]:.6g}]."
                                        ),
                                    }
                                    for var in self.world.input_vars
                                },
                                "required": list(self.world.input_vars),
                                "additionalProperties": False,
                            }
                        },
                        "required": ["inputs"],
                    },
                },
            }
        else:
            acquire_tool = {
                "type": "function",
                "function": {
                    "name": "observe",
                    "description": (
                        "Reveal the next pre-sampled experimental observation (inputs and output y)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "step": {
                                "type": "integer",
                                "description": "Optional observation step index (1-based). Ignored; advances sequentially.",
                            }
                        },
                        "required": [],
                    },
                },
            }

        fit_tool: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": "fit",
                "description": (
                    "Fit free parameters of a symbolic Python math expression strictly against "
                    "the observations collected so far."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": (
                                f"Candidate expression using input variables ({var_list}), "
                                "free parameters (e.g. c0, c1), constants (pi, e), operators (+, -, *, /, **), "
                                "and allowed functions (sin, cos, tan, exp, log, sqrt, abs, tanh, sinh, cosh)."
                            ),
                        }
                    },
                    "required": ["expression"],
                },
            },
        }

        submit_tool: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": "submit_model",
                "description": (
                    "Submit the final discovered symbolic mathematical expression for hidden "
                    "verification grading. Requires exhausting the full observation budget first."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": (
                                f"Final symbolic expression for y in terms of {var_list} and any free parameters."
                            ),
                        }
                    },
                    "required": ["expression"],
                },
            },
        }

        return [acquire_tool, fit_tool, submit_tool]

    def get_system_prompt(self) -> str:
        """Return mode-specific system instructions without leaking domain or true law."""
        var_list = ", ".join(self.world.input_vars)
        bounds_lines = "\n".join(
            f"- {v}: [{self.world.bounds[v][0]:.6g}, {self.world.bounds[v][1]:.6g}]"
            for v in self.world.input_vars
        )
        if self.mode == "active":
            acquire_instr = (
                f"- Use `experiment(inputs={{...}})` up to {self.budget} times to query chosen input "
                "configurations within the allowed bounds and observe y.\n"
                "- Choose informative configurations that distinguish functional forms and constrain parameters."
            )
        else:
            acquire_instr = (
                f"- Use `observe()` up to {self.budget} times to sequentially reveal experimental "
                "input-output observations."
            )
        return (
            "You are a scientific discovery agent uncovering an unknown mathematical law "
            f"y = f({var_list}) from experimental observations.\n\n"
            f"Allowed input variable bounds:\n{bounds_lines}\n\n"
            "Tools & Budgets:\n"
            f"{acquire_instr}\n"
            f"- You may call `fit(expression=...)` up to {self.fit_budget} times to fit free parameters "
            "against your collected observations so far.\n"
            f"- After collecting all {self.budget} observations, call `submit_model(expression=...)` "
            "to submit your final symbolic model.\n\n"
            "Expression Rules:\n"
            f"- Must reference at least one input variable ({var_list}).\n"
            f"- Allowed free parameter names: alphanumeric identifiers up to 16 chars (e.g., c0, c1, k) "
            f"(at most min({DEFAULT_MAX_PARAMS}, unique_observations)).\n"
            "- Allowed constants: pi, e.\n"
            "- Allowed operators: +, -, *, /, **.\n"
            "- Allowed functions: sin, cos, tan, exp, log, sqrt, abs, tanh, sinh, cosh.\n"
            "- Your final submission will be fitted on your collected observations and evaluated on hidden "
            "in-domain and extrapolation verification points."
        )

    def _error_response(self, message: str, *, episode_done: bool = False) -> tuple[str, bool, bool]:
        self.tool_errors += 1
        return json.dumps({"error": message}), True, episode_done

    def execute_tool(self, name: str, arguments: dict[str, Any] | None) -> tuple[str, bool, bool]:
        """Execute one tool call and return `(json_output_str, tool_error, episode_done)`."""
        if self.done:
            return self._error_response("Episode has already completed.", episode_done=True)

        args = {} if arguments is None else arguments
        if not isinstance(args, Mapping):
            return self._error_response("Tool arguments must be a JSON object.")

        if name == "experiment":
            if self.mode != "active":
                return self._error_response(
                    f"Unknown tool 'experiment' for mode '{self.mode}'. Use 'observe' instead."
                )
            return self._exec_experiment(args)

        if name == "observe":
            if self.mode == "active":
                return self._error_response(
                    "Unknown tool 'observe' for mode 'active'. Use 'experiment' instead."
                )
            return self._exec_observe(args)

        if name == "fit":
            return self._exec_fit(args)

        if name == "submit_model":
            return self._exec_submit_model(args)

        return self._error_response(
            f"Unknown tool '{name}'. Available tools: {self.experiment_tool_name}, fit, submit_model."
        )

    def _exec_experiment(self, args: Mapping[str, Any]) -> tuple[str, bool, bool]:
        unknown_keys = set(args.keys()) - {"inputs"}
        if unknown_keys:
            return self._error_response(
                f"experiment: unexpected argument(s): {sorted(unknown_keys)}"
            )
        if "inputs" not in args:
            return self._error_response("experiment: missing required argument 'inputs'.")
        if self.experiments_used >= self.budget:
            return self._error_response(
                f"Experiment budget exhausted ({self.experiments_used}/{self.budget} used). "
                "Call submit_model now."
            )

        raw_inputs = args["inputs"]
        if not isinstance(raw_inputs, Mapping):
            return self._error_response("experiment: 'inputs' must be an object mapping variable names to numbers.")

        expected_vars = set(self.world.input_vars)
        missing = [v for v in self.world.input_vars if v not in raw_inputs]
        if missing:
            return self._error_response(f"experiment: missing input variable(s): {missing}.")
        extra = sorted(set(raw_inputs.keys()) - expected_vars)
        if extra:
            return self._error_response(f"experiment: unknown input variable(s): {extra}.")

        clean_inputs: dict[str, float] = {}
        for var in self.world.input_vars:
            val = raw_inputs[var]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return self._error_response(
                    f"experiment: input {var!r} must be a finite number, got {type(val).__name__}."
                )
            fval = float(val)
            if not math.isfinite(fval):
                return self._error_response(f"experiment: input {var!r} must be finite, got {val!r}.")
            lo, hi = self.world.bounds[var]
            if fval < lo or fval > hi:
                return self._error_response(
                    f"experiment: input {var!r}={fval} is out of allowed bounds [{lo}, {hi}]."
                )
            clean_inputs[var] = fval

        y_val = float(self.world.evaluate(clean_inputs, rng=self._active_rng))
        if not math.isfinite(y_val):
            return self._error_response("experiment: world evaluation produced non-finite output.")

        self.experiments_used += 1
        k = self.experiments_used
        self.observations.append({"k": k, "inputs": clean_inputs, "y": y_val})
        payload = {
            "experiment_idx": k,
            "budget_remaining": self.budget - k,
            "inputs": clean_inputs,
            "observation": y_val,
        }
        return json.dumps(payload), False, False

    def _exec_observe(self, args: Mapping[str, Any]) -> tuple[str, bool, bool]:
        unknown_keys = set(args.keys()) - {"step"}
        if unknown_keys:
            return self._error_response(f"observe: unexpected argument(s): {sorted(unknown_keys)}")
        if self.experiments_used >= self.budget:
            return self._error_response(
                f"Observation budget exhausted ({self.experiments_used}/{self.budget} used). "
                "Call submit_model now."
            )

        # `step` is intentionally ignored; internal cursor advances deterministically.
        self.experiments_used += 1
        k = self.experiments_used
        scheduled = self._scheduled_observations[k - 1]
        clean_inputs = dict(scheduled["inputs"])
        y_val = float(scheduled["y"])
        self.observations.append({"k": k, "inputs": clean_inputs, "y": y_val})
        payload = {
            "experiment_idx": k,
            "budget_remaining": self.budget - k,
            "inputs": clean_inputs,
            "observation": y_val,
        }
        return json.dumps(payload), False, False

    def _collected_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        d = len(self.world.input_vars)
        if not self.observations:
            return np.empty((0, d), dtype=np.float64), np.empty(0, dtype=np.float64)
        X_arr = np.asarray(
            [[obs["inputs"][var] for var in self.world.input_vars] for obs in self.observations],
            dtype=np.float64,
        )
        y_arr = np.asarray([obs["y"] for obs in self.observations], dtype=np.float64)
        return X_arr, y_arr

    def _bounds_array(self) -> np.ndarray:
        return np.asarray(
            [self.world.bounds[var] for var in self.world.input_vars],
            dtype=np.float64,
        )

    def _exec_fit(self, args: Mapping[str, Any]) -> tuple[str, bool, bool]:
        unknown_keys = set(args.keys()) - {"expression"}
        if unknown_keys:
            return self._error_response(f"fit: unexpected argument(s): {sorted(unknown_keys)}")
        expression = args.get("expression")
        if not isinstance(expression, str):
            return self._error_response("fit: 'expression' must be a string.")
        if self.fit_calls_used >= self.fit_budget:
            return self._error_response(
                f"Fit budget exhausted ({self.fit_calls_used}/{self.fit_budget} used)."
            )
        if not self.observations:
            return self._error_response(
                "fit: cannot fit before collecting at least 1 observation."
            )

        self.fit_calls_used += 1
        X_obs, y_obs = self._collected_arrays()
        fit_res = fit_expression(
            expression,
            self.world.input_vars,
            X_obs,
            y_obs,
            max_params=DEFAULT_MAX_PARAMS,
            n_starts=4,
        )
        payload = {
            "valid": fit_res.valid,
            "fitted_params": fit_res.params_dict if fit_res.valid else None,
            "train_mse": fit_res.train_mse,
            "error_reason": fit_res.error_reason,
        }
        return json.dumps(payload), False, False

    def _exec_submit_model(self, args: Mapping[str, Any]) -> tuple[str, bool, bool]:
        unknown_keys = set(args.keys()) - {"expression"}
        if unknown_keys:
            return self._error_response(f"submit_model: unexpected argument(s): {sorted(unknown_keys)}")
        expression = args.get("expression")
        if not isinstance(expression, str):
            return self._error_response("submit_model: 'expression' must be a string.")
        if self.experiments_used < self.budget:
            return self._error_response(
                f"submit_model: must exhaust full observation budget before submitting "
                f"({self.experiments_used}/{self.budget} used)."
            )

        X_obs, _ = self._collected_arrays()
        try:
            validated = validate_expression(
                expression,
                self.world.input_vars,
                require_input_var=True,
            )
            k_unique = count_unique_inputs(X_obs, tol_decimals=9)
            cap = min(DEFAULT_MAX_PARAMS, k_unique)
            if len(validated.param_names) > cap:
                raise VerificationError(
                    f"Parameter count {len(validated.param_names)} exceeds cap "
                    f"min(max_params={DEFAULT_MAX_PARAMS}, k_unique={k_unique}) = {cap}"
                )
        except VerificationError as exc:
            return self._error_response(f"submit_model: invalid expression: {exc}")

        self.submitted_expr = expression
        self.done = True
        payload = {
            "submitted": True,
            "expression": expression,
            "param_names": list(validated.param_names),
        }
        return json.dumps(payload), False, True

    def grade(self) -> EpisodeResult:
        """Grade the episode strictly on collected observations vs hidden verification grid."""
        X_obs, y_obs = self._collected_arrays()
        bounds_arr = self._bounds_array()
        verif_X = np.asarray(self.world.verif_X, dtype=np.float64)
        verif_y = np.asarray(self.world.verif_y, dtype=np.float64)
        extrap_mask = np.asarray(self.world.verif_is_extrap, dtype=bool)
        in_mask = ~extrap_mask

        intermediate = (
            compute_intermediate_skills(
                X_obs,
                y_obs,
                bounds_arr,
                verif_X,
                verif_y,
                objective=self.objective,
            )
            if len(self.observations) > 0
            else []
        )
        mean_interm = float(np.mean(intermediate)) if intermediate else 0.0

        base_kwargs = {
            "world_id": self.world.world_id,
            "equation_family": self.world.domain,
            "mechanism_tags": tuple(self.world.mechanism_tags),
            "num_inputs": len(self.world.input_vars),
            "num_true_params": len(self.world.params),
            "world_split": self.world.split,
            "mode": self.mode,
            "budget": self.budget,
            "seed": self.seed,
            "objective": self.objective,
            "use_discovery_progress": self.use_discovery_progress,
            "progress_lambda": self.progress_lambda,
            "experiments_used": self.experiments_used,
            "fit_calls_used": self.fit_calls_used,
            "tool_errors": self.tool_errors,
            "intermediate_skills": tuple(intermediate),
            "mean_intermediate_skill": mean_interm,
            "observations": tuple(
                {"k": int(o["k"]), "inputs": dict(o["inputs"]), "y": float(o["y"])}
                for o in self.observations
            ),
        }

        if self.submitted_expr is None or self.experiments_used < self.budget or not self.observations:
            reason = (
                "No valid model submitted."
                if self.submitted_expr is None
                else "Submitted before exhausting observation budget."
            )
            return EpisodeResult(
                **base_kwargs,
                valid_submission=False,
                submitted_expr=self.submitted_expr,
                fitted_params=None,
                train_mse=None,
                verif_mse_in_domain=None,
                verif_mse_extrap=None,
                verif_mse_all=None,
                verif_null_mse=float(self.world.mse_null),
                nmse_all=None,
                predictive_skill_r0=0.0,
                predictive_skill_r2=0.0,
                in_domain_skill_r0=None,
                in_domain_skill_r2=None,
                extrap_skill_r0=None,
                extrap_skill_r2=None,
                final_skill=0.0,
                objective_score=0.0,
                discovery_progress_shaping=0.0,
                structural_recovery=False,
                error_reason=reason,
            )

        score_res = score_submission(
            self.submitted_expr,
            self.world.input_vars,
            X_obs,
            y_obs,
            verif_X,
            verif_y,
            verif_in_mask=in_mask,
            verif_extrap_mask=extrap_mask,
            ground_truth_expr=self.world.ground_truth_expr,
            max_params=DEFAULT_MAX_PARAMS,
            n_starts=8,
        )

        if not score_res.valid or score_res.fitted_params is None:
            return EpisodeResult(
                **base_kwargs,
                valid_submission=False,
                submitted_expr=self.submitted_expr,
                fitted_params=None,
                train_mse=score_res.train_mse,
                verif_mse_in_domain=None,
                verif_mse_extrap=None,
                verif_mse_all=score_res.verif_mse,
                verif_null_mse=score_res.verif_null_mse,
                nmse_all=score_res.nmse,
                predictive_skill_r0=0.0,
                predictive_skill_r2=0.0,
                in_domain_skill_r0=None,
                in_domain_skill_r2=None,
                extrap_skill_r0=None,
                extrap_skill_r2=None,
                final_skill=0.0,
                objective_score=0.0,
                discovery_progress_shaping=0.0,
                structural_recovery=False,
                error_reason=score_res.error_reason,
            )

        compiled = compile_expression(
            self.submitted_expr, self.world.input_vars, require_input_var=True
        )
        verif_pred = compiled(verif_X, score_res.fitted_params)
        verif_mse_in = (
            float(np.mean((verif_pred[in_mask] - verif_y[in_mask]) ** 2))
            if np.any(in_mask)
            else None
        )
        verif_mse_ext = (
            float(np.mean((verif_pred[extrap_mask] - verif_y[extrap_mask]) ** 2))
            if np.any(extrap_mask)
            else None
        )

        final_skill = (
            float(score_res.predictive_skill_r0)
            if self.objective == "r0"
            else float(score_res.predictive_skill_r2)
        )
        objective_score = final_skill
        shaping = (
            float(self.progress_lambda * (mean_interm - final_skill))
            if self.use_discovery_progress
            else 0.0
        )

        fitted_dict = {
            pname: float(pval)
            for pname, pval in zip(score_res.param_names, score_res.fitted_params)
        }
        return EpisodeResult(
            **base_kwargs,
            valid_submission=True,
            submitted_expr=self.submitted_expr,
            fitted_params=fitted_dict,
            train_mse=score_res.train_mse,
            verif_mse_in_domain=verif_mse_in,
            verif_mse_extrap=verif_mse_ext,
            verif_mse_all=score_res.verif_mse,
            verif_null_mse=score_res.verif_null_mse,
            nmse_all=score_res.nmse,
            predictive_skill_r0=float(score_res.predictive_skill_r0),
            predictive_skill_r2=float(score_res.predictive_skill_r2),
            in_domain_skill_r0=score_res.in_domain_skill_r0,
            in_domain_skill_r2=score_res.in_domain_skill_r2,
            extrap_skill_r0=score_res.extrap_skill_r0,
            extrap_skill_r2=score_res.extrap_skill_r2,
            final_skill=final_skill,
            objective_score=objective_score,
            discovery_progress_shaping=shaping,
            structural_recovery=bool(score_res.structural_recovery),
            error_reason=None,
        )

    def to_archive_record(self, **kwargs: Any) -> dict[str, Any]:
        """Grade if needed and serialize this episode to the evaluation archive schema."""
        return self.grade().to_archive_record(**kwargs)
