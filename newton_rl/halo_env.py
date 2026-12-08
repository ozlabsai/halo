"""Halo NativeToolUseEnvironment integration for Newton-RL.

Halo / PyTorch / Ray imports are guarded so importing `newton_rl` locally on
macOS (without torch/halo installed) succeeds cleanly.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from newton_rl.episode import DiscoveryEpisode, EpisodeMode, ObjectiveKind
from newton_rl.verifier import DEFAULT_MAX_PARAMS
from newton_rl.worlds.schema import PhysicalWorld

HALO_AVAILABLE = False
_HALO_IMPORT_ERROR: ImportError | None = None

try:
    from halo.config_validation import require_int
    from halo.environments.episodes.episode_keys import (
        ANSWER_KEY,
        COMPLETED_KEY,
        EPISODE_SLICES_KEY,
        SANDBOX_FAULT_KEY,
        SOLVE_RATE_KEY,
    )
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.registry import register_environment
    from halo.environments.tools.definitions import (
        NativeTool,
        NativeToolRegistry,
        ToolCallRefused,
        ToolParameter,
    )

    HALO_AVAILABLE = True
except ImportError as exc:
    _HALO_IMPORT_ERROR = exc


def _require_halo() -> None:
    if not HALO_AVAILABLE:
        raise ImportError(
            "Halo is required for NewtonDiscoveryEnvironment and register_newton_environment(), "
            f"but could not be imported: {_HALO_IMPORT_ERROR}"
        ) from _HALO_IMPORT_ERROR


def _default_env_system_prompt(mode: EpisodeMode, budget: int, fit_budget: int) -> str:
    if mode == "active":
        acquire_instr = (
            f"- Use `experiment(inputs={{...}})` up to {budget} times to query chosen input "
            "configurations within the allowed bounds given in the problem prompt."
        )
    else:
        acquire_instr = (
            f"- Use `observe()` up to {budget} times to sequentially reveal experimental "
            "input-output observations."
        )
    return (
        "You are a scientific discovery agent uncovering an unknown mathematical law "
        "y = f(x1, ...) from experimental observations.\n\n"
        "Tools & Budgets:\n"
        f"{acquire_instr}\n"
        f"- You may call `fit(expression=...)` up to {fit_budget} times to fit free parameters "
        "against your collected observations so far.\n"
        f"- After collecting all {budget} observations, call `submit_model(expression=...)` "
        "to submit your final symbolic model.\n\n"
        "Expression Rules:\n"
        "- Must reference at least one input variable listed in the prompt.\n"
        f"- Allowed free parameter names: alphanumeric identifiers up to 16 chars (e.g., c0, c1) "
        f"(at most min({DEFAULT_MAX_PARAMS}, unique_observations)).\n"
        "- Allowed constants: pi, e. Allowed operators: +, -, *, /, **.\n"
        "- Allowed functions: sin, cos, tan, exp, log, sqrt, abs, tanh, sinh, cosh."
    )


if HALO_AVAILABLE:

    class NewtonDiscoveryEnvironment(NativeToolUseEnvironment):
        """Halo `NativeToolUseEnvironment` wrapping `DiscoveryEpisode`."""

        DEFAULT_MAX_TURNS = 12
        requires_answer = True
        DEFAULT_TOOL_SUCCESS_REWARD = 0.0
        DEFAULT_TOOL_ERROR_PENALTY = 0.05
        SHAPING_COMPONENTS = ("discovery_progress",)

        LENGTH_CUTOFF_NUDGE = (
            "Your previous turn was cut off before you made a tool call, so nothing was recorded, and only a "
            "model submitted with submit_model is graded. Make your tool call now with the best expression you have."
        )
        LENGTH_CUTOFF_IN_CALL_NUDGE = (
            "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
            "nothing was recorded, and only a model submitted with submit_model is graded. Make the call again, "
            "keeping your reasoning out of its arguments."
        )
        LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
            "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
            "nothing was recorded, and only a model submitted with submit_model is graded. Make the call again, "
            "keeping your working out of its arguments."
        )
        EMPTY_TURN_NUDGE = (
            "Your previous turn ended without a tool call (one written inside your reasoning is not run), so "
            "nothing was recorded, and only a model submitted with submit_model is graded. Make your tool call "
            "now with the best expression you have."
        )
        EMPTY_TURN_NUDGE_NO_REASONING = (
            "Your previous turn ended without a tool call, so nothing was recorded, and only a model submitted with "
            "submit_model is graded. Make your tool call now with the best expression you have."
        )

        def __init__(
            self,
            mode: EpisodeMode = "active",
            experiment_budget: int | None = None,
            budget: int | None = None,
            fit_budget: int = 3,
            submit_budget: int = 1,
            objective: ObjectiveKind = "r0",
            use_discovery_progress: bool | None = None,
            progress_lambda: float | None = None,
            intermediate_lambda: float | None = None,
            seed: int = 42,
            system_prompt: str | None = None,
            **kwargs: Any,
        ) -> None:
            if kwargs.get("requires_answer") is False:
                raise ValueError(
                    "NewtonDiscoveryEnvironment grades against the hidden world payload in 'answer'; "
                    "requires_answer cannot be False."
                )
            if kwargs.get("tool_budgets"):
                raise ValueError(
                    "NewtonDiscoveryEnvironment sets tool_budgets from experiment_budget/fit_budget/submit_budget."
                )
            if experiment_budget is not None and budget is not None and experiment_budget != budget:
                raise ValueError(
                    f"Conflicting experiment_budget={experiment_budget} and budget={budget}."
                )
            resolved_budget = experiment_budget if experiment_budget is not None else (budget if budget is not None else 4)

            if (
                progress_lambda is not None
                and intermediate_lambda is not None
                and progress_lambda != intermediate_lambda
            ):
                raise ValueError(
                    f"Conflicting progress_lambda={progress_lambda} and intermediate_lambda={intermediate_lambda}."
                )
            resolved_lambda = (
                progress_lambda
                if progress_lambda is not None
                else (intermediate_lambda if intermediate_lambda is not None else 0.2)
            )
            if use_discovery_progress is not None:
                resolved_use_dp = bool(use_discovery_progress)
            elif intermediate_lambda is not None:
                resolved_use_dp = float(intermediate_lambda) > 0.0
            else:
                resolved_use_dp = False

            require_int(
                type(self).__name__,
                ge=1,
                experiment_budget=resolved_budget,
                submit_budget=submit_budget,
            )
            require_int(type(self).__name__, ge=0, fit_budget=fit_budget)

            if mode not in ("active", "passive", "replay"):
                raise ValueError(f"Unknown mode {mode!r}; expected 'active', 'passive', or 'replay'.")
            if objective not in ("r0", "r2"):
                raise ValueError(f"Unknown objective {objective!r}; expected 'r0' or 'r2'.")

            self.mode: EpisodeMode = mode
            self.budget = int(resolved_budget)
            self.fit_budget = int(fit_budget)
            self.submit_budget = int(submit_budget)
            self.objective: ObjectiveKind = objective
            self.use_discovery_progress = resolved_use_dp
            self.progress_lambda = float(resolved_lambda)
            self.seed = int(seed)
            self.experiment_tool_name = "experiment" if self.mode == "active" else "observe"

            registry = self._build_registry()
            tool_budgets = {
                self.experiment_tool_name: self.budget,
                "fit": self.fit_budget,
                "submit_model": self.submit_budget,
            }
            super().__init__(
                tool_registry=registry,
                system_prompt=system_prompt
                or _default_env_system_prompt(self.mode, self.budget, self.fit_budget),
                tool_budgets=tool_budgets,
                **kwargs,
            )

        def _build_registry(self) -> NativeToolRegistry:
            registry = NativeToolRegistry()
            if self.mode == "active":
                registry.register(
                    NativeTool(
                        name="experiment",
                        description=(
                            "Run a physical experiment at the specified input variable values within "
                            "allowed bounds and observe the resulting output y."
                        ),
                        parameters=[
                            ToolParameter(
                                name="inputs",
                                type="object",
                                description="Mapping from input variable names to numeric values within bounds.",
                                required=True,
                            )
                        ],
                        input_schema={
                            "type": "object",
                            "properties": {
                                "inputs": {
                                    "type": "object",
                                    "description": "Mapping from input variable names to numeric values within bounds.",
                                    "additionalProperties": {"type": "number"},
                                }
                            },
                            "required": ["inputs"],
                        },
                        handler=self._handle_experiment,
                    )
                )
            else:
                registry.register(
                    NativeTool(
                        name="observe",
                        description="Reveal the next pre-sampled experimental observation (inputs and output y).",
                        parameters=[
                            ToolParameter(
                                name="step",
                                type="integer",
                                description="Optional observation step index (1-based). Ignored; advances sequentially.",
                                required=False,
                            )
                        ],
                        handler=self._handle_observe,
                    )
                )

            registry.register(
                NativeTool(
                    name="fit",
                    description=(
                        "Fit free parameters of a symbolic Python math expression strictly against "
                        "the observations collected so far."
                    ),
                    parameters=[
                        ToolParameter(
                            name="expression",
                            type="string",
                            description="Candidate symbolic mathematical expression for y.",
                            required=True,
                        )
                    ],
                    handler=self._handle_fit,
                )
            )
            registry.register(
                NativeTool(
                    name="submit_model",
                    description=(
                        "Submit the final discovered symbolic mathematical expression for hidden "
                        "verification grading. Requires exhausting the full observation budget first."
                    ),
                    parameters=[
                        ToolParameter(
                            name="expression",
                            type="string",
                            description="Final symbolic mathematical expression for y.",
                            required=True,
                        )
                    ],
                    handler=self._handle_submit_model,
                )
            )
            return registry

        @staticmethod
        def _parse_world_payload(context: dict[str, Any]) -> tuple[PhysicalWorld | None, dict[str, Any]]:
            raw_answer = context.get(ANSWER_KEY)
            if raw_answer is None:
                return None, {}
            if isinstance(raw_answer, str):
                try:
                    answer_dict = json.loads(raw_answer)
                except ValueError as exc:
                    raise ValueError(f"Unparseable {ANSWER_KEY!r} payload: {exc}") from exc
            elif isinstance(raw_answer, dict):
                answer_dict = raw_answer
            else:
                raise ValueError(f"{ANSWER_KEY!r} must be a JSON string or dict, got {type(raw_answer).__name__}")
            if not isinstance(answer_dict, dict):
                raise ValueError(f"{ANSWER_KEY!r} must decode to a dict, got {type(answer_dict).__name__}")
            return PhysicalWorld.from_dict(answer_dict), answer_dict

        def _reset_single(
            self,
            prompt: str | list[dict[str, str]],
            context: dict[str, Any] | None = None,
        ) -> Trajectory:
            traj = super()._reset_single(prompt, context)
            ctx = context or {}
            world, answer_dict = self._parse_world_payload(ctx)
            if world is None:
                traj.info["_missing_answer"] = True
                return traj

            replay_obs = ctx.get("replay_observations") or answer_dict.get("replay_observations")
            episode_seed = int(ctx.get("eval_seed", ctx.get("seed", self.seed)))
            episode = DiscoveryEpisode(
                world=world,
                mode=self.mode,
                budget=self.budget,
                fit_budget=self.fit_budget,
                objective=self.objective,
                use_discovery_progress=self.use_discovery_progress,
                progress_lambda=self.progress_lambda,
                seed=episode_seed,
                replay_observations=replay_obs,
            )
            traj.info["_episode"] = episode
            traj.info[EPISODE_SLICES_KEY] = {
                "mode": self.mode,
                "family": world.domain,
            }
            return traj

        def _active_episode(self, tool_name: str) -> tuple[Trajectory, DiscoveryEpisode]:
            trajectory = self.active_trajectory()
            if trajectory is None:
                raise ValueError(f"{tool_name} called outside an active episode binding.")
            episode: DiscoveryEpisode | None = trajectory.info.get("_episode")
            if episode is None:
                self._uncount_tool_call(trajectory, tool_name)
                raise ToolCallRefused(f"{tool_name}: episode has no world payload.")
            return trajectory, episode

        def _dispatch_episode_tool(
            self, tool_name: str, arguments: dict[str, Any]
        ) -> tuple[Trajectory, DiscoveryEpisode, str]:
            trajectory, episode = self._active_episode(tool_name)
            output, tool_error, _ = episode.execute_tool(tool_name, arguments)
            if tool_error:
                self._uncount_tool_call(trajectory, tool_name)
                try:
                    err_msg = json.loads(output).get("error", output)
                except ValueError:
                    err_msg = output
                raise ToolCallRefused(err_msg)
            return trajectory, episode, output

        def _handle_experiment(self, inputs: dict[str, Any]) -> str:
            _, _, output = self._dispatch_episode_tool("experiment", {"inputs": inputs})
            return output

        def _handle_observe(self, step: int | None = None) -> str:
            args = {} if step is None else {"step": step}
            _, _, output = self._dispatch_episode_tool("observe", args)
            return output

        def _handle_fit(self, expression: str) -> str:
            _, _, output = self._dispatch_episode_tool("fit", {"expression": expression})
            return output

        def _handle_submit_model(self, expression: str) -> str:
            trajectory, episode, output = self._dispatch_episode_tool(
                "submit_model", {"expression": expression}
            )
            trajectory.info["submitted_expr"] = episode.submitted_expr
            trajectory.info[COMPLETED_KEY] = True
            return output

        def _step_single(
            self,
            trajectory: Trajectory,
            action: str,
            context: dict[str, Any] | None = None,
        ) -> StepOutcome:
            outcome = super()._step_single(trajectory, action, context)
            info = outcome.trajectory.info
            if SANDBOX_FAULT_KEY in info:
                return outcome
            episode: DiscoveryEpisode | None = info.get("_episode")
            if (episode is not None and episode.done) or (
                self._exhausted_tool_cap(outcome.trajectory, "submit_model") is not None
            ):
                info[COMPLETED_KEY] = True
                return outcome._replace(done=True)
            if outcome.done and not outcome.truncated and episode is not None:
                # Model emitted plain text without calling a tool (e.g. wrote submit_model in prose).
                # Nudge it to use the tool interface if turns remain.
                if outcome.trajectory.num_turns < self.max_turns:
                    info[COMPLETED_KEY] = False
                    rem = episode.budget - episode.experiments_used
                    if rem > 0:
                        nudge = (
                            f"Plain-text responses do not execute actions. You still have {rem} "
                            f"observation(s) left. Call `{self.experiment_tool_name}` via tool calling."
                        )
                    else:
                        nudge = (
                            "Plain-text responses are not graded. Call the `submit_model` tool "
                            "with your final symbolic `expression` string to finish."
                        )
                    outcome.trajectory.messages.append(Message.user(nudge))
                    return outcome._replace(done=False)
                return outcome._replace(done=True, truncated=True)
            return outcome

        def _final_answer(self, trajectory: Trajectory) -> str | None:
            return trajectory.info.get("submitted_expr")

        def _scoring_reference(self, trajectory: Trajectory) -> None:
            return None

        def _grade_episode(
            self,
            trajectory: Trajectory,
            context: dict[str, Any] | None = None,
        ) -> EpisodeGrade:
            if trajectory.info.get("_missing_answer"):
                return self._null_answer_grade(trajectory)

            episode: DiscoveryEpisode | None = trajectory.info.get("_episode")
            if episode is None:
                return self._invalid_grade(trajectory, "Missing DiscoveryEpisode state in trajectory.info")

            result = episode.grade()
            trajectory.info["final_skill"] = float(result.final_skill)
            trajectory.info["mean_intermediate_skill"] = float(result.mean_intermediate_skill)
            trajectory.info["valid_submission"] = bool(result.valid_submission)
            trajectory.info["structural_recovery"] = bool(result.structural_recovery)
            trajectory.info["experiments_used"] = int(result.experiments_used)
            trajectory.info["fit_calls_used"] = int(result.fit_calls_used)
            trajectory.info["submitted_expr"] = result.submitted_expr

            return EpisodeGrade(
                objective=float(result.objective_score),
                shaping={"discovery_progress": float(result.discovery_progress_shaping)},
            )

        def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
            metrics = super().rollout_metrics(trajectory)
            info = trajectory.info
            metrics["outcome/final_skill"] = float(info.get("final_skill", 0.0))
            metrics["outcome/intermediate_skill"] = float(info.get("mean_intermediate_skill", 0.0))
            metrics["outcome/valid_submission"] = 1.0 if info.get("valid_submission") else 0.0
            metrics["outcome/structural_recovery"] = 1.0 if info.get("structural_recovery") else 0.0
            metrics[SOLVE_RATE_KEY] = 1.0 if info.get("structural_recovery") else 0.0
            metrics["episode/experiments_used"] = float(
                info.get("experiments_used", self._tool_calls_made(trajectory, self.experiment_tool_name))
            )
            metrics["episode/fit_calls_used"] = float(
                info.get("fit_calls_used", self._tool_calls_made(trajectory, "fit"))
            )
            return metrics

else:

    class NewtonDiscoveryEnvironment:  # type: ignore[no-redef]
        """Placeholder raising a clear ImportError when Halo is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_halo()


def register_newton_environment() -> None:
    """Register `newton_discovery` in Halo's environment registry."""
    _require_halo()
    register_environment(
        "newton_discovery",
        lambda env_config: NewtonDiscoveryEnvironment(**env_config),
        override=True,
    )


register_newton_environments = register_newton_environment
