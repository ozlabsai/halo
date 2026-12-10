# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: none
- Team lead: `@GuyNachshon`
- Branch of the public fork that holds the final code: `newton-rl`
- Writeup: https://huggingface.co/spaces/OzLabs/newton-rl
- X post: https://x.com/guyTheWiser/status/2131111633812677016

## What changed and why

We add `NewtonDiscoveryEnvironment` (`newton_rl/halo_env.py`), a multi-turn Halo `NativeToolUseEnvironment` for active scientific discovery across 110 anonymized noisy physical laws (14 domains; 99 MIT NewtonBench templates + 11 coupled fluid-drag/screened-force templates, with 4 domains held out for zero-shot structural generalization). An agent probes a hidden world with `experiment(inputs)` under a strict budget `B`, tests candidate formulas with `fit(expression)`, and submits a final law with `submit_model(expression)` graded by a deterministic zero-`eval` AST + multi-start `least_squares` verifier on 64 hidden verification points (48 Sobol in-domain + 16 ±20% extrapolation). Fine-tuning `unsloth/gpt-oss-20b-BF16` with Halo 1.3.0 environmental GRPO (`configs/newton_rl/e1_active_main.yaml`, LoRA `r=32`, KL-free DAPO + R3 routing replay, 128 steps = 512 unique worlds sampled from a 768-world pool in `OzLabs/newton-rl-bundle`, `lr=1e-5`) roughly doubles discovery accuracy on unseen physical laws with zero general-capability regression.

## Result

Headline metric: mean predictive skill `R0 = clip(1 - NMSE, 0, 1)` on 40 completely unseen-structure physics worlds (`newton_rl/datasets/test_structural_halo.jsonl`, `B=8`, `self_selected`, 3 seeds = 120 episodes) on 1× NVIDIA H200 (`vllm-0.32.0-1.3.0`, `temperature=0.7`, `reasoning_effort=low`, `max_tokens=2048`): **0.2855** (base) → **0.5161** (`E1`, +80.8%, `p < 0.0001`).

- `structural_holdout B=8 self_selected`: `0.2855` → `0.5161` (`p < 0.0001`)
- `structural_holdout B=4 self_selected`: `0.1977` → `0.3373` (`p = 0.0060`)
- `structural_holdout B=2 self_selected`: `0.1003` → `0.1002` (flat at minimal budget)
- `in_dist B=8 self_selected`: `0.2071` → `0.4900` (`+136.5%`, `p < 0.0001`)
- `in_dist B=4 self_selected`: `0.1259` → `0.2714` (`+115.5%`, `p = 0.0020`)
- `in_dist B=2 self_selected`: `0.1390` → `0.1111` (slowdown at `B=2`)
- `structural_holdout B=8 random`: `0.3612` → `0.4070`
- `structural_holdout B=4 random`: `0.2254` → `0.2759`
- `in_dist B=8 random`: `0.2066` → `0.3410`
- `in_dist B=4 random`: `0.1359` → `0.2375`
- `general_capability_60_items`: `0.9500` (57/60) → `0.9500` (57/60, **0.0% regression**)

Cross-Replay causal check (`8,640` episodes across `B0`, passive `B1`, active `E1`, progress-shaped `E2`): feeding `E1`'s `B=8` experiments to passive `B1` reaches **0.6281** (+120.0% over base, `p < 0.0001`) on unseen physics, revealing an Experimentalist–Theorist trade-off between `E1` (stronger acquisition at `B=8`) and `B1` (stronger symbolic induction: `0.3947` vs `0.2759` on `B=4 random`, `p_holm = 0.030`).

## How to reproduce

```bash
bash scripts/newton_rl/eval_standalone.sh OzLabs/newton-rl E1 /tmp/newton_rl_eval_e1
```

Needs 1× NVIDIA H200 running Halo's `vllm-0.32.0-1.3.0` image; takes ~12 minutes (starts local vLLM on port 8000, evaluates all 1,080 discovery episodes + 60 general-capability items, and shuts down vLLM cleanly on exit). Training command: `torchrun --nproc_per_node=1 scripts/newton_rl/train_newton_grpo.py configs/newton_rl/e1_active_main.yaml --rollout_server_url=http://vllm:8000 --attn_implementation=eager --reset_sinks=false --report_to=none`.

## What it builds on

- White Circle Halo 1.3.0 (https://github.com/whitecircle-ai/halo)
- `unsloth/gpt-oss-20b-BF16` (https://huggingface.co/unsloth/gpt-oss-20b-BF16)
- NewtonBench equation templates (MIT License, arXiv:2510.07172)

## Limits

- Exact symbolic recovery (SymPy equivalence) remains low (`0-5%`) at 4% sensor noise and `B <= 8`; gains are primarily in predictive accuracy (`R0`) and valid submission completion (`83.3% -> 91.7%` on `structural_holdout B=8 self_selected`).
- At minimal budget `B=2`, `E1` does not improve over base (`0.1111` vs `0.1390` `in_dist`; `0.1002` vs `0.1003` `structural_holdout`).
- Active RL (`E1`) trades off passive curve-fitting accuracy relative to passive RL (`B1`) on `structural_holdout B=4 random` (`0.2759` vs `0.3947`, `p_holm = 0.030`).
- Adding dense discovery-progress shaping (`E2`) raised `B=8` unseen discovery to `0.5623` but caused a `-5.0%` drop on general capability (`90.0%`), failing Halo's `< 3%` general-capability gate.

## Acknowledgment

- Rules read and accepted by: `@GuyNachshon`, 2026-12-08
