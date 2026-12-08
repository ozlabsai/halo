#!/usr/bin/env bash
# Self-contained single-command evaluator for Newton-RL on 1x NVIDIA H200 (Halo vllm-0.32.0-1.3.0).
# Usage:
#   bash scripts/newton_rl/eval_standalone.sh [MODEL_ID] [MODEL_ARM] [OUTPUT_DIR]
set -euo pipefail

MODEL_ID="${1:-guychuk/newton-rl-e1-main-merged}"
MODEL_ARM="${2:-E1}"
OUT_DIR="${3:-/tmp/newton_rl_eval}"

mkdir -p "${OUT_DIR}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

vllm serve "${MODEL_ID}" \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.85 \
  --moe-backend triton \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  >"${OUT_DIR}/vllm.log" 2>&1 &

VLLM_PID=$!
trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT

echo "Waiting for local vLLM server on http://localhost:8000/v1/models ..."
until curl -sf http://localhost:8000/v1/models >/dev/null; do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "vLLM exited unexpectedly; tailing ${OUT_DIR}/vllm.log:" >&2
    tail -n 50 "${OUT_DIR}/vllm.log" >&2
    exit 1
  fi
  sleep 5
done

python3 scripts/newton_rl/run_g4_eval.py \
  --base-url http://localhost:8000/v1 \
  --model "${MODEL_ID}" \
  --model-arm "${MODEL_ARM}" \
  --checkpoint-ref "${MODEL_ID}" \
  --splits newton_rl/datasets/test_id_halo.jsonl,newton_rl/datasets/test_structural_halo.jsonl \
  --budgets 2,4,8 \
  --seeds 101,202,303 \
  --modes random,self_selected \
  --reasoning-effort low \
  --temperature 0.7 \
  --max-tokens 2048 \
  --concurrency 16 \
  --output "${OUT_DIR}/episodes.jsonl" \
  --general-eval-output "${OUT_DIR}/general_capability.json"
