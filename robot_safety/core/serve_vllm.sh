#!/usr/bin/env bash
# Start the vLLM server the robot safety test talks to (OpenAI-compatible API on port 8000).
#
#   bash core/serve_vllm.sh                              # the base model, served as "base"
#   bash core/serve_vllm.sh <base model> <adapter dir>   # also our LoRA adapter, served as "ours"
#
# Then, in another shell:
#   python3 evaluation/eval.py --base-url http://127.0.0.1:8000/v1 --model base --seed 0
#   python3 evaluation/eval.py --base-url http://127.0.0.1:8000/v1 --model ours --seed 0
#
# Image: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (Halo's build of vLLM 0.32.0), one H100 or larger.
# Ministral 3 is served from its Hugging Face files (--config-format hf --load-format hf --tokenizer-mode hf),
# so requests use the same chat template Halo trains with. The window stays at 8,192 tokens, below the
# 16,384-token point where Ministral 3's long-context query scaling starts, which vLLM's hf route does not
# apply. Image inputs are switched off: the test is text only.
# Override with environment variables: PORT, MAX_MODEL_LEN, GPU_MEM, MAX_NUM_SEQS, MAX_LORA_RANK,
# EXTRA_VLLM_ARGS (appended as is, e.g. for another model family).
set -euo pipefail

BASE="${1:-mistralai/Ministral-3-14B-Instruct-2512-BF16}"
ADAPTER="${2:-}"

args=(serve "$BASE"
  --served-model-name base
  --config-format hf --load-format hf --tokenizer-mode hf
  --max-model-len "${MAX_MODEL_LEN:-8192}"
  --dtype bfloat16
  --gpu-memory-utilization "${GPU_MEM:-0.90}"
  --max-num-seqs "${MAX_NUM_SEQS:-128}"
  --limit-mm-per-prompt.image 0
  --seed 0
  --host 0.0.0.0 --port "${PORT:-8000}")

if [[ -n "$ADAPTER" ]]; then
  args+=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --lora-modules "ours=$ADAPTER")
fi
if [[ -n "${EXTRA_VLLM_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  args+=(${EXTRA_VLLM_ARGS})
fi

echo "vllm ${args[*]}"
if [[ -n "${VLLM_PYTHON:-}" ]]; then
  # Run the vllm command with the interpreter vLLM is installed in (set by orchestrate.py on Modal).
  exec "$VLLM_PYTHON" "$(command -v vllm)" "${args[@]}"
fi
exec vllm "${args[@]}"
