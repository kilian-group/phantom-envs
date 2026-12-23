#!/usr/bin/env bash
# Chat with a Phantom model in the pi harness: type a question, and the model searches the web to answer it.
#
# Usage, from the repo root, on a machine with a GPU:
#
#   export PARALLEL_API_KEY=...   # a key for Parallel's Search API (https://parallel.ai)
#   bash scripts/chat.sh kilian-group/Phantom-4B
#
# The first run downloads the model from Hugging Face. vLLM serves it on one GPU, the first in
# CUDA_VISIBLE_DEVICES, and pi opens in this terminal once it is ready; quit pi to stop everything.
#
# Needs bubblewrap and the sandbox image as SANDBOX_ROOTFS in .env (README.md says how to build it).
set -euo pipefail

model=${1:-kilian-group/Phantom-4B}
port=${PORT:-8000}

if [ -f .env ]; then
    set -a
    source .env
    set +a
fi
[ -n "${PARALLEL_API_KEY:-}" ] || { echo "Set PARALLEL_API_KEY to a key for Parallel's Search API" >&2; exit 1; }
[ -n "${SANDBOX_ROOTFS:-}" ] || { echo "Set SANDBOX_ROOTFS in .env (see README.md)" >&2; exit 1; }
mkdir -p logs
search_socket=/tmp/phantom-chat-$$.sock

# The search tool: Parallel's Search API over MCP, on a socket that the sandbox reaches, with the pages cut as
# in training
uv run --no-sync python -m phantom_envs.retriever.mcp_server --retriever web_parallel port=0 \
    "socket=$search_socket" topk=5 snippet_max_tokens=512 snippet_tokenizer=Qwen/Qwen3-Embedding-8B \
    > logs/chat.search.log 2>&1 &
search_pid=$!
# The model, with the tool call and reasoning formats of Qwen3.5
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} uv run --no-sync vllm serve "$model" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --max-model-len 262144 --language-model-only \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    > logs/chat.vllm.log 2>&1 &
vllm_pid=$!
trap 'kill $vllm_pid $search_pid 2>/dev/null || true; rm -f "$search_socket"' EXIT

echo "Starting $model with vLLM (logs/chat.vllm.log). The first run downloads the model."
until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
    kill -0 $vllm_pid 2>/dev/null || { echo "vLLM exited; see logs/chat.vllm.log" >&2; exit 1; }
    sleep 5
done
uv run --no-sync python -m phantom_envs.app.chat --endpoint "http://127.0.0.1:$port/v1" --model "$model" \
    --mcp_socket "$search_socket" --rootfs "$SANDBOX_ROOTFS"
