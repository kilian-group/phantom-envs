#!/usr/bin/env bash
# Evaluate a search agent on BrowseComp-Plus, then score how much evidence its searches found and, with an
# LLM judge, how many questions it answered right.
#
# Usage, from the repo root:
#
#   # A checkpoint or a HuggingFace model, served by vLLM in a SkyRL eval
#   bash scripts/benchmarks/browsecomp_plus/eval.sh --model <checkpoint dir or HF id> \
#       --config scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml --tag <run name>
#
#   # A model served by OpenRouter (scripts/eval_api.py)
#   bash scripts/benchmarks/browsecomp_plus/eval.sh --api_model <OpenRouter model> --tag <run name>
#
#   # A model sampled through the Tinker API (scripts/tinker/eval.py)
#   bash scripts/benchmarks/browsecomp_plus/eval.sh --tinker_model <Tinker model> \
#       --config scripts/tinker/configs/models/Inkling-2-Mini.yaml --tag <run name>
#
# Options:
#   --config <yaml>      the model's config, SkyRL's for --model and Tinker's for --tinker_model; repeat for more
#   --questions <n>      evaluate the first n questions (default: all 830)
#   --concurrency <n>    episodes at once (default: 16 for --api_model, 128 otherwise)
#   --judge <model>      the judge, as OpenRouter names it (default: scripts/benchmarks/judge.py's)
#   --name <name>        the model's folder, model=<name> (default: a slug of the model); tells a Tinker
#                        checkpoint (-- checkpoint=tinker://...) apart from its base model
#   -- <arguments>       passed to the runner last, so they win over this script's settings: SkyRL or
#                        Tinker settings in dot notation, or eval_api.py options such as --reasoning on
#
# Outputs, in a folder per model, so that several models can share a tag:
#   out__eval=browsecomp-plus__<tag>/model=<model>/                the episodes, one row each
#   out__eval=browsecomp-plus__<tag>/model=<model>/recall.jsonl    each episode's evidence recall
#   out__eval=browsecomp-plus__<tag>/model=<model>/judged.jsonl    the judge's verdict on each episode
#   logs/browsecomp-plus__<tag>.search.jsonl                       every search the retriever answered
#
# Needs data/browsecomp-plus with its qwen3-8b index (prepare.py, then import_index.py) and, for --model, its
# terminal parquets (scripts/skyrl/prepare_data.py --env terminal); SANDBOX_ROOTFS and OPENROUTER_API_KEY in
# .env, and TINKER_API_KEY for --tinker_model.
set -euo pipefail

SCRIPT_DIR=scripts/benchmarks/browsecomp_plus
DATA_DIR=data/browsecomp-plus
# The agent is pi with bash and a search tool, in a bubblewrap sandbox. Each search returns the top 5
# documents of the benchmark's own Qwen3-Embedding-8B index, each cut to its first 512 tokens.
RETRIEVER=qwen3-8b
DOCUMENTS_PER_SEARCH=5
TOKENS_PER_DOCUMENT=512
MAX_TURNS=50
# A 248K-token prompt and an 8K-token turn fill the 256K context of Qwen3.5
MAX_PROMPT_TOKENS=253952
MAX_TOKENS_PER_TURN=8192
# The share of each GPU's memory the policy's vLLM engines take. The encoder of the search tool
# (Qwen3-Embedding-8B, about 16 GB) runs on the first GPU beside an engine, so the engines leave it room.
POLICY_GPU_MEMORY_FRACTION=0.7
CHECKPOINT_CONCURRENCY=128
API_CONCURRENCY=16
TINKER_CONCURRENCY=128
USAGE="Usage: bash $SCRIPT_DIR/eval.sh (--model <model> --config <yaml>... | --api_model <OpenRouter model> \
| --tinker_model <Tinker model> --config <yaml>...) \
--tag <run name> [--questions <n>] [--concurrency <n>] [--judge <model>] [--name <name>] [-- <arguments>...]"

usage_error() {
    echo "$USAGE" >&2
    exit 1
}

model="" api_model="" tinker_model="" tag="" questions=830 concurrency="" judge="" name=""
model_configs=() runner_arguments=()
while [ $# -gt 0 ]; do
    case $1 in
        --model) model=$2; shift 2 ;;
        --api_model) api_model=$2; shift 2 ;;
        --tinker_model) tinker_model=$2; shift 2 ;;
        --config) model_configs+=("$2"); shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        --questions) questions=$2; shift 2 ;;
        --concurrency) concurrency=$2; shift 2 ;;
        --judge) judge=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --) shift; runner_arguments=("$@"); break ;;
        *) usage_error ;;
    esac
done
[ -n "$tag" ] || usage_error
if [ -n "$model" ]; then
    [ -z "$api_model$tinker_model" ] && [ ${#model_configs[@]} -gt 0 ] || usage_error
elif [ -n "$tinker_model" ]; then
    [ -z "$api_model" ] && [ ${#model_configs[@]} -gt 0 ] || usage_error
else
    [ -n "$api_model" ] || usage_error
fi

if [ -f .env ]; then
    set -a
    source .env
    set +a
fi
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "Set OPENROUTER_API_KEY in .env for the judge" >&2
    exit 1
fi
# Every episode runs its own pi, and each holds open files and sockets
ulimit -n "$(ulimit -Hn)"
mkdir -p logs
# The GPUs in CUDA_VISIBLE_DEVICES, or all of them. With --model, the policy runs a vLLM engine on each
# tensor-parallel group of them, and the search tool's encoder shares the first. Otherwise only the
# encoder runs here, on the first.
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"

run_name=browsecomp-plus__$tag
out_dir=$(pwd)/out__eval=$run_name
# The retriever appends a line per search it answers. It answers a query the same way every time, so
# lines from an earlier run of the same tag stay valid, and an API eval that resumes keeps its searches.
search_log=logs/$run_name.search.jsonl
# The model's folder: --name, or a slug of the model as the runners make it (a local checkpoint dir
# taken as its absolute path), passed to them as their --name
model_slug=${name:-$(uv run --no-sync python - "${model:-${api_model:-$tinker_model}}" <<'EOF'
import sys
from pathlib import Path

from phantom_envs.runs import compact_model_slug

model = Path(sys.argv[1])
print(compact_model_slug(str(model.resolve()) if model.is_dir() else sys.argv[1]))
EOF
)}
model_dir=$out_dir/model=$model_slug

#######################################
# Evaluate a checkpoint or HuggingFace model: a SkyRL eval with the retrieval MCP server it starts.
# Globals:
#   Sets eval_dump to the dump of the episodes.
#######################################
evaluate_checkpoint() {
    local config_arguments=() config
    for config in "${model_configs[@]}"; do
        config_arguments+=(--config "$config")
    done
    # One vLLM engine per tensor-parallel group of GPUs, as the model configs set the group's size
    local tensor_parallel_size
    tensor_parallel_size=$(uv run --no-sync python -c "
import sys
from omegaconf import OmegaConf
configs = [OmegaConf.load(path) for path in ['scripts/skyrl/configs/base.yaml', *sys.argv[1:]]]
print(OmegaConf.merge(*configs).generator.inference_engine.tensor_parallel_size)" "${model_configs[@]}")
    # SkyRL evaluates every row of a parquet, so the first questions get a parquet of their own
    local questions_parquet=$(pwd)/$DATA_DIR/terminal/validation_$questions.parquet
    [ -f "$questions_parquet" ] || uv run --no-sync python -c "
import pandas as pd
pd.read_parquet('$DATA_DIR/terminal/validation.parquet').head($questions).to_parquet('$questions_parquet')"

    bash scripts/skyrl/launch_skyrl.sh eval terminal $DATA_DIR "--search=$RETRIEVER" \
        "retriever.topk=$DOCUMENTS_PER_SEARCH" "retriever.snippet_max_tokens=$TOKENS_PER_DOCUMENT" \
        "retriever.search_log=$search_log" \
        "${config_arguments[@]}" \
        "generator.inference_engine.num_engines=$((${#gpus[@]} / tensor_parallel_size))" \
        "generator.inference_engine.gpu_memory_utilization=$POLICY_GPU_MEMORY_FRACTION" \
        "generator.max_turns=$MAX_TURNS" \
        "generator.max_input_length=$MAX_PROMPT_TOKENS" \
        "generator.sampling_params.max_generate_length=$MAX_TOKENS_PER_TURN" \
        "trainer.eval_batch_size=${concurrency:-$CHECKPOINT_CONCURRENCY}" \
        "data.val_data=[$questions_parquet]" \
        "trainer.policy.model.path=$model" \
        "--out_dir=$out_dir" \
        "--name=model=$model_slug" \
        "${runner_arguments[@]}"
    eval_dump=$model_dir/dumped_evals/eval_only/browsecomp_plus.jsonl
}

#######################################
# Start the retrieval MCP server on the first GPU, for a runner that does not start its own. It stops
# when this script exits.
# Globals:
#   Sets search_socket to the Unix socket it listens on.
#######################################
start_search_server() {
    # Each episode's sandbox has no network: it reaches the retrieval server on this Unix socket
    search_socket=/tmp/phantom-mcp-$run_name-$$.sock
    CUDA_VISIBLE_DEVICES=${gpus[0]} uv run --no-sync --with faiss-cpu==1.12.0 \
        python -m phantom_envs.retriever.mcp_server --retriever $RETRIEVER --data_dir $DATA_DIR \
        port=0 "socket=$search_socket" "topk=$DOCUMENTS_PER_SEARCH" "snippet_max_tokens=$TOKENS_PER_DOCUMENT" \
        "search_log=$search_log" > "logs/$run_name.retriever.log" 2>&1 &
    local retriever_pid=$!
    # shellcheck disable=SC2064  # expand now: the trap outlives this function's locals
    trap "kill $retriever_pid 2>/dev/null || true; rm -f '$search_socket'" EXIT
}

#######################################
# Evaluate a model served by OpenRouter: scripts/eval_api.py, with a retrieval MCP server started here.
# Globals:
#   Sets eval_dump to the dump of the episodes.
#######################################
evaluate_api_model() {
    start_search_server
    # eval_api.py waits for the retriever to load its index before the first episode
    uv run --no-sync python scripts/eval_api.py --data_dir $DATA_DIR --model "$api_model" --out_dir "$out_dir" \
        --name "$model_slug" --tools bash+search --mcp_socket "$search_socket" --max_turns $MAX_TURNS \
        --max_input_length $MAX_PROMPT_TOKENS --max_tokens $MAX_TOKENS_PER_TURN \
        --concurrency "${concurrency:-$API_CONCURRENCY}" --limit "$questions" \
        "${runner_arguments[@]}"
    eval_dump=$model_dir/browsecomp_plus.jsonl
}

#######################################
# Evaluate a model sampled through the Tinker API: scripts/tinker/eval.py, with a retrieval MCP server
# started here.
# Globals:
#   Sets eval_dump to the dump of the episodes.
#######################################
evaluate_tinker_model() {
    local config_arguments=() config
    for config in "${model_configs[@]}"; do
        config_arguments+=(--config "$config")
    done
    start_search_server
    # eval.py waits for the retriever to load its index before the first episode
    uv run --no-sync python scripts/tinker/eval.py "${config_arguments[@]}" "env.model_name=$tinker_model" \
        "data_dir=$DATA_DIR" "out_dir=$out_dir" "name=$model_slug" env.tools=bash+search \
        "env.mcp_socket=$search_socket" "env.max_turns=$MAX_TURNS" "env.max_input_length=$MAX_PROMPT_TOKENS" \
        "env.max_tokens=$MAX_TOKENS_PER_TURN" "concurrency=${concurrency:-$TINKER_CONCURRENCY}" \
        "limit=$questions" "${runner_arguments[@]}"
    eval_dump=$model_dir/browsecomp_plus.jsonl
}

echo "== $run_name: ${model:-${api_model:-$tinker_model}}, at $(date +%T)"
if [ -n "$model" ]; then
    evaluate_checkpoint
elif [ -n "$tinker_model" ]; then
    evaluate_tinker_model
else
    evaluate_api_model
fi

uv run --no-sync python $SCRIPT_DIR/measure_recall.py --eval_dump "$eval_dump" --search_log "$search_log" \
    --out "$model_dir/recall.jsonl"
uv run --no-sync python scripts/benchmarks/judge.py --benchmark browsecomp_plus --eval_dump "$eval_dump" \
    --out "$model_dir/judged.jsonl" ${judge:+--judge "$judge"} | tail -1
