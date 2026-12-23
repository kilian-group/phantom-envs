#!/usr/bin/env bash
# Evaluate a search agent on BrowseComp in DR Tulu 2's harness, searching the live web with Parallel in place
# of Serper and Jina Reader and with our eval's leak filters, then score its answers with our LLM judge.
#
# Usage, from the repo root:
#
#   bash third_party/dr_tulu2/eval_browsecomp.sh --model allenai/DR-Tulu2-4B --tag <run name>
#
# Options:
#   --questions <n>      evaluate the first n questions (default: all 1,266)
#   --concurrency <n>    episodes at once (default: 16 per GPU, as DR Tulu 2's eval runs)
#   --search_mode <m>    Parallel's search mode: turbo, fast, basic or advanced (default: fast)
#   --port <port>        vLLM's port; the search service takes the next one (default: 18300)
#   --name <name>        the model's folder name (default: a slug of the model, then __harness=dr-tulu2)
#
# Outputs, in a folder per model, so that several models can share a tag:
#   out__eval=browsecomp__<tag>/model=<model>__harness=dr-tulu2/run/              DR Tulu 2's trajectories
#   out__eval=browsecomp__<tag>/model=<model>__harness=dr-tulu2/web_usage.jsonl   each search and page read
#   out__eval=browsecomp__<tag>/model=<model>__harness=dr-tulu2/judged.jsonl      the judge's verdicts
#   out__eval=browsecomp__<tag>/model=<model>__harness=dr-tulu2/summary.json      accuracy, calls and cost
#
# Needs DR Tulu 2's client and services envs (README.md beside this script) as DRTULU2_CLIENT_PYTHON and
# DRTULU2_SERVICES_PYTHON in .env, data/browsecomp (scripts/benchmarks/browsecomp/prepare.py), and
# PARALLEL_API_KEY and OPENROUTER_API_KEY in .env.
set -euo pipefail

SCRIPT_DIR=third_party/dr_tulu2
# Our BrowseComp eval's filters: no page of a host in this list, and no page that quotes one of the questions
BLOCKLIST=scripts/benchmarks/browsecomp/blocklist.txt
QUESTIONS=data/browsecomp/tasks/validation.jsonl
EPISODES_PER_GPU=16
USAGE="Usage: bash $SCRIPT_DIR/eval_browsecomp.sh --model <model> --tag <run name> [--questions <n>] \
[--concurrency <n>] [--search_mode <m>] [--port <port>] [--name <name>]"

model="" tag="" questions=1266 concurrency="" search_mode=fast port=18300 name=""
while [ $# -gt 0 ]; do
    case $1 in
        --model) model=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        --questions) questions=$2; shift 2 ;;
        --concurrency) concurrency=$2; shift 2 ;;
        --search_mode) search_mode=$2; shift 2 ;;
        --port) port=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done
[ -n "$model" ] && [ -n "$tag" ] || { echo "$USAGE" >&2; exit 1; }

if [ -f .env ]; then
    set -a
    source .env
    set +a
fi
for key in DRTULU2_CLIENT_PYTHON DRTULU2_SERVICES_PYTHON PARALLEL_API_KEY OPENROUTER_API_KEY; do
    [ -n "${!key:-}" ] || { echo "Set $key in .env (see $SCRIPT_DIR/README.md)" >&2; exit 1; }
done
mkdir -p logs
# The GPUs in CUDA_VISIBLE_DEVICES, or all of them: vLLM runs one engine on each
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"

run_name=browsecomp__$tag
model_slug=${name:-$(uv run --no-sync python -c "from phantom_envs.runs import compact_model_slug; import sys; print(compact_model_slug(sys.argv[1]))" "$model")__harness=dr-tulu2}
model_dir=$(pwd)/out__eval=$run_name/model=$model_slug
[ ! -e "$model_dir/run" ] || { echo "$model_dir/run exists: remove it or choose another tag" >&2; exit 1; }
mkdir -p "$model_dir"
service_port=$((port + 1))

# The search and terminal service; the terminal runs rg, pandoc and xsv from the services env's bin/
PYTHONPATH=$(pwd)/src PATH=$(dirname "$DRTULU2_SERVICES_PYTHON"):$PATH \
    PARALLEL_BLOCKLIST=$BLOCKLIST PARALLEL_QUESTIONS=$QUESTIONS PARALLEL_SEARCH_MODE=$search_mode \
    PARALLEL_USAGE_LOG=$model_dir/web_usage.jsonl DRTULU2_TERMINAL_REGISTRY=sqlite:///$(pwd)/logs/$run_name.terminal.sqlite3 \
    "$DRTULU2_SERVICES_PYTHON" -m uvicorn parallel_web_service:create_app --factory --app-dir $SCRIPT_DIR \
    --host 127.0.0.1 --port $service_port > "logs/$run_name.service.log" 2>&1 &
service_pid=$!
# The model, with DR Tulu 2's vLLM settings (their serve.sh); their client calls /inference/v1/generate,
# which vLLM serves only with --enable-scale-out
VLLM_USE_TRITON_FLASH_ATTN=1 uv run --no-sync vllm serve "$model" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --seed 0 --dtype bfloat16 --max-model-len 262144 --gpu-memory-utilization 0.85 \
    --data-parallel-size ${#gpus[@]} --api-server-count ${#gpus[@]} --enable-prefix-caching --language-model-only \
    --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --attention-backend FLASH_ATTN --enable-scale-out > "logs/$run_name.vllm.log" 2>&1 &
vllm_pid=$!
trap 'kill $vllm_pid $service_pid 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$service_port/health" > /dev/null; do
    kill -0 $service_pid 2>/dev/null || { echo "The search service exited; see logs/$run_name.service.log" >&2; exit 1; }
    sleep 2
done
until curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; do
    kill -0 $vllm_pid 2>/dev/null || { echo "vLLM exited; see logs/$run_name.vllm.log" >&2; exit 1; }
    sleep 10
done

echo "== $run_name: $model, at $(date +%T)"
limit=()
[ "$questions" = 1266 ] || limit=(--limit "$questions")
"$DRTULU2_CLIENT_PYTHON" -m drtulu2.eval.generate --benchmark browsecomp --model "$model" \
    --model-url "http://127.0.0.1:$port" --search-url "http://127.0.0.1:$service_port" --output "$model_dir/run" \
    --concurrency "${concurrency:-$((EPISODES_PER_GPU * ${#gpus[@]}))}" "${limit[@]}" > "logs/$run_name.generate.log" 2>&1
kill $vllm_pid $service_pid 2>/dev/null || true

# The episodes in our judge's shape, our judge's verdicts, then the summary with the accuracy
"$DRTULU2_CLIENT_PYTHON" $SCRIPT_DIR/score.py --model_dir "$model_dir" > /dev/null
uv run --no-sync python scripts/benchmarks/judge.py --benchmark browsecomp --eval_dump "$model_dir/browsecomp.jsonl" \
    --out "$model_dir/judged.jsonl" | tail -1
"$DRTULU2_CLIENT_PYTHON" $SCRIPT_DIR/score.py --model_dir "$model_dir"
