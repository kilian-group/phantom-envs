#!/usr/bin/env bash
# Train Qwen3.5-2B with thinking on as a search agent in PhantomWiki (Hops), then evaluate it on BrowseComp-Plus.
# The agent is pi with bash and a search tool, in a bubblewrap sandbox. It is told its budget of 50 turns, and
# writes its answer to a file. Runs on one 8xH100 node: training takes about 3 days.
#
# Training stops at step 120, the checkpoint we report. The warmup is pinned to our run's 38 steps, which was
# planned for a full epoch. The BrowseComp-Plus judge is an LLM on OpenRouter: set OPENROUTER_API_KEY in .env.
#
# Usage, from the repo root after the installation in README.md, including the sandbox image (set CUDA_HOME
# in .env: training compiles Qwen3.5's kernels with nvcc):
#   bash examples/train_pi_qwen35-2b-think.sh [<override>]...    # overrides go to training, e.g. trainer.seed=2
#   CKPT=<run>/exports/global_step_<N>/policy bash examples/train_pi_qwen35-2b-think.sh   # the eval only
#
# Data dirs that are already built are reused. The eval goes to out__eval=browsecomp-plus__pi_qwen35-2b-think/.
set -euo pipefail

MODEL=Qwen/Qwen3.5-2B
CONFIG=scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml
ENV_DIR=data/envs/pw
BCPLUS_DIR=data/browsecomp-plus
GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

if [ -f .env ]; then
    set -a
    source .env
    set +a
fi
if [ -z "${SANDBOX_ROOTFS:-}" ]; then
    echo "Build the sandbox image (see Installation in README.md) and set SANDBOX_ROOTFS in .env" >&2
    exit 1
fi

# 1. Data: the pw environment as terminal parquets and its e5 index, which the search tool reads in training
[ -f $ENV_DIR/corpus.jsonl ] || uv run phantom_envs generate --preset pw --output_dir $ENV_DIR --overwrite
[ -f $ENV_DIR/terminal/train.parquet ] || uv run python scripts/skyrl/prepare_data.py --data_dir $ENV_DIR --env terminal
[ -f $ENV_DIR/e5_Flat.index ] || uv run --with faiss-cpu==1.12.0 python -m phantom_envs.retriever.build_index \
    --data_dir $ENV_DIR
# Validation during training: the first 500 of the validation questions
VAL=$ENV_DIR/terminal/validation_500.parquet
[ -f $VAL ] || uv run python -c "
import pandas as pd
pd.read_parquet('$ENV_DIR/terminal/validation.parquet').head(500).to_parquet('$VAL')"

# BrowseComp-Plus: its questions and corpus, and the benchmark's own Qwen3-Embedding-8B index
if [ ! -f $BCPLUS_DIR/qwen3-8b_Flat.index ]; then
    uv run python scripts/benchmarks/browsecomp_plus/prepare.py --data_dir $BCPLUS_DIR
    uv run hf download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*" \
        --local-dir $BCPLUS_DIR/official
    uv run --with faiss-cpu==1.12.0 python scripts/benchmarks/browsecomp_plus/import_index.py \
        --shards "$BCPLUS_DIR/official/qwen3-embedding-8b/corpus.shard*.pkl" --data_dir $BCPLUS_DIR
fi
[ -f $BCPLUS_DIR/terminal/validation.parquet ] || uv run python scripts/skyrl/prepare_data.py \
    --data_dir $BCPLUS_DIR --env terminal

# 2. Train on every GPU: 120 steps of 128 questions x 8 rollouts. The model config evaluates on the
# validation questions and exports the policy every 20 steps.
if [ -z "${CKPT:-}" ]; then
    # Every rollout in a batch runs its own pi at once, and each holds open files and sockets
    ulimit -n "$(ulimit -Hn)"
    CUDA_VISIBLE_DEVICES=$GPUS bash scripts/skyrl/launch_skyrl.sh train terminal $ENV_DIR --search=e5 \
        --config $CONFIG \
        --run_dir examples \
        "data.val_data=[$VAL]" \
        trainer.max_training_steps=120 \
        trainer.policy.optimizer_config.num_warmup_steps=38 \
        "$@"
    RUN=$(ls -td "${RUN_BASE_DIR:-.}/examples/pw/$MODEL/grpo/$USER"/*/ | head -1)
    CKPT=${RUN}exports/global_step_120/policy
fi

# 3. Evaluate the trained model on all 830 BrowseComp-Plus questions, 200 at a time on every GPU. eval.sh
# prints its evidence recall and its accuracy by the LLM judge.
CUDA_VISIBLE_DEVICES=$GPUS bash scripts/benchmarks/browsecomp_plus/eval.sh --model "$CKPT" --config $CONFIG \
    --tag pi_qwen35-2b-think --concurrency 200
