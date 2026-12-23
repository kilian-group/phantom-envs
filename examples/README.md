# Examples

Each script generates its training data, trains a model with RL, and evaluates it. Run them from the repo
root after the [installation](../README.md#installation); each script's header lists what else it needs.

```bash
# Data, training and evals
bash examples/train_pi_search_qwen35-9b.sh
# Evals only, of a checkpoint you trained
CKPT=<run>/exports/global_step_<N>/policy bash examples/train_pi_search_qwen35-9b.sh
```

## Terminal style training

The agent works in a terminal: each episode runs in its own sandbox, and the agent writes its answer to
`/app/output.md`. It runs in one of three harnesses:

- **pi + bash + search**: [pi](https://pi.dev) with bash and a search tool over MCP. The articles are not
  on disk, so the agent searches for them.
- **pi + bash**: pi with bash only. The articles are files, and the agent finds them with `grep`, `cat`
  and the like.
- **ShellSim + bash**: a coding agent with a bash tool in a ShellSim sandbox, over the articles as files.

[train_pi_qwen35-2b-think.sh](train_pi_qwen35-2b-think.sh) evaluates on BrowseComp-Plus, as in the
[main README](../README.md#results-on-browsecomp-plus). The others evaluate the base and trained models as
the same agent on six real-world multi-hop QA benchmarks: HotpotQA, 2WikiMultiHopQA, MuSiQue, SynthRM,
SynthSM and FRAMES. Average F1 over the six:

| Model | F1 | Training |
|---|---|---|
| **pi + bash + search over MCP** | | |
| Qwen3.5-9B | 56 | |
| [Qwen3.5-9B + PhantomEnvs](train_pi_search_qwen35-9b.sh) | 65 | 9 h on 8xH100 |
| **pi + bash** | | |
| Qwen3.5-9B | 46 | |
| [Qwen3.5-9B + PhantomEnvs](train_pi_qwen35-9b.sh) | 62 | 15 h on 8xH100 |
| Qwen4-Max | 69 | |
| Inkling 2 Small | 65 | |
| [Inkling 2 Small + PhantomEnvs](train_inkling_tinker.sh) | 75 | 6 h, ~$145 with Tinker |
| **ShellSim + bash** | | |
| Qwen3.5-9B | 50 | |
| [Qwen3.5-9B + PhantomEnvs](train_shell_qwen35-9b.sh) | 63 | 11 h on 8xH100 |
| Qwen4-Max | 65 | |

The trained Qwen3.5-9B agents are competitive with Qwen4-Max, a 2.4T-parameter model about 270 times
their size.

To evaluate a checkpoint on one of these benchmarks by hand, build the benchmark's data dir
(`scripts/benchmarks/`; see [reproduce_paper/README.md](../reproduce_paper/README.md)), then run the same
agent over it with the Qwen3-Embedding-4B index. The results above used 20 turns and a 32K-token input,
which the commands set: the eval defaults are 50 turns and a 248K-token input.

```bash
uv run python scripts/skyrl/prepare_data.py --data_dir data/hp500 --env terminal
uv run --with faiss-cpu==1.12.0 python -m phantom_envs.retriever.build_index --data_dir data/hp500 --encoder qwen3-4b
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/skyrl/launch_skyrl.sh eval terminal data/hp500 --search=qwen3-4b \
    --config scripts/skyrl/configs/models/Qwen3.5-9B.yaml \
    trainer.policy.model.path=<run>/exports/global_step_100/policy \
    generator.max_turns=20 generator.max_input_length=32768 \
    --out_dir=out__eval=hp500__pi_search
uv run python scripts/score_trajectories.py --eval_dir out__eval=hp500__pi_search --data_source hp500
```

## Evaluating on BrowseComp-Plus

[BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) asks BrowseComp's questions over a
fixed corpus of web pages, so its evals need no web search. Download the benchmark and its own
Qwen3-Embedding-8B index, and write its questions as parquets:

```bash
uv run python scripts/benchmarks/browsecomp_plus/prepare.py --data_dir data/browsecomp-plus
uv run hf download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*" \
    --local-dir data/browsecomp-plus/official
uv run --with faiss-cpu==1.12.0 python scripts/benchmarks/browsecomp_plus/import_index.py \
    --shards "data/browsecomp-plus/official/qwen3-embedding-8b/corpus.shard*.pkl" \
    --data_dir data/browsecomp-plus
uv run python scripts/skyrl/prepare_data.py --data_dir data/browsecomp-plus --env terminal
```

Then evaluate a checkpoint, or the base model with `--model Qwen/Qwen3.5-2B`. The LLM judge runs on
OpenRouter: set `OPENROUTER_API_KEY` in `.env` first.

```bash
bash scripts/benchmarks/browsecomp_plus/eval.sh --model <run>/exports/global_step_120/policy \
    --config scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml --tag my-run
```

`eval.sh` prints how much of the questions' evidence the agent's searches found, and its accuracy.

## Search-R1 style training

The agent answers in plain text, with no sandbox. It calls the search tool by writing a query between tags,
and the retrieved articles come back into its context, as in
[Search-R1](https://github.com/PeterGriffinJin/Search-R1). Training reads the retriever's index directly:
build it, write the questions as parquets, and train.

```bash
uv run --with faiss-cpu==1.12.0 python -m phantom_envs.retriever.build_index --data_dir data/envs/pw
uv run python scripts/skyrl/prepare_data.py --data_dir data/envs/pw
bash scripts/skyrl/launch_skyrl.sh train e5 data/envs/pw
```

The launcher starts the retrieval server, then trains with the Megatron backend of SkyRL on every GPU in
`CUDA_VISIBLE_DEVICES` (default: all), and saves checkpoints under `$RUN_BASE_DIR`. The default config
(`scripts/skyrl/configs/base.yaml`) trains Qwen2.5-3B-Instruct, and we tuned it for 2 B200s. Model configs
in `scripts/skyrl/configs/models/` and overrides stack on top:

```bash
bash scripts/skyrl/launch_skyrl.sh train e5 data/envs/pw \
    --config scripts/skyrl/configs/models/Llama-3.2-3B-Instruct.yaml \
    trainer.seed=2
```

To evaluate, build the Qwen3-Embedding-4B index and pass it in place of e5. Our trained checkpoints are
on Hugging Face:
[`kilian-group/PhantomEnvs-Qwen2.5-3B-Instruct`](https://huggingface.co/kilian-group/PhantomEnvs-Qwen2.5-3B-Instruct)
and [`kilian-group/PhantomEnvs-Qwen2.5-7B-Instruct`](https://huggingface.co/kilian-group/PhantomEnvs-Qwen2.5-7B-Instruct).
For your own runs, pass `trainer.policy.model.path=<run>/exports/global_step_<N>/policy`.

```bash
uv run --with faiss-cpu==1.12.0 python -m phantom_envs.retriever.build_index --data_dir data/envs/pw \
    --encoder qwen3-4b
bash scripts/skyrl/launch_skyrl.sh eval qwen3-4b data/envs/pw \
    trainer.policy.model.path=kilian-group/PhantomEnvs-Qwen2.5-3B-Instruct \
    generator.max_turns=20 generator.max_input_length=32768 \
    --out_dir=out__eval=pw
uv run python scripts/score_trajectories.py --eval_dir out__eval=pw --data_source pw
```

[train_pw_qwen3-30b.sh](train_pw_qwen3-30b.sh) trains Qwen3-30B-A3B this way. Average F1 over the six
benchmarks:

| Model | F1 | Training |
|---|---|---|
| Qwen3-30B-A3B | 46 | |
| [Qwen3-30B-A3B + PhantomEnvs](train_pw_qwen3-30b.sh) | 56 | 40 h on 8xH100 |
