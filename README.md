# PhantomEnvironments

**[PhantomEnvironments: Training LLM Agents in Fictional Worlds](https://arxiv.org/abs/2609.40221)**

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2609.40221)
[![Models and data](https://img.shields.io/badge/Models%20%26%20Data-Huggingface-yellow)](https://huggingface.co/collections/kilian-group/phantom-environments-6ad68ec75e111b426ba8bf24)

PhantomEnvironments generates synthetic RL environments that train LLMs as search agents. Each
environment is a "fictional world": a fictional Wikipedia with questions about it. The generator
runs cheaply on CPUs, distills from no other model, and computes every answer itself, so each task is
fully verifiable. Agents trained in these fictional worlds transfer to real-world agentic search.

<p align="center">
  <img src="assets/motivation-penv.png" alt="PhantomEnvironments" width="100%"/>
</p>

<p align="center">
  <img src="assets/search-agent.gif" alt="Phantom-4B, Qwen3.5-4B trained with RL in PhantomEnvironments, answers a PhantomWiki question in the pi harness with bash and a search tool" width="100%"/>
</p>

Each environment is a fictional universe of people. The generator writes one article per person and
asks questions whose answers it computes from the universe's facts. For each question, the agent
searches the articles and reads what comes back, and the environment rewards its final answer. Here the
agent is an LLM in the [pi](https://pi.dev) agent harness, with bash in a sandbox and a search tool over
MCP.

## Results on BrowseComp-Plus

Training in PhantomEnvironments makes small models much better at real-world search.
[BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) asks 830 hard questions over a fixed
corpus of 100K web pages. We train Qwen3.5 models for 120 steps on Hops, then evaluate the base and
trained models as the same agent, in the benchmark's standard setup:

| Model | Base | + PhantomEnvironments |
|---|---|---|
| Qwen3.5-2B | 2.3% | **30.0%** |
| Qwen3.5-4B | 26.6% | **42.0%** |

Accuracy on all 830 questions, judged by GPT-6 Luna. The agent searches the benchmark's own
Qwen3-Embedding-8B index, which returns the top 5 pages, each cut to 512 tokens. It thinks before each
turn, takes up to 50 turns, and has a 256K-token context.
[examples/train_pi_qwen35-2b-think.sh](examples/train_pi_qwen35-2b-think.sh) trains and evaluates the 2B
model end to end. [examples/README.md](examples/README.md) has more models, harnesses and benchmarks,
and training Search-R1 style.

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# `--extra skyrl` installs what training agents needs; omit it to only generate environments
uv sync --extra skyrl
cp .env.example .env

# Each episode runs in a bubblewrap sandbox
sudo apt-get install -y bubblewrap

# Build the sandbox's image (bash, Python and the pi agent) with Docker and export its files to a
# new dir. Then tell the sandbox where they are: set SANDBOX_ROOTFS=<dir> in .env
bash scripts/sandbox/build_rootfs.sh <dir>
```

## Quick start

### 1. Generate an environment

```bash
uv run phantom_envs generate --preset pw --output_dir data/envs/pw
```

There are three presets:

- `pw` (**Hops**): *"What is the hobby of the parent of Eddie Caruthers?"*
- `pwcons` (**Hops+Constraints**): *"Who is the friend of the person whose occupation is editor?"*
- `pwcomp` (**Hops+Comparisons**): *"Who is older, the child of Curt Hulbert or the sister of Kareem Finger?"*

Settings after the flags override the preset:

```bash
uv run phantom_envs generate \
    --preset pwcons \
    --output_dir data/envs/pwcons-custom \
    size=5000 \
    seed=2 \
    max_hops=4 \
    'kinds=[base,count]'
```

- `size`, `seed`: the number of people in the universe, and its seed.
- `max_hops`, `max_constraints`: the hardest questions.
- `kinds`: `base`, `count` ("How many ...") and `comparison` questions.
- `hard_mode=true`: relations that span several articles, like `cousin`.
- `friendship_degree`: the average number of friends per person (also `--friendship_degree`; 0.5 by
  default, 3 in PhantomWiki). Above about 1, questions over several hops get many answers.
- `--avoid_loops`: ask only about chains of distinct people, so no question passes a person twice
  ("the mother of the child of Ann" who is Ann again).
- `rewrite_docs_with_llm=openai/gpt-6-luna`: rewrite the template articles as Wikipedia-style
  biographies with the same facts, using that model on OpenRouter (set `OPENROUTER_API_KEY`).

`EnvConfig` in `src/phantom_envs/_types.py` lists every setting. The same from Python:

```python
import dataclasses
import phantom_envs

config = dataclasses.replace(phantom_envs.PRESETS["pwcons"], size=2000, seed=3)
env = phantom_envs.generate("data/envs/pwcons-seed3", config)
print(env.tasks("train")[0])
```

An environment dir holds `phantom_env.json` (the config and a content hash), `universe/` (the
facts and articles), `corpus.jsonl` (the articles the agent searches) and `tasks/{train,validation}.jsonl`
(the questions and answers).

### 2. Train

Write the environment's questions as parquets for SkyRL, and build the index that the agent's search
tool reads while it trains (e5-base-v2):

```bash
uv run python scripts/skyrl/prepare_data.py --data_dir data/envs/pw --env terminal
uv run --with faiss-cpu==1.12.0 python -m phantom_envs.retriever.build_index --data_dir data/envs/pw
```

Then train Qwen3.5-2B with thinking on, on every GPU in `CUDA_VISIBLE_DEVICES` (default: all). Set
`CUDA_HOME` in `.env` first, so that Qwen3.5's kernels get compiled for fast training:

```bash
bash scripts/skyrl/launch_skyrl.sh train terminal data/envs/pw --search=e5 \
    --config scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml \
    trainer.max_training_steps=120 \
    trainer.policy.optimizer_config.num_warmup_steps=38
```

The launcher starts the search server on the first GPU, then trains with the Megatron backend of
[SkyRL](https://github.com/novasky-ai/SkyRL). Each episode runs pi in its own bubblewrap sandbox. The
articles are not on disk, so the agent searches for them, and it writes its answer to `/app/output.md`.
The model config (`scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml`) evaluates the policy on the
validation questions and exports it every 20 steps, under `$RUN_BASE_DIR`. Overrides in dot notation
change any setting, e.g. `trainer.seed=2`. On 8 H100s, 120 steps take about 3 days. Evaluating all 5,500
validation questions every 20 steps is slow: the example script evaluates the first 500
(`data.val_data=[...]`).

### 3. Evaluate on BrowseComp-Plus

Download the benchmark and its own Qwen3-Embedding-8B index, and write its questions as parquets:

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
OpenRouter: set `OPENROUTER_API_KEY` in `.env`.

```bash
bash scripts/benchmarks/browsecomp_plus/eval.sh --model <run>/exports/global_step_120/policy \
    --config scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml --tag my-run
# The episodes as chats, with each search and bash call in turn, at http://127.0.0.1:8765
uv run python scripts/visualize_terminal_trajectories.py out__eval=browsecomp-plus__my-run
```

`eval.sh` prints how much of the questions' evidence the agent's searches found, and its accuracy.
It also evaluates models on OpenRouter (`--api_model`) or through the Tinker API (`--tinker_model`).

## Repository layout

```
src/phantom_envs/              environment generation, the search and terminal episodes, scoring, the retriever
scripts/skyrl/                 the SkyRL launcher, entrypoints, configs and data prep
scripts/tinker/                training and evals through the Tinker API, and their model configs
scripts/benchmarks/            real-world benchmarks as data dirs
scripts/score_trajectories.py  EM / F1 of dumped eval trajectories
scripts/sandbox/               the terminal style's sandbox image
scripts/harbor/                the questions as Harbor tasks, for coding agents like qwen-code in Docker
scripts/clusters/              running on Cornell's unicorn cluster
examples/                      end-to-end scripts: data, training and evals in one go
reproduce_paper/               the paper's data, runs, evals, tables and figures
```

## Reproducing the paper

[reproduce_paper/README.md](reproduce_paper/README.md) rebuilds the paper's datasets, training runs,
evaluations, tables and figures. The paper's experiments trained with SkyRL's FSDP backend: for their
library versions and experiments, use the repo's
[`paper`](https://github.com/kilian-group/phantom-envs/tree/paper) tag (`git checkout paper`).

## Citation

```bibtex
@article{kabra2026phantomenvironments,
  title={PhantomEnvironments: Training LLM Agents in Fictional Worlds},
  author={Kabra, Anmol and Selvam, Swathi Saravana and Gong, Albert and Wan, Chao and Belardi, Christian and Go, Dongyoung and Luo, Katie Z and Weinberger, Kilian Q},
  journal={arXiv preprint arXiv:2609.40221},
  year={2026}
}
```
