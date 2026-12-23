<h1 align="center">PhantomEnvironments</h1>

<p align="center">
  <a href="https://anmolkabra.com/blog/2026/phantom-environments/"><img src="https://img.shields.io/badge/Blog-post-blue" alt="Blog"/></a>
  <a href="https://arxiv.org/abs/2609.40221"><img src="https://img.shields.io/badge/Paper-arXiv-red" alt="Paper"/></a>
  <a href="https://huggingface.co/collections/kilian-group/phantom-environments-6ad68ec75e111b426ba8bf24"><img src="https://img.shields.io/badge/Models-Hugging%20Face-yellow" alt="Models on Hugging Face"/></a>
</p>

PhantomEnvironments generates synthetic RL environments that train LLMs as search agents. Each
environment is a "fictional world": a fictional Wikipedia with questions about it. The generator
runs cheaply on CPUs, distills from no other model, and computes every answer itself, so each task is
fully verifiable. Agents trained in these fictional worlds transfer to real-world agentic search.

<p align="center">
  <a href="https://anmolkabra.com/assets/html/phantom-environments/browsecomp-cost.html">
    <img src="assets/browsecomp-cost.png" alt="BrowseComp accuracy against cost per question: Phantom-2B and Phantom-4B, trained from the Qwen3.5 base models, sit on the frontier of frontier-lab models" width="100%"/>
  </a>
</p>

<p align="center">
  <img src="assets/search-agent.gif" alt="Phantom-4B, Qwen3.5-4B trained with RL in PhantomEnvironments, answers a PhantomWiki question in the pi harness with bash and a search tool" width="100%"/>
</p>

Ask Phantom-4B your own questions in the [pi](https://pi.dev) agent harness, where it searches the web with
[Parallel](https://parallel.ai). After the [installation](#installation), on a machine with a GPU:

```bash
export PARALLEL_API_KEY=...   # a key for Parallel's Search API

# Downloads the model from Hugging Face, serves it with vLLM and opens pi; Phantom-2B works too
bash scripts/chat.sh kilian-group/Phantom-4B
```

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# `--extra skyrl` installs libraries for model training as well. Omit it to only generate environments
uv sync --extra skyrl
cp .env.example .env

# Build the sandbox's image (bash, Python and the pi agent) with Docker and export its files to a
# new dir. Then tell the sandbox where they are: set SANDBOX_ROOTFS=<dir> in .env
sudo apt-get install -y bubblewrap
bash scripts/sandbox/build_rootfs.sh <dir>
```

## Quick start

These steps generate an environment, train Qwen3.5-2B in it, and evaluate the trained model.
[examples/train_pi_qwen35-2b-think.sh](examples/train_pi_qwen35-2b-think.sh) trains the same model end to end
and evaluates it on BrowseComp-Plus, and [examples/README.md](examples/README.md) has more models, harnesses
and benchmarks, and training Search-R1 style.

### 1. Generate an environment

```bash
uv run phantom_envs generate --preset pw --output_dir data/envs/pw
```

We provide three presets of environments:

- `pw` (**Hops**): *"What is the hobby of the parent of Eddie Caruthers?"*
- `pwcons` (**Hops+Constraints**): *"Who is the friend of the person whose occupation is editor and hobby is reading?"*
- `pwcomp` (**Hops+Comparisons**): *"Who is older, the child of Curt Hulbert or the sister of Kareem Finger?"*

You can override preset settings with flags. You can also generate environments using the python package.

```bash
uv run phantom_envs generate \
    --preset pwcons \
    --output_dir data/envs/pwcons-custom \
    size=5000 \
    seed=2 \
    max_hops=4 \
    'kinds=[base,count]'
```

```python
import dataclasses
import phantom_envs

config = dataclasses.replace(phantom_envs.PRESETS["pwcons"], size=2000, seed=3)
env = phantom_envs.generate("data/envs/pwcons-seed3", config)
print(env.tasks("train")[0])
```

These settings change the environment:

| Setting | What it changes | `pw` default |
|---|---|---|
| `size` | The number of people in the universe, one article each | `1000` |
| `seed` | The seed of the universe and its questions | `1` |
| `max_hops` | The most relation hops in a question | `6` |
| `max_constraints` | The most attribute constraints in a question, like "whose occupation is editor" | `1` |
| `kinds` | The kinds of question: `base` (who or what), `count` (how many) and `comparison` (who is older) | `[base]` |
| `hard_mode` | Set `true` to also ask about relations that span several articles, like `cousin` | `false` |
| `friendship_degree` | The average number of friends per person. Above about 1, questions over several hops get many answers | `0.5` |
| `avoid_loops` | Set `true` to ask only about chains of distinct people, so that no question passes a person twice | `false` |
| `rewrite_docs_with_llm` | An OpenRouter model, like `openai/gpt-6-luna`, that rewrites the template articles as Wikipedia-style biographies with the same facts. Set `OPENROUTER_API_KEY` first | none |

`EnvConfig` in `src/phantom_envs/_types.py` lists every setting. The generated environment has this structure:

```text
data/envs/pw/
├── phantom_env.json        # the settings, and a hash of the contents
├── corpus.jsonl            # the articles that the agent searches, one per person
├── tasks/
│   ├── train.jsonl         # the questions, with all their answers
│   └── validation.jsonl
└── universe/
    ├── facts.pl            # the facts of the universe, as Prolog
    └── articles.json       # each person's article
```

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

### 3. Evaluate on BrowseComp

Download BrowseComp's questions and write them as parquets:

```bash
uv run python scripts/benchmarks/browsecomp/prepare.py --data_dir data/browsecomp
uv run python scripts/skyrl/prepare_data.py --data_dir data/browsecomp --env terminal
```

Then evaluate your checkpoint, or the base model with `--model Qwen/Qwen3.5-2B`. The agent searches the live
web with [Parallel](https://parallel.ai), and an LLM judge on OpenRouter grades its answers: set
`PARALLEL_API_KEY` and `OPENROUTER_API_KEY` in `.env` first.

```bash
bash scripts/benchmarks/browsecomp/eval.sh --model <run>/exports/global_step_120/policy \
    --config scripts/skyrl/configs/models/Qwen3.5-2B-think.yaml --tag my-run
# Read the episodes as chats, with each search and bash call in turn, at http://127.0.0.1:8765
uv run python scripts/visualize_terminal_trajectories.py out__eval=browsecomp__my-run
```

`eval.sh` keeps out of the search results the pages that could leak the benchmark's answers, and prints the
accuracy and what the searches cost per question. It also evaluates models on OpenRouter (`--api_model`) or
through the Tinker API (`--tinker_model`). [examples/README.md](examples/README.md) shows how to evaluate on
BrowseComp-Plus, over a fixed corpus of web pages.

## Repository layout

```
src/phantom_envs/              environment generation, the search and terminal episodes, scoring, the retriever
src/phantom_envs/app/          chatting with a trained agent in pi (scripts/chat.sh)
scripts/skyrl/                 the SkyRL launcher, entrypoints, configs and data prep
scripts/tinker/                training and evals through the Tinker API, and their model configs
scripts/benchmarks/            real-world benchmarks as data dirs
scripts/score_trajectories.py  EM / F1 of dumped eval trajectories
scripts/analysis/              the time to generate environments of growing size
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
