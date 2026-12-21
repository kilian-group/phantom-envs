# DR Tulu 2 on BrowseComp, with Parallel search

This folder evaluates a model in [DR Tulu 2](https://github.com/allenai/dr-tulu2)'s agent harness on
BrowseComp. It searches the live web with Parallel instead of Serper and Jina Reader, and it filters out
leaky pages like our own BrowseComp eval (`scripts/benchmarks/browsecomp/eval.sh`) does. That puts DR Tulu 2
and our models on the same search engine and the same filters.

The harness itself is DR Tulu 2's code (Apache 2.0), installed from their repository. This folder holds only
what we add to it:

- `parallel_web_service.py`: their search and terminal service, with Parallel's Search API for search and its
  Extract API for page reads.
- `eval_browsecomp.sh`: serves the model, runs their harness, and scores the run with our judge.
- `score.py`: turns their trajectories into what our judge reads, and sums up calls and cost per question.

## Setup

1. Clone DR Tulu 2 and make its client env, as its `drtulu2-client/README.md` describes:

   ```bash
   git clone https://github.com/allenai/dr-tulu2.git && cd dr-tulu2 && git checkout b2ab734
   cd drtulu2-client
   uv venv --python 3.12 .venv && source .venv/bin/activate
   ./install_scripts/install_prime_rl_fork.sh
   uv pip install -r requirements.txt .
   ```

2. Make a second env for the search service, with the terminal's tools:

   ```bash
   uv venv --python 3.12 .venv-services
   uv pip install --python .venv-services/bin/python 'literegistry[bm25]==1.0.63' .
   sudo apt-get install ripgrep pandoc   # and xsv: cargo install xsv --version 0.13.0
   ```

3. In this repo's `.env`, point to the two envs' Python, and set the API keys:

   ```bash
   DRTULU2_CLIENT_PYTHON=/path/to/dr-tulu2/drtulu2-client/.venv/bin/python
   DRTULU2_SERVICES_PYTHON=/path/to/dr-tulu2/drtulu2-client/.venv-services/bin/python
   PARALLEL_API_KEY=...
   OPENROUTER_API_KEY=...
   ```

4. Prepare BrowseComp's questions, which the filters read:

   ```bash
   uv run python scripts/benchmarks/browsecomp/prepare.py --data_dir data/browsecomp
   ```

## Run

From the repo root, on the GPUs in `CUDA_VISIBLE_DEVICES`:

```bash
bash third_party/dr_tulu2/eval_browsecomp.sh --model allenai/DR-Tulu2-4B --tag parallel-fast
```

The run writes `out__eval=browsecomp__parallel-fast/model=allenai--DR-Tulu2-4B__harness=dr-tulu2/`, with the
trajectories, every search and page read with its price, the judge's verdicts, and `summary.json`. Our own
eval's runs with the same tag sit beside it in `out__eval=browsecomp__parallel-fast/`, so the models compare
side by side.
