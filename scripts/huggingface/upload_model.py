"""Upload a trained Phantom model to Hugging Face, with its model card.

The card links the blog, the code and the paper, says what PhantomEnvironments is and how the model was trained,
shows the BrowseComp chart, and says how to chat with the model in the pi harness. The upload makes the repo if
it doesn't exist, private if asked.

Usage, from the repo root, logged in to Hugging Face (`hf auth login`):

    uv run python scripts/huggingface/upload_model.py --repo kilian-group/Phantom-4B --base_model Qwen/Qwen3.5-4B \
        --checkpoint <run>/exports/global_step_120/policy --private

    # Only the card, to write or update it
    uv run python scripts/huggingface/upload_model.py --repo kilian-group/Phantom-4B --base_model Qwen/Qwen3.5-4B \
        --private
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

BLOG = "https://anmolkabra.com/blog/2026/phantom-environments/"
CODE = "https://github.com/kilian-group/phantom-envs"
PAPER = "https://arxiv.org/abs/2609.40221"
# The chart on the card, and the blog's interactive version of it
CHART = Path(__file__).resolve().parents[2] / "assets" / "browsecomp-cost.png"
INTERACTIVE_CHART = "https://anmolkabra.com/assets/html/phantom-environments/browsecomp-cost.html"

CARD = """---
license: apache-2.0
base_model: {base_model}
library_name: transformers
pipeline_tag: text-generation
tags:
  - agent
  - search
  - reinforcement-learning
---

# {name}

[Blog]({blog}) · [Code]({code}) · [Paper]({paper})

PhantomEnvironments trains AI agents with reinforcement learning (RL) in fictional worlds: made-up versions of
Wikipedia that cost nothing to generate. On BrowseComp, a hard deep research benchmark, we **lift a 2B model
from 4.9% to 44.3% accuracy to set the state-of-the-art in parameter size**. We also **refine a 4B model's
search ability to match OpenAI's *Deep Research* agent**. {name} is [{base_name}](https://huggingface.co/{base_model})
trained with RL in
PhantomEnvironments as a search agent in the [pi](https://pi.dev) harness: it thinks, searches with a tool
over MCP, reads with bash in a sandbox, and writes its answer to a file.

[![BrowseComp accuracy against cost per question. The Qwen3.5 base models rise along dashed arrows to
Phantom-2B and Phantom-4B, on the frontier of frontier-lab models.]({chart})]({interactive_chart})

## Chat with {name}

{name} answers best as it was trained, in the pi harness with a search tool. To ask it your own questions,
which it answers by searching the web with [Parallel](https://parallel.ai), on a Linux machine with a GPU:

```bash
git clone {code} && cd phantom-envs
# Install, and build the sandbox the agent runs in, as the repo's README says
export PARALLEL_API_KEY=...   # a key for Parallel's Search API
bash scripts/chat.sh {repo}
```

The script downloads {name}, serves it with vLLM, and opens pi in your terminal.

## Citation

```bibtex
@article{{kabra2026phantomenvironments,
  title={{PhantomEnvironments: Training LLM Agents in Fictional Worlds}},
  author={{Kabra, Anmol and Selvam, Swathi Saravana and Gong, Albert and Wan, Chao and Belardi, Christian and Go, Dongyoung and Luo, Katie Z and Weinberger, Kilian Q}},
  journal={{arXiv preprint arXiv:2609.40221}},
  year={{2026}}
}}
```
"""


def model_card(repo: str, base_model: str) -> str:
    """Write the model card of a Phantom model.

    Args:
        repo: The model's Hugging Face repo, e.g. kilian-group/Phantom-4B; its last part names the model.
        base_model: The Hugging Face repo of the model it was trained from.

    Returns:
        The card, as the repo's README.md.
    """
    return CARD.format(
        name=repo.split("/")[-1],
        repo=repo,
        base_model=base_model,
        base_name=base_model.split("/")[-1],
        blog=BLOG,
        code=CODE,
        paper=PAPER,
        chart=CHART.name,
        interactive_chart=INTERACTIVE_CHART,
    )


def main(args: argparse.Namespace) -> None:
    """Make the repo if needed, then upload the card and the chart, and the checkpoint if given."""
    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    if args.checkpoint:
        api.upload_folder(repo_id=args.repo, folder_path=args.checkpoint, commit_message="Upload the model")
    api.upload_file(
        path_or_fileobj=CHART, path_in_repo=CHART.name, repo_id=args.repo, commit_message="Add the chart"
    )
    api.upload_file(
        path_or_fileobj=model_card(args.repo, args.base_model).encode(),
        path_in_repo="README.md",
        repo_id=args.repo,
        commit_message="Write the model card",
    )
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", required=True, help="The model's repo, e.g. kilian-group/Phantom-4B.")
    parser.add_argument("--base_model", required=True, help="The repo of the model it was trained from.")
    parser.add_argument(
        "--checkpoint", help="The exported checkpoint dir to upload; without it, only the card."
    )
    parser.add_argument("--private", action="store_true", help="Make the repo private, if it is new.")
    main(parser.parse_args())
