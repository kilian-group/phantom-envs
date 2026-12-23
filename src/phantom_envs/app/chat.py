"""Chat with a search agent in pi's own interface: type a question, and the agent searches to answer it.

The agent is the one the Phantom models are trained as: pi in a bubblewrap sandbox, with bash and a search tool
served over MCP, under the same budgets. Each question you type goes into the same task text as a training
question, so the agent searches, writes its answer to /app/output.md, and then tells you what it found.

scripts/chat.sh serves the model and the search tool, then opens this. To open it yourself:

    python -m phantom_envs.app.chat --endpoint http://127.0.0.1:8000/v1 --model kilian-group/Phantom-4B \
        --mcp_socket /tmp/search.sock --rootfs $SANDBOX_ROOTFS
"""

import argparse
import asyncio

from phantom_envs.terminal.agent import AgentSetup
from phantom_envs.terminal.harness import ModelEndpoint, relay_command, relay_endpoint
from phantom_envs.terminal.pi import CONFIG_DIR
from phantom_envs.terminal.task import BASH_AND_SEARCH

# Each typed question goes into the task text here
QUESTION: str = "{question}"


async def chat(agent: AgentSetup, endpoint: ModelEndpoint) -> int:
    """Open pi's interface in a sandbox, with the model endpoint and the search tool relayed into it.

    Args:
        agent: The agent: its tools, its search server, its budgets and the sandbox's root filesystem.
        endpoint: The model endpoint, reachable from this process.

    Returns:
        pi's exit code.
    """
    harness = agent.harness()
    agent.wait_for_servers()
    with agent.open_sandbox() as sandbox:
        async with relay_endpoint(sandbox, endpoint) as endpoint_url:
            harness.write_config(
                sandbox.shared_dir / CONFIG_DIR,
                endpoint_url,
                endpoint,
                sandbox.command_limits,
                agent.mcp_servers,
            )
            command = relay_command(sandbox, agent.mcp_servers) + harness.interactive_command(
                endpoint.model, agent.mcp_servers, agent.instruction(QUESTION)
            )
            # pi holds the terminal until you quit it, while this process's event loop runs the relay
            return await asyncio.get_running_loop().run_in_executor(None, sandbox.attach, command)


def main(args: argparse.Namespace) -> None:
    """Set up the agent and the model endpoint, and open the chat."""
    agent = AgentSetup(
        corpus_path="",
        rootfs=args.rootfs,
        tools=BASH_AND_SEARCH,
        mcp_socket=args.mcp_socket,
        max_turns=args.max_turns,
        announce_turn_budget=True,
    )
    endpoint = ModelEndpoint(
        base_url=args.endpoint,
        model=args.model,
        context_window=args.context_window,
        max_tokens=args.max_tokens,
    )
    raise SystemExit(asyncio.run(chat(agent, endpoint)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--endpoint", required=True, help="The model's OpenAI-compatible API, e.g. vLLM's.")
    parser.add_argument("--model", required=True, help="The model name the endpoint serves.")
    parser.add_argument("--mcp_socket", required=True, help="Unix socket of the search tool's MCP server.")
    parser.add_argument("--rootfs", required=True, help="The sandbox's root filesystem (SANDBOX_ROOTFS).")
    parser.add_argument("--max_turns", type=int, default=50, help="Most turns the agent takes per question.")
    parser.add_argument("--context_window", type=int, default=262144, help="The model's context, in tokens.")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Most tokens the model writes per turn.")
    main(parser.parse_args())
