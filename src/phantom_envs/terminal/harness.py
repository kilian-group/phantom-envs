"""Coding-agent harnesses: programs that run the agent's loop inside the sandbox.

Without a harness, a trainer samples each turn itself and `loop` decides what to run. A harness such
as pi takes that loop over: it gets the task as its prompt, calls the model through an
OpenAI-compatible endpoint, runs the model's commands itself, and exits when the agent is done. The
verifier then reads the answer file, as in every terminal episode.

A harness needs real processes, so it runs in the bwrap sandbox. The sandbox has no network; the
model endpoint reaches it through a relay over a Unix socket (see `relay`).

Usage:

    harness = PiHarness(max_turns=20)
    endpoint = ModelEndpoint(base_url="http://127.0.0.1:8000/v1", model="policy")
    with open_sandbox("bwrap", corpus_path, rootfs=rootfs) as sandbox:
        run = await run_harness(harness, sandbox, build_instruction(question), endpoint)
        scores = verify(sandbox.read_answer(), gts, data_source)

The agent's tools can also come from MCP servers on the host, e.g. a search tool over the corpus.
Each one listens on a Unix socket, which the sandbox is opened with (see `mcp_mounts`), and is
given to `run_harness` as an `McpServer`.

To add a harness, subclass `Harness` and put its program in the sandbox image.
"""

import asyncio
import contextlib
import json
import shlex
import shutil
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from phantom_envs.terminal import relay
from phantom_envs.terminal.bwrap import SHARED_DIR, BwrapSandbox

# The port a harness calls inside the sandbox, and the socket (in the shared dir) behind it
ENDPOINT_PORT: int = 8080
ENDPOINT_SOCKET: str = "model.sock"
# Stop reasons of a run whose answer file is scored. As in SkyRL's generator, a turn cut at its token
# limit is still verified; a run that outgrew the context, failed or ran out of time scores 0.
SCORED_STOP_REASONS: frozenset[str] = frozenset({"stop", "length"})
# Where a sandbox sees the sockets of MCP servers, and the first port a harness calls them on
MCP_SOCKET_DIR: str = "/run/mcp"
MCP_PORT: int = 8081
# An MCP client names a server's tool mcp__<server>__<tool>
MCP_TOOL_PREFIX: str = "mcp__"


def mcp_tool_name(server: str, tool: str) -> str:
    """Return the name an MCP client declares a server's tool under, e.g. mcp__retriever__search."""
    return f"{MCP_TOOL_PREFIX}{server}__{tool}"


def is_mcp_tool(name: str) -> bool:
    """Whether a tool name is an MCP server's tool, as `mcp_tool_name` names them."""
    return name.startswith(MCP_TOOL_PREFIX)


def search_queries(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the query of each call to an MCP server's tool (the search tool), in order.

    Args:
        messages: The conversation as OpenAI chat messages, with the assistant's tool_calls.

    Returns:
        One query per search call; an empty string for a call whose arguments don't parse, so the list
        is as long as the episode's count of searches.
    """
    queries = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if not is_mcp_tool(function.get("name", "")):
                continue
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {}
            queries.append(str(arguments.get("query", "")).strip() if isinstance(arguments, dict) else "")
    return queries


@dataclass
class ModelEndpoint:
    """An OpenAI-compatible endpoint that serves the agent's model."""

    base_url: str = field(metadata={"description": "The API's base URL, over plain HTTP."})
    model: str = field(metadata={"description": "The model name to request."})
    api_key: str = field(default="none", metadata={"description": "The API key to send."})
    context_window: int = field(
        default=32768, metadata={"description": "Most tokens of a prompt plus its completion."}
    )
    max_tokens: int = field(default=2048, metadata={"description": "Most tokens the model writes per turn."})


@dataclass(frozen=True)
class McpServer:
    """An MCP server on the host whose tools the agent may call."""

    name: str = field(metadata={"description": "The server's name; the agent sees it in tool names."})
    socket_path: str = field(metadata={"description": "The Unix socket the server listens on."})
    tools: tuple[str, ...] = field(metadata={"description": "The server's tools the agent gets."})
    path: str = field(default="/mcp", metadata={"description": "The URL path of its MCP endpoint."})

    @property
    def sandbox_socket(self) -> str:
        """Where a sandbox sees the server's socket."""
        return f"{MCP_SOCKET_DIR}/{self.name}.sock"

    @property
    def tool_names(self) -> list[str]:
        """The names an MCP client declares the tools under, e.g. mcp__retriever__search."""
        return [mcp_tool_name(self.name, tool) for tool in self.tools]


def mcp_mounts(mcp_servers: Sequence[McpServer]) -> dict[str, str]:
    """Return the mounts a sandbox needs to reach MCP servers, for `open_sandbox`.

    Args:
        mcp_servers: The servers.

    Returns:
        Each server's socket on the host, by its path inside the sandbox.
    """
    return {server.sandbox_socket: server.socket_path for server in mcp_servers}


def mcp_url(mcp_servers: Sequence[McpServer], server: McpServer) -> str:
    """Return a server's MCP endpoint as a harness inside the sandbox calls it."""
    return f"http://127.0.0.1:{MCP_PORT + mcp_servers.index(server)}{server.path}"


@dataclass
class HarnessRun:
    """What a harness reports about one episode."""

    turns: int = field(default=0, metadata={"description": "Model calls the agent made."})
    commands: int = field(default=0, metadata={"description": "Tool calls the agent made."})
    mcp_calls: int = field(default=0, metadata={"description": "Those that called an MCP server's tool."})
    stop_reason: str = field(
        default="stop",
        metadata={
            "description": "Why the episode ended: stop (the agent finished or used up its turns), "
            "length (a turn hit its token limit), context_length (the prompt outgrew the model's "
            "context), timeout (the episode's time limit) or error."
        },
    )
    error: str | None = field(default=None, metadata={"description": "The error message, if any."})


class Harness(ABC):
    """A coding agent that runs inside a `BwrapSandbox`."""

    @abstractmethod
    def run(
        self,
        sandbox: BwrapSandbox,
        instruction: str,
        endpoint_url: str,
        endpoint: ModelEndpoint,
        mcp_servers: Sequence[McpServer] = (),
    ) -> HarnessRun:
        """Run one episode to its end. Blocks; the agent leaves its answer in the sandbox.

        Args:
            sandbox: The episode's sandbox.
            instruction: The task, as `task.build_instruction` wrote it.
            endpoint_url: The model API's base URL as the sandbox reaches it.
            endpoint: The model endpoint's settings; its `base_url` is the host's view.
            mcp_servers: MCP servers whose tools the agent gets; the sandbox mounts their sockets.

        Returns:
            What happened.
        """


def relay_command(sandbox: BwrapSandbox, mcp_servers: Sequence[McpServer] = ()) -> str:
    """Return a bash snippet that starts the sandbox's relays and waits until they listen.

    One relay carries the model endpoint's port to its socket, and one more per MCP server carries
    that server's port to its mounted socket. They run in the background of the harness's command,
    so the sandbox stops them when that command ends.

    Args:
        sandbox: The sandbox; the relay script is copied into its shared dir.
        mcp_servers: The MCP servers to relay to.

    Returns:
        The snippet, to put before the harness's own command.
    """
    shutil.copy(relay.__file__, sandbox.shared_dir / "relay.py")
    routes = {ENDPOINT_PORT: f"{SHARED_DIR}/{ENDPOINT_SOCKET}"}
    routes |= {MCP_PORT + i: server.sandbox_socket for i, server in enumerate(mcp_servers)}
    lines = [f"python3 {SHARED_DIR}/relay.py {port} {socket} &" for port, socket in routes.items()]
    lines += [
        f"until (exec 3<> /dev/tcp/127.0.0.1/{port}) 2> /dev/null; do sleep 0.02; done" for port in routes
    ]
    return "\n".join(lines) + "\n"


def env_prefix(env: dict[str, str]) -> str:
    """Return `NAME=value ...` assignments to put before a command, quoted for bash."""
    return " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())


async def run_harness(
    harness: Harness,
    sandbox: BwrapSandbox,
    instruction: str,
    endpoint: ModelEndpoint,
    executor: Executor | None = None,
    mcp_servers: Sequence[McpServer] = (),
) -> HarnessRun:
    """Run one episode of a harness, with the model endpoint relayed into the sandbox.

    Args:
        harness: The harness.
        sandbox: The episode's sandbox.
        instruction: The task text.
        endpoint: The model endpoint, reachable from this process.
        executor: Where the blocking run goes; the event loop's default executor if None.
        mcp_servers: MCP servers whose tools the agent gets. Open the sandbox with `mcp_mounts` of
            the same servers.

    Returns:
        What the harness reported.

    Raises:
        ValueError: If the endpoint is not plain HTTP, which is all the relay carries.
    """
    async with relay_endpoint(sandbox, endpoint) as endpoint_url:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            executor, harness.run, sandbox, instruction, endpoint_url, endpoint, tuple(mcp_servers)
        )


@contextlib.asynccontextmanager
async def relay_endpoint(sandbox: BwrapSandbox, endpoint: ModelEndpoint) -> AsyncIterator[str]:
    """Relay the model endpoint into the sandbox while the context is open.

    The harness reaches it at a local port inside the sandbox, which `relay_command` relays on to a
    socket in the shared dir; this relays that socket on to the endpoint.

    Args:
        sandbox: The sandbox.
        endpoint: The model endpoint, reachable from this process.

    Yields:
        The endpoint's base URL as the sandbox reaches it.

    Raises:
        ValueError: If the endpoint is not plain HTTP, which is all the relay carries.
    """
    url = urlsplit(endpoint.base_url)
    if url.scheme != "http":
        raise ValueError(f"The relay carries plain HTTP only, not {endpoint.base_url!r}")
    async with relay.serve_socket(Path(sandbox.shared_dir) / ENDPOINT_SOCKET, url.hostname, url.port or 80):
        yield f"http://127.0.0.1:{ENDPOINT_PORT}{url.path}"
