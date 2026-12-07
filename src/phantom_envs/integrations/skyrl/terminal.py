"""The `phantom_terminal` SkyRL-Gym environment without a harness: a coding agent with a terminal (a
bash tool) in a sandbox over the corpus.

SkyRL's generator samples the agent's turns; `ShellProtocol` decides when the attempt ends, a sandbox
runs the commands, and `verify` scores the answer file.

With a harness (`harness: pi`), the harness runs the turns instead, and the `harness` module
replaces both SkyRL's generator and this env.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from phantom_envs.scoring import METRICS
from phantom_envs.terminal.loop import ShellEpisodeState, ShellProtocol, tool_error
from phantom_envs.terminal.sandbox import BACKENDS, Sandbox, open_sandbox
from phantom_envs.terminal.task import BASH, TOOLSETS, has_answer, verify

# Who runs the agent's loop: SkyRL's generator (none), or a coding agent inside the sandbox
HARNESSES: tuple[str, ...] = ("none", "pi")


@dataclass
class PhantomTerminalEnvConfig:
    """Config of the phantom_terminal env: its sandboxes, the corpus they serve, and its limits and reward.

    Harness runs (`harness: pi`) read the same config, in `HarnessGenerator`.
    """

    sandbox: Literal[BACKENDS] = field(
        default="shellsim",
        metadata={"help": "Sandbox backend: shellsim (simulated bash) or bwrap (real processes)"},
    )
    rootfs: str = field(
        default="",
        metadata={"help": "Root filesystem of the bwrap sandbox (the launcher sets it from SANDBOX_ROOTFS)"},
    )
    harness: Literal[HARNESSES] = field(
        default="none",
        metadata={
            "help": "Who runs the agent's loop: none (SkyRL's generator) or pi, a coding agent (needs bwrap)"
        },
    )
    tools: Literal[TOOLSETS] = field(
        default=BASH,
        metadata={
            "help": "The agent's tools: bash (over the corpus as files), bash+search or search (a search "
            "tool from the retrieval MCP server, and no corpus in the sandbox). Search needs harness: pi"
        },
    )
    mcp_socket: str = field(
        default="",
        metadata={
            "help": "Unix socket of the retrieval MCP server, for the search tool (set by the launcher)"
        },
    )
    system_prompt: str = field(
        default="", metadata={"help": "Replaces the harness's own system prompt; empty keeps it"}
    )
    chat_format_model: str = field(
        default="",
        metadata={
            "help": "Base model whose chat format a harness run renders, e.g. Qwen/Qwen3.5-9B. Needed when "
            "trainer.policy.model.path is a checkpoint dir, which names no chat format; empty: the model path"
        },
    )
    episode_timeout: float = field(
        default=1800.0, metadata={"help": "Wall-clock limit of a whole episode with a harness, in seconds"}
    )
    announce_turn_budget: bool = field(
        default=False,
        metadata={
            "help": "With harness pi: state the turn budget in the task, and tell the agent when its last turn "
            "has come so that it writes its answer (AgentSetup.announce_turn_budget)"
        },
    )
    corpus_path: str = field(
        default="",
        metadata={"help": "corpus.jsonl that the sandbox holds under /corpus (set by the launcher)"},
    )
    timeout: float = field(default=60.0, metadata={"help": "Wall-clock limit per command, in seconds"})
    memory_gib: int = field(
        default=4,
        metadata={"help": "Memory limit in GiB: of the sandbox for shellsim, of each process for bwrap"},
    )
    max_output_chars: int = field(
        default=8000, metadata={"help": "Tool outputs are cut to this many characters"}
    )
    reward_func: Literal[tuple(METRICS)] = field(
        default="f1",
        metadata={"help": "Reward function used to score answers (em, subem, f1)"},
    )


class PhantomTerminalEnv(BaseTextEnv):
    """One terminal episode driven by SkyRL's generator.

    Needs `generator.use_conversation_multi_turn=true`: tool outputs go back as tool messages, which
    the chat template turns into tool responses.
    """

    def __init__(self, env_config: PhantomTerminalEnvConfig, extras: dict[str, Any] | None = None) -> None:
        """Set up one episode; `init` creates its sandbox.

        Args:
            env_config: The `environment.skyrl_gym.phantom_terminal` config.
            extras: The dataset row's fields: `reward_spec.ground_truth.target` (the gold answers),
                `data_source` and `max_turns`.
        """
        super().__init__()
        assert env_config.corpus_path, "environment.skyrl_gym.phantom_terminal.corpus_path must be set"
        assert env_config.tools == BASH, "The search tool needs a harness: set phantom_terminal.harness=pi"
        self.env_config = env_config
        self.extras: dict[str, Any] = extras  # NOTE: mutate this to store metrics
        self.protocol = ShellProtocol(
            max_turns=extras["max_turns"], max_output_chars=env_config.max_output_chars
        )
        self.state = ShellEpisodeState()
        self.sandbox: Sandbox | None = None
        self.answered = False

    def init(self, prompt: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Create the episode's sandbox.

        Runs in SkyRL's env executor, so a process's first (slow) use of a corpus doesn't block rollouts.

        Args:
            prompt: The messages that open the episode.

        Returns:
            The prompt, unchanged, and no extra info.
        """
        self.sandbox = open_sandbox(
            self.env_config.sandbox,
            self.env_config.corpus_path,
            timeout=self.env_config.timeout,
            memory_gib=self.env_config.memory_gib,
            rootfs=self.env_config.rootfs,
        )
        return prompt, {}

    def close(self) -> None:
        """Close the sandbox; the corpus stays prepared for the next episode."""
        if self.sandbox is not None:
            self.sandbox.close()
            self.sandbox = None

    def get_metrics(self) -> dict[str, Any]:
        """Return the episode's metrics, which SkyRL aggregates and logs to W&B.

        `answered` (wrote a non-empty answer file) separates learning the output format from
        learning to search.
        """
        return {
            "num_turns": self.state.turns,
            "num_commands": self.state.commands,
            "answered": float(self.answered),
        }

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """Take one agent turn: run its commands, or end the attempt and verify the answer file.

        Args:
            action: The text the agent wrote.

        Returns:
            The command outputs as tool messages, or the final reward when the attempt is done.
        """
        result = self.protocol.act(self.state, action)
        self.turns = self.state.turns
        if result.done:
            # The verifier reads the answer file the agent left in the sandbox
            answer = self.sandbox.read_answer()
            self.answered = has_answer(answer)
            scores = verify(
                answer,
                gts=self.extras["reward_spec"]["ground_truth"]["target"],
                data_source=self.extras["data_source"],
            )
            # NOTE: mutate the extras to store the turns and the answer, saved by SkyRL Gym Generator
            self.extras["num_turns"] = self.state.turns
            self.extras["answer"] = answer
            return BaseTextEnvStepOutput(
                observations=[], reward=scores[self.env_config.reward_func], done=True, metadata={}
            )

        outputs = [tool_error(call) or self.sandbox.run(call.arguments["command"]) for call in result.calls]
        observations = self.protocol.observe(self.state, outputs)
        info = {
            "tool_group": "ShellToolGroup",
            "tool_name": "bash",
            "tool_input": [c.arguments for c in result.calls],
        }
        return BaseTextEnvStepOutput(
            observations=[{"role": "tool", "content": o} for o in observations],
            reward=0.0,
            done=False,
            metadata=info,
        )
