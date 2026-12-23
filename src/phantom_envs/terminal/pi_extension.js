// The pi extension of phantom_envs.terminal.pi: the episode budgets that pi has no setting for.
// PiHarness sets the limits in the environment; an unset limit is off.
//
//   PHANTOM_MAX_TURNS         stop the agent after this many turns
//   PHANTOM_LAST_TURN_WARNING text added to the tool results that open the agent's last turn
//   PHANTOM_COMMAND_TIMEOUT   seconds a bash command may run
//   PHANTOM_MAX_OUTPUT_CHARS  characters of a command's output that the model reads
//   PHANTOM_REQUIRED_TOOLS    comma-separated tools the agent must have from its first turn on
//   PHANTOM_INSTRUCTION       in an interactive session, the task text each typed question goes into, at {question}

const limit = (name) => Number(process.env[name] || 0);

function truncate(text, maxChars) {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars)}\n[output truncated: showed ${maxChars} of ${text.length} characters]`;
}

export default function (pi) {
  const maxTurns = limit("PHANTOM_MAX_TURNS");
  const commandTimeout = limit("PHANTOM_COMMAND_TIMEOUT");
  const maxOutputChars = limit("PHANTOM_MAX_OUTPUT_CHARS");
  const lastTurnWarning = process.env.PHANTOM_LAST_TURN_WARNING || "";

  // pi starts without an MCP server's tools if the server is slow to connect. The episode would then
  // run without them, so it ends here instead, with an event that PiHarness reports as an error.
  const requiredTools = (process.env.PHANTOM_REQUIRED_TOOLS || "").split(",").filter(Boolean);
  let checkedTools = false;
  pi.on("turn_start", (_event, ctx) => {
    if (checkedTools) return;
    checkedTools = true;
    const active = new Set(pi.getActiveTools());
    const missing = requiredTools.filter((name) => !active.has(name));
    if (missing.length === 0) return;
    process.stdout.write(`${JSON.stringify({ type: "phantom_missing_tools", tools: missing })}\n`);
    ctx.abort();
  });

  // turns counts the turns that have ended. A turn's tool results come back before it ends, and the model
  // reads them in the next turn, so the results of the next-to-last turn are the ones that open the last.
  let turns = 0;
  let warned = false;
  // Each question starts its own budget, and in an interactive session goes into the task text
  const instruction = process.env.PHANTOM_INSTRUCTION || "";
  pi.on("input", (event) => {
    turns = 0;
    warned = false;
    if (!instruction || event.source !== "interactive") return { action: "continue" };
    return { action: "transform", text: instruction.replace("{question}", () => event.text) };
  });
  pi.on("turn_end", (_event, ctx) => {
    turns += 1;
    if (maxTurns && turns >= maxTurns) ctx.abort();
  });

  pi.on("tool_call", (event) => {
    if (commandTimeout && event.toolName === "bash") {
      event.input.timeout = Math.min(event.input.timeout || commandTimeout, commandTimeout);
    }
  });

  pi.on("tool_result", (event) => {
    let content = event.content;
    if (maxOutputChars) {
      content = content.map((part) =>
        part.type === "text" ? { ...part, text: truncate(part.text, maxOutputChars) } : part,
      );
    }
    // One warning for the turn's results, which the model reads together: after the first of them
    if (lastTurnWarning && maxTurns && turns === maxTurns - 2 && !warned) {
      warned = true;
      content = [...content, { type: "text", text: lastTurnWarning }];
    }
    return { content };
  });
}
