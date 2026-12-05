"""Tests for phantom_envs.terminal.evals: resumable eval dumps and their aggregates."""

import json

import pytest

from phantom_envs._types import Task
from phantom_envs.terminal.evals import EpisodeDump, aggregate, episode_row
from phantom_envs.terminal.harness import search_queries

TASKS = [Task(id=f"t{i}", data_source="pw", question=f"Question {i}?", answers=["Bea Lee"]) for i in range(3)]
SCORES = {"em": 1.0, "subem": 1.0, "f1": 1.0}


def test_row_has_the_layout_of_skyrl_dumps():
    row = episode_row(
        TASKS[0], "Bea Lee", SCORES, "stop", num_turns=3, num_commands=2, search_queries=["Ann Lee"]
    )
    extras = row["env_extras"]
    assert (extras["metadata"]["id"], extras["extra_info"]["question"]) == ("t0", "Question 0?")
    assert extras["reward_spec"]["ground_truth"]["target"] == ["Bea Lee"]
    assert (extras["answer"], extras["num_searches"], extras["search_queries"]) == ("Bea Lee", 1, ["Ann Lee"])
    assert (row["stop_reason"], row["score"]) == ("stop", SCORES)


def test_dump_resumes(tmp_path):
    dump = EpisodeDump(tmp_path, "m", "pw")
    dump.add(episode_row(TASKS[0], "Bea Lee", SCORES, "stop", num_turns=3, num_commands=2, search_queries=[]))
    reopened = EpisodeDump(tmp_path, "m", "pw")
    assert [row["env_extras"]["metadata"]["id"] for row in reopened.rows] == ["t0"]
    assert [task.id for task in reopened.todo(TASKS)] == ["t1", "t2"]

    reopened.write_results({"f1": 1.0})
    assert json.loads((tmp_path / "model=m" / "aggregated_results.jsonl").read_text()) == {"f1": 1.0}


def test_aggregate():
    zeros = dict.fromkeys(SCORES, 0.0)
    rows = [
        episode_row(
            TASKS[0], "Bea Lee", SCORES, "stop", num_turns=3, num_commands=2, search_queries=["a", "b"]
        ),
        episode_row(TASKS[1], None, zeros, "timeout", num_turns=1, num_commands=0, search_queries=[]),
    ]
    results = aggregate(rows)
    assert (results["num_episodes"], results["f1"], results["answered"]) == (2, 0.5, 0.5)
    assert (results["num_turns"], results["num_commands"], results["num_searches"]) == (2.0, 1.0, 1.0)
    assert results["stop/stop"] == results["stop/timeout"] == pytest.approx(0.5)


def test_search_queries_come_from_the_search_tool_calls():
    messages = [
        {"role": "user", "content": "Question?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "mcp__retriever__search", "arguments": '{"query": " Ann Lee "}'}},
                {"function": {"name": "bash", "arguments": '{"command": "ls"}'}},
                {"function": {"name": "mcp__retriever__search", "arguments": "not json"}},
            ],
        },
    ]
    # A call whose arguments don't parse still counts, as an empty query
    assert search_queries(messages) == ["Ann Lee", ""]
