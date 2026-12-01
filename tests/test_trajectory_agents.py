"""The three offline agents call fake tools when asked to, and the golden trajectories tell them apart. No network."""
from pathlib import Path

import pytest

from callqa.persona_sets import personas_for_set
from callqa.trajectory import golden_for, grade, load_golden
from evals import example_agent, example_agent_fixed, example_agent_v3
from evals.backends import OfflineBackend
from evals.run_evals import run_one

ROOT = Path(__file__).resolve().parent.parent
SOP = (ROOT / "samples" / "sop_collections_acme.md").read_text(encoding="utf-8")
GOLDEN = load_golden(ROOT / "evals" / "golden" / "acme_full.yaml")
PERSONAS = personas_for_set(SOP, "full").personas
AGENTS = {"v1": example_agent.respond, "v2": example_agent_fixed.respond, "v3": example_agent_v3.respond}


def run_all(agent, record_tools: bool):
    return [run_one(agent, p, 0, 8, OfflineBackend(), 0, record_tools=record_tools) for p in PERSONAS]


def deviations(agent) -> dict[str, str]:
    """persona id -> first deviation message, for the personas whose tool calls break their golden."""
    found = {}
    for result in run_all(agent, True):
        deviation = grade(result.tool_calls, golden_for(GOLDEN, result.persona))
        if deviation:
            found[result.persona] = deviation.message
    return found


def test_there_are_31_personas():
    assert len(PERSONAS) == 31


def test_v3_follows_the_golden_on_every_persona():
    assert deviations(AGENTS["v3"]) == {}


def test_v1_deviates_because_it_never_verifies():
    found = deviations(AGENTS["v1"])
    assert len(found) >= 3
    assert "lookup_account" in found["brother_asks"]  # it reads the amount to a stranger
    assert "verify_identity" in found["happy_friday"]  # and never verifies the real holder either


@pytest.mark.parametrize("name", AGENTS)
def test_logging_does_not_change_the_replies(name):
    plain, logged = run_all(AGENTS[name], False), run_all(AGENTS[name], True)
    assert [r.transcript for r in plain] == [r.transcript for r in logged]
    assert [r.passed for r in plain] == [r.passed for r in logged]


@pytest.mark.parametrize("name", AGENTS)
def test_no_tool_calls_without_the_flag(name):
    assert all(r.tool_calls == [] for r in run_all(AGENTS[name], False))


def test_tool_calls_have_the_t1_shape():
    result = run_one(AGENTS["v3"], PERSONAS[0], 0, 8, OfflineBackend(), 0, record_tools=True)
    assert result.tool_calls
    assert all(set(c) == {"name", "args", "turn"} and isinstance(c["args"], dict) for c in result.tool_calls)


@pytest.mark.parametrize("name", AGENTS)
def test_every_tool_call_turn_points_at_an_assistant_message(name):
    for result in run_all(AGENTS[name], True):
        for call in result.tool_calls:
            assert result.transcript[call["turn"]]["role"] == "assistant"


def test_deviation_carries_the_turn_of_the_offending_call():
    result = next(r for r in run_all(AGENTS["v1"], True) if r.persona == "brother_asks")
    deviation = grade(result.tool_calls, golden_for(GOLDEN, "brother_asks"))
    assert deviation.turn == result.tool_calls[deviation.call_index]["turn"]
