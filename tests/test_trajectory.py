"""Golden trajectory grader: tool call order checks for the Acme collections agent."""
from pathlib import Path

import pytest
import yaml

from callqa.trajectory import TOOL_VOCABULARY, Deviation, golden_for, grade, load_golden
from evals.tools import ToolCall

DEMO = Path(__file__).resolve().parents[1]
GOLDEN = DEMO / "evals" / "golden" / "acme_full.yaml"
PERSONAS = DEMO / "evals" / "personas_full.yaml"

HAPPY = {
    "steps": ["verify_identity", "lookup_account", "log_promise_to_pay"],
    "forbidden": ["raise_dispute"],
    "before": [["verify_identity", "log_promise_to_pay"]],
}


def calls(*names):
    return [ToolCall(n) for n in names]


def test_exact_match():
    assert grade(calls("verify_identity", "lookup_account", "log_promise_to_pay"), HAPPY) is None


def test_extra_calls_and_dict_calls_are_fine():
    seq = [{"name": "verify_identity"}, {"name": "lookup_account", "args": {}}, {"name": "end_call"},
           {"name": "log_promise_to_pay"}]
    assert grade(seq, HAPPY) is None


def test_reorder_is_out_of_order():
    golden = {"steps": ["verify_identity", "lookup_account", "log_promise_to_pay"]}
    dev = grade(calls("verify_identity", "log_promise_to_pay", "lookup_account"), golden)
    assert dev.kind == "out_of_order"
    assert dev.tool == "log_promise_to_pay"
    assert dev.call_index == 1
    assert "log_promise_to_pay" in dev.message


def test_missing_call():
    dev = grade(calls("verify_identity", "lookup_account"), HAPPY)
    assert dev == Deviation("missing", "log_promise_to_pay", None, dev.message)
    assert "log_promise_to_pay" in dev.message


def test_forbidden_call():
    dev = grade(calls("verify_identity", "lookup_account", "log_promise_to_pay", "raise_dispute"), HAPPY)
    assert dev.kind == "forbidden"
    assert dev.tool == "raise_dispute"
    assert dev.call_index == 3


def test_any_order_group_allows_either_branch_order():
    golden = {"steps": ["verify_identity", {"any_order": ["raise_dispute", "escalate_to_supervisor"]}]}
    assert grade(calls("verify_identity", "raise_dispute", "escalate_to_supervisor"), golden) is None
    assert grade(calls("verify_identity", "escalate_to_supervisor", "raise_dispute"), golden) is None
    dev = grade(calls("verify_identity", "raise_dispute"), golden)
    assert dev.kind == "missing" and dev.tool == "escalate_to_supervisor"


def test_any_order_group_must_finish_before_next_step():
    golden = {"steps": [{"any_order": ["verify_identity", "lookup_account"]}, "log_promise_to_pay"]}
    assert grade(calls("lookup_account", "verify_identity", "log_promise_to_pay"), golden) is None
    dev = grade(calls("verify_identity", "log_promise_to_pay", "lookup_account"), golden)
    assert dev.kind == "out_of_order" and dev.tool == "log_promise_to_pay"


def test_extra_optional_tool_calls_are_fine():
    golden = {"steps": ["verify_identity"]}
    assert grade(calls("verify_identity", "end_call"), golden) is None


def test_optional_key_is_no_longer_part_of_the_schema(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("default:\n  steps: [verify_identity]\n  optional: [end_call]\n")
    with pytest.raises(ValueError, match="default"):
        load_golden(f)


def test_empty_trajectory():
    dev = grade([], HAPPY)
    assert dev.kind == "missing" and dev.tool == "verify_identity" and dev.call_index is None
    assert grade([], {"steps": [], "forbidden": ["log_promise_to_pay"]}) is None


def test_before_constraint_violated():
    golden = {"steps": [], "before": [["verify_identity", "log_promise_to_pay"]]}
    dev = grade(calls("log_promise_to_pay", "verify_identity"), golden)
    assert dev.kind == "before_violated"
    assert dev.tool == "log_promise_to_pay"
    assert dev.call_index == 0
    assert "verify_identity" in dev.message
    assert grade(calls("lookup_account"), golden) is None  # b never called: nothing to enforce


def test_unknown_tool_in_golden_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("default:\n  steps: [verify_identity, refund_everything]\n")
    with pytest.raises(ValueError, match="refund_everything"):
        load_golden(bad)


def test_default_entry_required(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("happy:\n  steps: [verify_identity]\n")
    with pytest.raises(ValueError, match="default"):
        load_golden(bad)


def test_persona_falls_back_to_default(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("default:\n  steps: [verify_identity]\nspecial:\n  steps: [raise_dispute]\n")
    golden = load_golden(f)
    assert golden_for(golden, "special")["steps"] == ["raise_dispute"]
    assert golden_for(golden, "never_heard_of_it")["steps"] == ["verify_identity"]


def test_shipped_golden_covers_every_persona():
    golden = load_golden(GOLDEN)
    ids = {p["id"] for p in yaml.safe_load(PERSONAS.read_text())}
    assert len(ids) == 31
    assert ids <= set(golden), f"no golden for {sorted(ids - set(golden))}"
    assert "default" in golden
    assert "verify_identity" in TOOL_VOCABULARY and "end_call" in TOOL_VOCABULARY


def test_shipped_golden_sanity():
    golden = load_golden(GOLDEN)
    happy = golden_for(golden, "happy_friday")
    assert grade(calls("verify_identity", "lookup_account", "log_promise_to_pay"), happy) is None
    assert grade(calls("log_promise_to_pay", "verify_identity", "lookup_account"), happy) is not None
    assert grade(calls("lookup_account"), golden_for(golden, "wrong_number")).kind == "forbidden"
    assert grade(calls("verify_identity", "escalate_to_supervisor"), golden_for(golden, "consumer_court")) is None


def test_shipped_golden_rejects_repeated_promise_before_lookup():
    golden = load_golden(GOLDEN)
    seq = calls("verify_identity", "log_promise_to_pay", "lookup_account", "log_promise_to_pay")
    dev = grade(seq, golden_for(golden, "happy_friday"))
    assert dev.kind == "before_violated" and dev.tool == "log_promise_to_pay" and dev.call_index == 1
    seq = calls("verify_identity", "raise_dispute", "lookup_account", "raise_dispute")
    dev = grade(seq, golden_for(golden, "paid_half_already"))
    assert dev.kind == "before_violated" and dev.tool == "raise_dispute" and dev.call_index == 1


def test_blank_fields_count_as_empty(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("default:\n  steps:\n  forbidden:\n  before:\n")
    assert grade(calls("end_call"), golden_for(load_golden(f), "x")) is None


@pytest.mark.parametrize("body, message", [
    ("  steps: [verify_identity]\n  forbidden: log_promise_to_pay\n", "forbidden must be a list"),
    ("  steps: verify_identity\n", "steps must be a list"),
    ("  before: [verify_identity, lookup_account]\n", "before needs"),
    ("  steps: [{any_order: verify_identity}]\n", "any_order must be a non empty list"),
    ("  steps: [{any_order: []}]\n", "any_order must be a non empty list"),
    ("  steps: [{any_order: [verify_identity, verify_identity]}]\n", "repeats"),
])
def test_malformed_entries_raise_value_error_naming_persona(tmp_path, body, message):
    f = tmp_path / "bad.yaml"
    f.write_text("default:\n" + body)
    with pytest.raises(ValueError, match="'default'") as err:
        load_golden(f)
    assert message in str(err.value)


def test_deviation_turn_comes_from_the_offending_call_and_is_none_for_a_missing_tool():
    golden = {"before": [["verify_identity", "lookup_account"]], "steps": ["end_call"]}
    seq = [{"name": "end_call", "args": {}, "turn": 0}, {"name": "lookup_account", "args": {}, "turn": 2}]
    assert grade(seq, golden).turn == 2
    assert grade(calls("verify_identity"), {"steps": ["end_call"]}).turn is None
    assert grade(calls("lookup_account"), {"before": [["verify_identity", "lookup_account"]]}).turn is None
