"""`trajectory --calls FILE`: grade a recorded tool call log, no agent run."""
import json
from pathlib import Path

import pytest

from callqa.__main__ import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "tool_call_log_acme.json"
GOOD = [{"name": "verify_identity"}, {"name": "lookup_account"}, {"name": "log_promise_to_pay"}]


def run(capsys, *args):
    code = main(["trajectory", *args])
    out = capsys.readouterr()
    return code, out.out, out.err


def write(tmp_path, data):
    path = tmp_path / "log.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return str(path)


def test_sample_log_fails_naming_call_turn_and_tool(capsys):
    code, out, _ = run(capsys, "--calls", str(SAMPLE))
    assert code == 1
    assert out.splitlines() == [
        "FAIL ACM-1043  turn 1  lookup_account  lookup_account was called (call 0) without verify_identity before it.",
        "FAIL ACM-1044  turn 1  lookup_account  lookup_account was called (call 0) but the golden path forbids it.",
        "trajectory FAILED 2/4 calls deviate (log tool_call_log_acme.json, golden acme_full.yaml)",
    ]


def test_good_log_passes_and_args_and_turn_are_optional(capsys, tmp_path):
    code, out, _ = run(capsys, "--calls", write(tmp_path, {"calls": [{"id": "a", "tool_calls": GOOD}]}))
    assert (code, out) == (0, "trajectory OK 1/1 (log log.json, golden acme_full.yaml)\n")


def test_a_call_with_no_tools_is_graded_not_skipped(capsys, tmp_path):
    code, out, _ = run(capsys, "--calls", write(tmp_path, {"calls": [{"id": "a", "tool_calls": []}]}))
    assert code == 1 and "FAIL a  turn -  verify_identity  " in out


@pytest.mark.parametrize("data, why", [
    ("{not json", "not valid JSON"),
    ([], "'calls' list"),
    ({"calls": []}, "'calls' list"),
    ({"calls": ["x"]}, "call 0"),
    ({"calls": [{"tool_calls": []}]}, "call 0"),
    ({"calls": [{"id": "a"}]}, "'tool_calls'"),
    ({"calls": [{"id": "a", "tool_calls": [{"tool": "end_call"}]}]}, "'tool_calls'"),
    ({"calls": [{"id": "a", "tool_calls": [{"name": "end_call", "turn": "1"}]}]}, "'tool_calls'"),
    ({"calls": [{"id": "a", "tool_calls": []}, {"id": "a", "tool_calls": []}]}, "duplicate id"),
    ({"calls": [{"id": "a", "golden": "wants_manger", "tool_calls": []}]}, "wants_manger"),
    ({"calls": [{"id": "a", "golden": ["x"], "tool_calls": []}]}, "golden"),
])
def test_a_bad_log_exits_2_and_never_passes(capsys, tmp_path, data, why):
    code, out, err = run(capsys, "--calls", write(tmp_path, data))
    assert (code, out) == (2, "") and why in err


def test_missing_log_file_exits_2(capsys, tmp_path):
    code, out, err = run(capsys, "--calls", str(tmp_path / "nope.json"))
    assert (code, out) == (2, "") and "nope.json" in err


@pytest.mark.parametrize("extra", [["--agent", "v3"], ["--set", "full"], ["--backend", "offline"],
                                   ["--repeats", "1"], ["--yes"]])
def test_calls_rejects_the_agent_run_flags(capsys, extra):
    code, out, err = run(capsys, "--calls", str(SAMPLE), *extra)
    assert (code, out) == (2, "") and extra[0] in err


def test_neither_calls_nor_agent_exits_2(capsys):
    code, _, err = run(capsys)
    assert code == 2 and "--agent" in err and "--calls" in err


@pytest.mark.parametrize("data, why", [
    ({"calls": [{"id": "x", "tool_calls": [{"name": "lookupAccount"}]}]}, "lookupAccount"),
    ({"calls": [{"id": "x", "tool_calls": [{"name": "lookup_account "}]}]}, "unknown tool"),
    ('{"calls": [{"id": "x", "tool_calls": [{"name": "end_call"}], "tool_calls": []}]}', "repeated key"),
    ({"calls": [{"id": "x", "Golden": "brother_asks", "tool_calls": []}]}, "Golden"),
    ({"calls": [{"id": "a\ntrajectory OK 9/9", "tool_calls": []}]}, "printable"),
    ('{"calls": [{"id": "\\ud800", "tool_calls": []}]}', "printable"),
    ("[" * 100000, "not valid JSON"),
])
def test_a_log_that_could_hide_a_bad_call_exits_2(capsys, tmp_path, data, why):
    code, out, err = run(capsys, "--calls", write(tmp_path, data))
    assert (code, out) == (2, "") and why in err


@pytest.mark.parametrize("text", ["- default\n", "5\n"])
def test_a_golden_that_is_not_a_mapping_exits_2(capsys, tmp_path, text):
    golden = tmp_path / "g.yaml"
    golden.write_text(text, encoding="utf-8")
    code, out, err = run(capsys, "--calls", str(SAMPLE), "--golden", str(golden))
    assert (code, out) == (2, "") and "mapping" in err


def test_a_log_saved_with_a_bom_is_read(capsys, tmp_path):
    path = tmp_path / "bom.json"
    path.write_text(json.dumps({"calls": [{"id": "a", "tool_calls": GOOD}]}), encoding="utf-8-sig")
    assert run(capsys, "--calls", str(path))[0] == 0
