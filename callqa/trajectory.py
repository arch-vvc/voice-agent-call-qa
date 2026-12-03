"""Golden tool call trajectories: check that an agent called its tools in the order the client approved.

A golden entry (see evals/golden/acme_full.yaml) has:
- steps: tool names that must appear in this order (extra calls in between are fine). An item can also be
  {any_order: [a, b]}: all of those names must appear, in any order, before the next step.
- forbidden: tools that must never be called.
- before: pairs [a, b]: if b is called at all, a must have been called earlier.
"""
import json
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

TOOL_VOCABULARY = (
    "verify_identity",
    "lookup_account",
    "log_promise_to_pay",
    "raise_dispute",
    "escalate_to_supervisor",
    "end_call",
)
ENTRY_KEYS = {"steps", "forbidden", "before"}
CALL_KEYS = {"id", "golden", "tool_calls"}  # of a recorded log


@dataclass(frozen=True)
class Deviation:
    kind: str  # "missing", "out_of_order", "forbidden" or "before_violated"
    tool: str
    call_index: int | None  # position in the calls list, None when the call never happened
    message: str
    turn: int | None = None  # transcript index of the assistant message that made the call, when it was logged


def _names(calls) -> list[str]:
    return [c["name"] if isinstance(c, dict) else c.name for c in calls]


def _find(names: list[str], tool: str, start: int) -> int | None:
    return next((i for i in range(start, len(names)) if names[i] == tool), None)


def _forbidden(names, golden):
    for i, name in enumerate(names):
        if name in golden.get("forbidden", []):
            return Deviation("forbidden", name, i, f"{name} was called (call {i}) but the golden path forbids it.")


def _before(names, golden):
    for first, later in golden.get("before", []):
        j = _find(names, later, 0)
        if j is not None and _find(names[:j], first, 0) is None:
            return Deviation("before_violated", later, j, f"{later} was called (call {j}) without {first} before it.")


def _steps(names, golden):
    pos = 0  # next call index we may match
    for step in golden.get("steps", []):
        group = step["any_order"] if isinstance(step, dict) else [step]
        end = pos
        for tool in group:
            i = _find(names, tool, pos)
            if i is None:
                if tool in names:
                    i = names.index(tool)
                    return Deviation("out_of_order", tool, i, f"{tool} was called (call {i}) in the wrong order.")
                return Deviation("missing", tool, None, f"{tool} was never called but the golden path needs it.")
            end = max(end, i + 1)
        pos = end


def grade(calls, golden) -> Deviation | None:
    """Return the first deviation of calls (ToolCall objects or dicts with a name) from golden, or None."""
    names = _names(calls)
    found = _forbidden(names, golden) or _before(names, golden) or _steps(names, golden)
    if found is None or found.call_index is None:
        return found
    call = calls[found.call_index]
    return replace(found, turn=call.get("turn") if isinstance(call, dict) else None)


def _check_entry(persona_id, entry):
    """Normalise blank fields to [] in place and raise ValueError naming the persona on any bad shape."""
    def bad(why):
        return ValueError(f"golden entry {persona_id!r}: {why}")

    if not isinstance(entry, dict) or set(entry) - ENTRY_KEYS:
        raise bad(f"must be a mapping with keys from {sorted(ENTRY_KEYS)}")
    for key in ENTRY_KEYS:
        entry[key] = [] if entry.get(key) is None else entry[key]
        if not isinstance(entry[key], list):
            raise bad(f"{key} must be a list, got {entry[key]!r}")
    used = []
    for step in entry["steps"]:
        if isinstance(step, dict):
            group = step.get("any_order")
            if set(step) != {"any_order"} or not isinstance(group, list) or not group:
                raise bad(f"any_order must be a non empty list of tool names, got {step!r}")
            if len(set(group)) != len(group):
                raise bad(f"any_order group repeats a tool: {group!r}")
            used += group
        else:
            used.append(step)
    used += entry["forbidden"]
    for pair in entry["before"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise bad(f"before needs [a, b] pairs, got {pair!r}")
        used += pair
    for tool in used:
        if tool not in TOOL_VOCABULARY:
            raise bad(f"unknown tool {tool!r}; known: {TOOL_VOCABULARY}")


def load_golden(path) -> dict:
    """Load and validate a golden YAML file: {persona_id: entry}, with a required `default` entry."""
    golden = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(golden, dict):
        raise ValueError(f"{path}: must be a mapping of persona id to entry")
    if "default" not in golden:
        raise ValueError(f"{path}: needs a `default` entry for personas without their own golden")
    for persona_id, entry in golden.items():
        _check_entry(persona_id, entry)
    return golden


def load_calls(path, golden: dict) -> list[dict]:
    """Load a recorded tool call log: {"calls": [{"id", "tool_calls": [{"name", ...}], optional "golden"}]}.

    Anything unreadable raises ValueError, so a bad log can never count as a pass.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_no_repeated_keys)
    except (ValueError, RecursionError) as exc:  # bad JSON, wrong encoding, repeated key, absurd nesting
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    calls = data.get("calls") if isinstance(data, dict) else None
    if not isinstance(calls, list) or not calls:
        raise ValueError(f"{path}: needs a non empty 'calls' list")
    seen = set()
    for n, call in enumerate(calls):
        def bad(why, n=n):
            return ValueError(f"{path}: call {n}: {why}")

        if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
            raise bad("must be an object with a text 'id'")
        if not call["id"].isprintable():
            raise bad("'id' must be printable text on one line")
        if set(call) - CALL_KEYS:  # a misspelled 'golden' would silently grade against default
            raise bad(f"unknown keys {sorted(set(call) - CALL_KEYS)}; known: {sorted(CALL_KEYS)}")
        if call["id"] in seen:
            raise bad(f"duplicate id {call['id']!r}")
        seen.add(call["id"])
        tools = call.get("tool_calls")
        if not isinstance(tools, list) or not all(_good_logged_tool(t) for t in tools):
            raise bad("'tool_calls' must be a list of {'name': text, optional 'args', optional 'turn' >= 0}")
        unknown = next((t["name"] for t in tools if t["name"] not in TOOL_VOCABULARY), None)
        if unknown is not None:  # a misspelled name would slip past `forbidden`
            raise bad(f"unknown tool {unknown!r}; known: {TOOL_VOCABULARY}")
        entry = call.get("golden", "default")
        if not isinstance(entry, str) or entry not in golden:
            raise bad(f"golden entry {entry!r} is not in the golden file")
    return calls


def _no_repeated_keys(pairs: list) -> dict:
    """json.loads keeps the last of a repeated key, which would drop logged calls without a word."""
    keys = [key for key, _ in pairs]
    repeated = next((key for key in keys if keys.count(key) > 1), None)
    if repeated is not None:
        raise ValueError(f"repeated key {repeated!r}")
    return dict(pairs)


def _good_logged_tool(tool) -> bool:
    if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
        return False
    turn = tool.get("turn", 0)
    return isinstance(turn, int) and not isinstance(turn, bool) and turn >= 0


def golden_for(golden: dict, persona_id: str) -> dict:
    return golden.get(persona_id, golden["default"])
