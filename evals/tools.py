"""Extension point: a tool client the agent under test could call.

Tool logging is opt in. An offline agent calls `call_tool(name, args)` at the point it produces the matching reply;
it does nothing unless run_one(record_tools=True) opened a log with `record_tool_calls()`, so replies and records
are the same with logging off.

Where later tooldesk tasks plug in:
- B2 adds a real client to TOOL_CLIENTS (tooldesk over MCP) and logs every call under a `tool_calls` key on
  each call in the run record, which needs schema version 2. Until then the record stays at version 1.
- Only the fake client below exists today. It replays a script and never touches the network.
"""
import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import Protocol

from callqa.trajectory import TOOL_VOCABULARY

STATUSES = ("OK", "ERROR", "NEEDS_SUPERVISOR", "BLOCKED_BY_POLICY")


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    status: str
    data: dict = field(default_factory=dict)
    error: str = ""

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"unknown tool status {self.status!r}, expected one of {STATUSES}")


class ToolClient(Protocol):
    def list_tools(self) -> list[str]: ...

    def call(self, name: str, args: dict) -> ToolResult: ...


class FakeToolClient:
    """Replays a fixed script of results, one per call, and records the calls it saw."""

    def __init__(self, script: list[ToolResult], tools: list[str] | None = None):
        self._script = list(script)
        self._tools = list(tools or [])
        self._next = 0
        self.calls: list[ToolCall] = []

    def list_tools(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, args: dict) -> ToolResult:
        if name not in self._tools:
            return ToolResult("ERROR", error=f"unknown tool {name!r}")
        if self._next >= len(self._script):
            raise RuntimeError(f"FakeToolClient script ran out after {len(self._script)} calls")
        result = self._script[self._next]
        self._next += 1
        self.calls.append(ToolCall(name, dict(args)))
        return result


TOOL_CLIENTS = {"fake": FakeToolClient}

_log: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar("callqa_tool_log", default=None)


@contextlib.contextmanager
def record_tool_calls():
    """Open a tool log for the calls made inside the block and yield it: a list of {"name", "args"} dicts."""
    calls: list[dict] = []
    token = _log.set(calls)
    try:
        yield calls
    finally:
        _log.reset(token)


def call_tool(name: str, args: dict | None = None) -> None:
    """Log a fake tool call on the active log. A no-op when no log is open. The tool must be in TOOL_VOCABULARY."""
    calls = _log.get()
    if calls is None:
        return
    if name not in TOOL_VOCABULARY:
        raise ValueError(f"unknown tool {name!r}; known: {TOOL_VOCABULARY}")
    calls.append({"name": name, "args": dict(args or {})})
