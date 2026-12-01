"""T5: the trajectory gate workflow is safe (read only, no secrets, pinned) and the COMMANDS.md commands are real."""
import contextlib
import io
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from callqa.__main__ import trajectory_args

ROOT = Path(__file__).resolve().parents[1]
# In the monorepo the workflow sits at the repo root; the standalone export ships it at this folder's own root.
WORKFLOW_PATH = next(
    p for p in (ROOT.parents[1] / ".github" / "workflows" / "trajectory-gate.yml",
                ROOT / ".github" / "workflows" / "trajectory-gate.yml")
    if p.exists()
)
README = (ROOT / "README.md").read_text(encoding="utf-8")
COMMANDS = (ROOT / "COMMANDS.md").read_text(encoding="utf-8")
GATE = "python -m callqa trajectory --agent v3 --set full --backend offline"


def load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def steps() -> list[dict]:
    return next(iter(load_workflow()["jobs"].values()))["steps"]


def runs() -> list[str]:
    return [s["run"] for s in steps() if "run" in s]


def test_triggers_and_paths():
    workflow = load_workflow()
    triggers = workflow.get(True, workflow.get("on"))  # YAML 1.1 reads the key `on` as the boolean True
    assert set(triggers) == {"pull_request", "workflow_dispatch"}
    paths = {p.removeprefix("") for p in triggers["pull_request"]["paths"]}  # same set in both layouts
    assert paths == {"evals/**", "callqa/**", ".github/workflows/trajectory-gate.yml", "requirements.txt"}


def test_gate_step_and_negative_control():
    gate = [r for r in runs() if GATE in r]
    assert gate and "--agent v1" not in gate[0]
    control = [r for r in runs() if "--agent v1" in r]
    assert control and "python -m callqa trajectory" in control[0] and "--backend offline" in control[0]
    assert "exit 1" in control[0]  # the step fails when v1 is NOT caught (behaviour is run below)


@pytest.mark.parametrize("stub_exit, step_passes", [(1, True), (0, False), (2, False), (127, False)])
def test_negative_control_requires_exactly_exit_1(tmp_path, stub_exit, step_passes):
    """Run the real step script under bash -e (what GitHub uses) with a stub python that exits as told."""
    script = next(r for r in runs() if "--agent v1" in r)
    stub = tmp_path / "python"
    stub.write_text(f"#!/bin/sh\nexit {stub_exit}\n", encoding="utf-8")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert (done.returncode == 0) is step_passes, (done.returncode, done.stdout, done.stderr)


def test_permissions_are_read_only():
    assert load_workflow()["permissions"] == {"contents": "read"}


def test_no_secrets_and_no_api_key():
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "secrets." not in text and "API_KEY" not in text


def test_every_action_is_pinned_to_a_major_version():
    uses = [s["uses"] for s in steps() if "uses" in s]
    assert uses
    for u in uses:
        assert re.fullmatch(r"[\w./-]+@v\d+", u), u


def trajectory_section() -> str:
    m = re.search(r"^### trajectory: the tool call gate\n.*?(?=^#{1,3} |\Z)", COMMANDS, re.MULTILINE | re.DOTALL)
    assert m, "COMMANDS.md needs a '### trajectory: the tool call gate' section"
    return m.group(0)


def test_commands_md_shows_the_real_output_shapes():
    section = trajectory_section()
    assert "trajectory OK 31/31 (agent v3, golden acme_full.yaml)" in section
    assert re.search(r"^FAIL \w+  turn \S+  \w+  .+$", section, re.MULTILINE)
    assert re.search(r"^trajectory FAILED \d+/31 personas deviate \(agent v1, golden acme_full\.yaml\)$", section,
                     re.MULTILINE)


def test_commands_md_commands_use_flags_the_cli_accepts():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert trajectory_args(["--help"]) == 0  # argparse prints help, trajectory_args turns the exit into 0
    help_text = out.getvalue()
    commands = re.findall(r"python -m callqa trajectory ([^\n`]*)", trajectory_section())
    assert len(commands) >= 2
    for command in commands:
        for flag in re.findall(r"(?<!\S)(--[a-z-]+)", command):
            assert flag in help_text, flag


def test_readme_points_to_the_commands_md_section_and_has_no_trajectory_section():
    assert "(COMMANDS.md#trajectory-the-tool-call-gate)" in README
    assert "## Trajectory gate" not in README
