"""The README may only show output that the tool really prints, and only numbers from results.json."""

import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def output(*command):
    environment = os.environ | {"PYTHONPATH": str(ROOT)}  # on Kaggle the package is not installed
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, cwd=ROOT, env=environment)
    return done.stdout


def test_every_quoted_output_is_real():
    text = (ROOT / "README.md").read_text()
    commands = re.findall(r"^uv run python (.+)$", text, re.M)
    shown = re.findall(r"```\n((?:PASS|RACE|ping-pong| +\d+  ).*?)\n```", text, re.S)
    assert len(commands) == len(shown) == 4
    for command, block in zip(commands, shown):
        assert block in output(*command.split()), command


def test_the_table_comes_from_the_results():
    table = output("scripts/table.py").split("\n\n")[0]
    assert table.count("\n") > 5 and table in (ROOT / "README.md").read_text()
