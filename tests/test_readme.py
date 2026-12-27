"""The README may only show output that the tool really prints, and only numbers from results.json."""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def output(*command):
    environment = os.environ | {"PYTHONPATH": str(ROOT)}  # on Kaggle the package is not installed
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, cwd=ROOT, env=environment)
    return done.stdout


def test_every_quoted_output_is_real():
    text = (ROOT / "README.md").read_text()
    pairs = re.findall(r"```bash\nuv run python ([^\n]+)\n```\n```text\n(.*?)\n```", text, re.S)
    assert len(pairs) == 4
    for command, block in pairs:
        assert block in output(*command.split()), command


@pytest.mark.skipif(not (ROOT / "docs").exists(), reason="the pictures are not packed for Kaggle")
def test_every_picture_and_link_exists():
    text = (ROOT / "README.md").read_text()
    paths = re.findall(r'(?:src|srcset|href)="(?!http|#)([^"]+)"', text) + re.findall(r"\]\((?!http|#)([^)]+)\)", text)
    assert len(paths) > 20
    for path in paths:
        assert (ROOT / path).exists(), path


def test_the_tables_come_from_the_results():
    tables = output("scripts/table.py").strip().split("\n\n")
    assert len(tables) == 2
    for table in tables:
        assert table in (ROOT / "README.md").read_text()
