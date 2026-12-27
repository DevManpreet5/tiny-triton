"""The guide may only show output that the tool really prints, and only numbers from results.json."""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not (ROOT / "docs").exists(), reason="the pages are not packed for Kaggle")


def output(*command):
    environment = os.environ | {"PYTHONPATH": str(ROOT)}  # on Kaggle the package is not installed
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, cwd=ROOT, env=environment)
    return done.stdout


def test_every_quoted_output_is_real():
    text = (ROOT / "docs" / "guide.md").read_text()
    pairs = re.findall(r"```bash\nuv run python ([^\n]+)\n```\n```text\n(.*?)\n```", text, re.S)
    assert len(pairs) == 4
    for command, block in pairs:
        assert block in output(*command.split()), command


def test_every_picture_and_link_exists():
    for page in (ROOT / "README.md", ROOT / "docs" / "guide.md"):
        text = page.read_text()
        paths = re.findall(r'(?:src|href)="(?!http|#)([^"]+)"', text)
        paths += re.findall(r"\]\((?!http|#)([^)]+)\)", text)
        assert len(paths) > 6
        for path in paths:
            assert (page.parent / path).exists(), path


def test_the_tables_come_from_the_results():
    tables = output("scripts/table.py").strip().split("\n\n")
    assert len(tables) == 2
    for table in tables:
        assert table in (ROOT / "docs" / "guide.md").read_text()
