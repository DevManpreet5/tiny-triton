import subprocess
import sys


def test_package_stays_small():
    assert subprocess.run([sys.executable, "scripts/loc.py"]).returncode == 0
