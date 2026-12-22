"""Run the frontend's pure-JS unit tests (tests/web/js/*.test.mjs) with Node, if installed."""

import shutil
import subprocess
from pathlib import Path

import pytest

JS_TESTS = Path(__file__).parent / "js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_units():
    files = sorted(str(p) for p in JS_TESTS.glob("*.test.mjs"))
    r = subprocess.run(
        ["node", "--test", *files], check=False, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stdout + r.stderr
