"""examples/booksim_compare.py: the network-term side without BookSim2, and the full comparison when BOOKSIM is set."""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")   # build_release rewrites this path
EX = os.path.join(ROOT, "examples", "booksim_compare.py")


def _mod():
    spec = importlib.util.spec_from_file_location("booksim_compare", EX)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_patterns_are_distributions():
    m = _mod()
    for p in m.PATTERNS:
        P = m.dest_probs(p, 8)
        assert np.allclose(P.sum(1), 1.0)


def test_model_hand_cases():
    m = _mod()
    # bitcomp on 8 x 8: node (0,0) -> (7,7), longest route 14 hops; every row's east link 3->4 carries the 4 sources
    # x = 0..3 of that row, each sending `batch` packets
    r = m.model("bitcomp", 8, 16, a=2.0, b=1.0)
    assert r["hmax"] == 14 and r["link"] == pytest.approx(4 * 16)
    assert r["t"] == pytest.approx(max(16, 64) + 2.0 + 14)
    # neighbor: each source sends to (x+1, y+1) mod k, the wrap-around packets cross the whole row
    r = m.model("neighbor", 4, 4, a=0.0, b=1.0)
    assert r["hmax"] == 6 and r["inject"] == 4


def test_missing_binary_fails_cleanly(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "BOOKSIM"}
    r = subprocess.run([sys.executable, EX, str(tmp_path), "--booksim", str(tmp_path / "nope")], env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "BookSim2 binary not found" in r.stderr


@pytest.mark.skipif(not os.environ.get("BOOKSIM"), reason="set BOOKSIM to a BookSim2 binary to run the comparison")
def test_quick_comparison(tmp_path):
    r = subprocess.run([sys.executable, EX, str(tmp_path), "--quick", "--workers", "8"], capture_output=True,
                       text=True, timeout=3600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "vcs2_buf64" in r.stdout
