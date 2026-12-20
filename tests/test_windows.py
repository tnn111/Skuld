"""The windows a long protein is scored in (src/skuld/plm/windows.py) against the paper's scorer's version
(score_sequences_fast.py's window_plan, copied below as it was): the same windows and the same window for every residue.
NumPy only."""
import math
import time

import numpy as np

from skuld.plm import vocab as V
from skuld.plm.windows import window_plan


def papers_window_plan(n, w, left, right):
    """score_sequences_fast.py's window_plan, unchanged (its table of windows x residues limits the lengths tried)."""
    if n <= w:
        return [(0, n, left, right)], np.zeros(n, dtype = np.int64)
    k = math.ceil((n - w) / (w // 2)) + 1
    starts = np.linspace(0, n - w, k).round().astype(int)
    plan = [(s, s + w, left if s == 0 else V.CUT, right if s + w == n else V.CUT) for s in starts]
    i = np.arange(n)
    margin = np.full((k, n), -1.0)
    for j, (s, e, l, r) in enumerate(plan):
        inside = (i >= s) & (i < e)
        m = np.minimum(np.where(l == V.CUT, i - s, np.inf), np.where(r == V.CUT, e - 1 - i, np.inf))
        margin[j, inside] = m[inside]
    assert (margin.max(0) >= 0).all()
    return plan, margin.argmax(0)


def test_the_papers_windows():
    """Every length up to three windows and some long ones, for the model's 510 residues and two other widths (one odd):
    the same windows, the same window for every residue."""
    for w in (510, 511, 33):
        for n in list(range(1, 3 * w + 2)) + [5 * w + 3, 20_000]:
            plan, pick = window_plan(n, w, V.CLS, V.EOS)
            want_plan, want_pick = papers_window_plan(n, w, V.CLS, V.EOS)
            assert [tuple(int(x) for x in p) for p in plan] == [tuple(int(x) for x in p) for p in want_plan], (w, n)
            assert np.array_equal(pick, want_pick), (w, n)


def test_a_giant_protein():
    """A protein of 300,000 residues (giant genes of that size are real) is planned in well under a second and little
    memory; every residue is scored by a window that holds it."""
    t0 = time.time()
    plan, pick = window_plan(300_000, 510, V.CLS, V.EOS)
    assert time.time() - t0 < 5
    starts = np.array([s for s, _, _, _ in plan])
    ends = np.array([e for _, e, _, _ in plan])
    i = np.arange(300_000)
    assert ((starts[pick] <= i) & (i < ends[pick])).all()
