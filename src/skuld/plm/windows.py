"""The windows a protein is scored in. pLM-109Mf reads at most 510 residues at a time, so a longer protein is scored in
windows of 510 that overlap by about half; the protein's own ends keep their tokens, a window's cut ends get <CUT>, and
each residue is scored once, in the window where it lies farthest from a cut end. NumPy only (no PyTorch), so that it
can be tested on its own (tests/test_windows.py checks it against the paper's scorer's version)."""
import math

import numpy as np

from skuld.plm import vocab as V


def window_plan(n, w, left, right):
    """Windows of at most w residues for a segment of n residues: a list of (start, end, left token, right token), and for
    every residue the index of the window that scores it: the window where it lies farthest from a cut end (a real end of
    the protein counts as infinitely far), the first such window on a tie. The paper's scorer chose from a table of
    windows x residues (2.8 GB for a protein of 300,000 residues); here the same choice is made window by window, with
    two arrays of n numbers."""
    if n <= w:
        return [(0, n, left, right)], np.zeros(n, dtype = np.int64)
    k = math.ceil((n - w) / (w // 2)) + 1
    starts = np.linspace(0, n - w, k).round().astype(int)
    plan = [(s, s + w, left if s == 0 else V.CUT, right if s + w == n else V.CUT) for s in starts]
    best = np.full(n, -1.0)
    pick = np.zeros(n, dtype = np.int64)
    for j, (s, e, l, r) in enumerate(plan):
        i = np.arange(s, e)
        m = np.minimum(np.where(l == V.CUT, i - s, np.inf), np.where(r == V.CUT, e - 1 - i, np.inf))
        # a later window takes a residue only when it lies strictly farther from a cut end there
        better = m > best[s:e]
        best[s:e][better] = m[better]
        pick[s:e][better] = j
    assert (best >= 0).all()
    return plan, pick
