"""The language model's scorer (src/skuld/plm) with PyTorch on the CPU, on a tiny model with random weights saved as the
real weights are (no real weights needed). Its model reads at most 32 residues, so proteins of a few dozen residues are
scored in windows. Checked: each protein's sum against one made from the model's outputs directly, one window at a time;
padded and equal-length batches alike; a protein given twice scored once; a weights file holding anything but tensors
and plain values refused.

Skipped without PyTorch, unless $SKULD_REQUIRE_TORCH is set (GitHub's tests set it: there these tests must run)."""
import os
import pickle

import numpy as np
import pytest

if os.environ.get('SKULD_REQUIRE_TORCH'):
    import torch
else:
    torch = pytest.importorskip('torch')

from skuld.plm import score as S  # noqa: E402
from skuld.plm import vocab as V  # noqa: E402
from skuld.plm.model import MLM, Config  # noqa: E402
from skuld.plm.windows import window_plan  # noqa: E402

CONFIG = dict(vocab_size = 32, n_targets = 22, d = 32, n_layer = 2, n_head = 2, max_len = 34)


@pytest.fixture(scope = 'module')
def tiny(tmp_path_factory):
    """A tiny model with random weights, saved as the real weights are ('config' and 'model')."""
    torch.manual_seed(7)
    path = tmp_path_factory.mktemp('tiny') / 'tiny.pt'
    torch.save({'config': CONFIG, 'model': MLM(Config(**CONFIG)).state_dict()}, path)
    return path


@pytest.fixture(scope = 'module')
def scorer(tiny):
    return S.Scorer(tiny, threads = 1, device = 'cpu', dtype = 'fp32')


def proteins(lengths, seed = 3):
    rng = np.random.default_rng(seed)
    letters = np.array(list('ACDEFGHIKLMNPQRSTVWY'))
    return ['M' + ''.join(rng.choice(letters, n - 1)) for n in lengths]


def direct(scorer, seq):
    """The protein's sum made from the model's outputs directly: each window run on its own (one row, no padding), each
    residue's log p* = log(0.025 q / (0.525 - 0.5 q)), q the model's probability of the residue, taken from the window
    that scores it; the first residue left out."""
    plan, pick = window_plan(len(seq), scorer.max_residues, V.CLS, V.EOS)
    logp = np.empty(len(seq))
    for j, (s, e, left, right) in enumerate(plan):
        ids = torch.tensor([[left] + [int(V.BYTE_TO_ID[ord(c)]) for c in seq[s:e]] + [right]])
        with torch.no_grad():
            p = torch.softmax(scorer.model(ids).float(), dim = -1)[0, 1:-1]
        q = p[torch.arange(e - s), ids[0, 1:-1] - V.FIRST_RESIDUE].clamp(max = 1.0).double().numpy()
        here = pick[s:e] == j
        logp[s:e][here] = np.log(0.025 * q / (0.525 - 0.5 * q))[here]
    return len(seq) - 1, float(logp[1:].sum())


def test_sums_as_made_directly(scorer):
    """Short proteins, one of exactly the model's 32 residues, and longer ones scored in windows (up to 120 residues,
    five windows): the residues scored, and the sums as made from the model's outputs directly."""
    seqs = proteins([5, 20, 32, 33, 50, 64, 100, 120])
    got = S.score_with(scorer, seqs)
    for seq, (n, total) in zip(seqs, got):
        want_n, want = direct(scorer, seq)
        assert n == want_n == len(seq) - 1
        assert abs(total - want) < 1e-3, (len(seq), total, want)
        assert total == round(total, 4)


def test_batches_alike(scorer):
    """The same scores in padded batches of mixed lengths, in batches of equal lengths without padding, and for a protein
    scored on its own."""
    seqs = proteins([30, 30, 30, 31, 45, 45, 60, 90], seed = 5)
    padded = S.score_with(scorer, seqs, max_tokens = 400)
    # small batches: every length fills enough of one to get batches of its own, without padding
    exact = S.score_with(scorer, seqs, max_tokens = 128, exact = True)
    alone = [S.score_with(scorer, [seq])[0] for seq in seqs]
    for a, b, c in zip(padded, exact, alone):
        assert a[0] == b[0] == c[0]
        assert abs(a[1] - b[1]) < 1e-3 and abs(a[1] - c[1]) < 1e-3


def test_a_protein_given_twice(scorer, monkeypatch):
    """A protein that occurs twice is scored once, and both get its score."""
    seqs = proteins([40, 25, 40], seed = 9)
    seqs[2] = seqs[0]
    rows = []
    log_p = scorer.log_p
    monkeypatch.setattr(scorer, 'log_p', lambda pieces, *a, **k: rows.append(len(pieces)) or log_p(pieces, *a, **k))
    got = S.score_with(scorer, seqs)
    assert got[0] == got[2]
    assert rows == [len(window_plan(40, 32, V.CLS, V.EOS)[0]) + 1]


class Harmless:
    """Stands for any object that is not a tensor or a plain value."""


def test_only_tensors_loaded(tiny, tmp_path):
    """A weights file that holds another kind of object is refused (torch.load with weights_only=True): loading a model
    can then never run code from the file."""
    w = torch.load(tiny, weights_only = True)
    w['extra'] = Harmless()
    bad = tmp_path / 'bad.pt'
    torch.save(w, bad)
    with pytest.raises(pickle.UnpicklingError):
        S.Scorer(bad, threads = 1, device = 'cpu', dtype = 'fp32')
