"""Scoring proteins with pLM-109Mf: for each candidate protein, the summed log-probability of its residues under the
model, the residue at each position predicted from the whole protein.

A protein (a candidate gene's translation from its start to the residue before its stop) is framed as <cls> residues <eos>.
A protein longer than the model's 510 residues is scored in windows of 510 that overlap by about half; the protein's own
ends keep <cls> and <eos>, the windows' cut ends get <CUT>, and each residue is scored once, in the window where it lies
farthest from a cut end. One ordinary forward pass per window; the 80/10/10 output p at each residue is turned back into
the context-only probability p* = 0.025 p / (0.525 - 0.5 p). The first residue (the M of the start codon) is left out of
the sum. The sums are rounded to 4 decimals, as the scores behind Skuld's calibration were written.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from skuld.plm import vocab as V
from skuld.plm.model import MLM, Config
from skuld.plm.windows import window_plan


class Scorer:
    """The model on a device: `dtype` fp32, or bf16 (autocast; on CUDA, where it is about three times as fast)."""

    def __init__(self, weights, threads = None, device = 'cpu', dtype = 'fp32'):
        if threads:
            torch.set_num_threads(threads)
        self.device, self.dtype = device, dtype
        # weights_only: the file holds tensors and plain values only, and nothing else is unpickled
        w = torch.load(weights, map_location = 'cpu', weights_only = True)
        self.model = MLM(Config(**w['config'])).eval()
        self.model.load_state_dict(w['model'])
        if device == 'cuda':
            torch.set_float32_matmul_precision('highest')  # fp32 means fp32 on CUDA too (no TF32), as on mps and cpu
        self.model.to(device)
        self.max_residues = w['config']['max_len'] - 2

    @torch.no_grad()
    def log_p(self, pieces, max_tokens = 16384, exact = False, exact_min = 0.25, log = None):
        """log p*(x_i | piece) and residue classes for every piece (residues, left token, right token), batched by
        length: rows sorted by length, a batch grows while rows x width <= max_tokens. With `exact`, rows of exactly the
        same length go into batches of their own and run without a padding mask (the same arithmetic: with no padding
        the mask is all true), so attention may use its fastest kernel. On CUDA the next batch is launched before the
        previous one's results are read."""
        rows = []
        for s, left, right in pieces:
            ids = np.empty(len(s) + 2, dtype = np.int64)
            ids[0], ids[-1] = left, right
            ids[1:-1] = V.BYTE_TO_ID[np.frombuffer(s.encode(), dtype = np.uint8)]
            rows.append(ids)
        lens = np.array([len(r) for r in rows], dtype = np.int64)
        order = np.argsort(lens, kind = 'stable')
        total = int((lens - 2).sum())
        batches = []  # (row indices, padded?) in length order
        if exact:
            groups = {}
            for j in order:
                groups.setdefault(int(lens[j]), []).append(j)
            rest = []
            for L in sorted(groups):
                g = np.array(groups[L], dtype = np.int64)
                per = max(1, max_tokens // L)
                if len(g) * L >= exact_min * max_tokens or len(g) >= per:
                    for k in range(0, len(g), per):
                        batches.append((g[k:k + per], False))
                else:
                    rest.extend(g.tolist())
            order_rest = np.array(rest, dtype = np.int64)
        else:
            order_rest = order
        i = 0
        while i < len(order_rest):
            n = 1
            while i + n < len(order_rest) and (n + 1) * lens[order_rest[i + n]] <= max_tokens:
                n += 1
            idx = order_rest[i:i + n]
            batches.append((idx, bool(lens[idx].min() != lens[idx].max())))
            i += n
        out = [None] * len(rows)
        cuda = self.device == 'cuda'
        amp = None if self.dtype == 'fp32' else torch.bfloat16
        done, t0, shown = 0, time.time(), time.time()

        def finish(idx, s_host, event):
            nonlocal done
            if event is not None:
                event.synchronize()
            s_np = s_host.numpy()
            for r, j in enumerate(idx):
                L = lens[j]
                out[j] = (s_np[r, 1:L - 1].copy(), rows[j][1:-1] - V.FIRST_RESIDUE)
                done += int(L) - 2

        pending = None
        model = self.model
        for idx, padded in batches:
            width = int(lens[idx].max())
            ids = np.full((len(idx), width), V.PAD, dtype = np.int64)
            for r, j in enumerate(idx):
                ids[r, :lens[j]] = rows[j]
            x = torch.from_numpy(ids)
            x = x.pin_memory().to(self.device, non_blocking = True) if cuda else x.to(self.device)

            def run(x, padded):
                if padded or not exact:
                    return model(x)
                h = model.embed(x)  # no <pad> in this batch: no mask
                for layer in model.layers:
                    h = layer(h, model.cos, model.sin, None)
                return model.head(model.final_norm(h))

            if amp is None:
                logits = run(x, padded)
            else:
                with torch.autocast(self.device, dtype = amp):
                    logits = run(x, padded)
            logp = F.log_softmax(logits.float(), dim = -1)
            tgt = (x - V.FIRST_RESIDUE).clamp(0, logp.shape[-1] - 1)
            q = torch.clamp(torch.exp(logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)), max = 1.0)
            s_dev = torch.log(0.025 * q / (0.525 - 0.5 * q))
            if cuda:
                s_host = torch.empty(s_dev.shape, dtype = torch.float32, pin_memory = True)
                s_host.copy_(s_dev, non_blocking = True)
                event = torch.cuda.Event()
                event.record()
            else:
                s_host, event = s_dev.cpu(), None
            if pending is not None:
                finish(*pending)
            pending = (idx, s_host, event)
            if log is not None and time.time() - shown > 30 and done:
                rate = done / (time.time() - t0)
                log(f'  {done:,} of {total:,} residues ({done / total:.0%}), {rate:,.0f}/s, about {(total - done) / rate / 60:.0f} min left')
                shown = time.time()
        if pending is not None:
            finish(*pending)
        return out


def device_and_dtype(device = 'auto'):
    """The device to score on, its number format, the tokens per batch and whether rows of equal length are batched on
    their own: on CUDA bf16, 32,768 and yes (as Skuld's runs on NVIDIA A100s); on Apple's GPU (mps) and the CPU fp32,
    16,384 and no (as the scores behind Skuld's calibration were made). 'auto': CUDA, else mps, else the CPU."""
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('--device cuda: PyTorch sees no CUDA GPU')
    elif device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('--device mps: PyTorch sees no Apple GPU')
    if device == 'cuda':
        return device, 'bf16', 32768, True
    return device, 'fp32', 16384, False


def score_with(scorer, proteins, max_tokens = 16384, exact = False, log = None):
    """[(residues scored, summed log p* rounded to 4 decimals)] for `proteins`, in their order: each a whole candidate
    protein, its first residue the start codon's M (left out of the sum). A protein that occurs more than once is scored
    once."""
    index, uniq = {}, []
    for seq in proteins:
        if seq not in index:
            index[seq] = len(uniq)
            uniq.append(seq)
    pieces, segs = [], []
    for seq in uniq:
        assert seq and '*' not in seq, 'an empty protein or a stop inside it'
        plan, pick = window_plan(len(seq), scorer.max_residues, V.CLS, V.EOS)
        segs.append((list(range(len(pieces), len(pieces) + len(plan))), [s for s, _, _, _ in plan], pick))
        pieces += [(seq[s:e], l, r) for s, e, l, r in plan]
    lp = scorer.log_p(pieces, max_tokens, exact, log = log)
    out = []
    for idx, starts, pick in segs:
        n = len(pick)
        logp = np.empty(n)
        for j, (p, s) in enumerate(zip(idx, starts)):
            m = pick == j
            logp[m] = lp[p][0][np.flatnonzero(m) - s]
        logp = logp[1:]
        out.append((len(logp), float(f'{float(logp.sum()):.4f}')))
    return [out[index[seq]] for seq in proteins]
