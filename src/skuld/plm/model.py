"""pLM-109Mf's network: a small ESM-C-style encoder for masked language modelling.

Pre-norm transformer layers with QK-LayerNorm over the full width, rotary position embeddings (GPT-NeoX half split, base
10^4), SwiGLU feed-forward blocks, bias-free linear maps inside the layers, and ESM C's two-layer output head. The head
predicts only the 22 residues, so the softmax never puts probability on special tokens or ambiguity codes. A batch is
[B, L] token ids with <pad> tokens masked out of the attention's keys.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32
    n_targets: int = 22
    d: int = 512
    n_layer: int = 12
    n_head: int = 8
    rope_base: float = 10_000.0
    max_len: int = 512
    init_std: float = 0.02

    @property
    def d_ff(self):
        """8/3 of the width, rounded up to a multiple of 256, as in ESM C."""
        return int(math.ceil(8 * self.d / 3 / 256) * 256)


def rope_tables(d_head, max_len, base, device = None):
    """cos and sin tables for rotary embeddings, shape [max_len, d_head / 2]."""
    inv_freq = base ** (-torch.arange(0, d_head, 2, device = device, dtype = torch.float32) / d_head)
    angles = torch.outer(torch.arange(max_len, device = device, dtype = torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (i, i + d_head/2) of x, shape [B, H, L, d_head], by position-dependent angles."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[:x.shape[-2]].to(x.dtype)
    sin = sin[:x.shape[-2]].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim = -1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_head = cfg.d // cfg.n_head
        self.norm = nn.LayerNorm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias = False)
        self.q_norm = nn.LayerNorm(cfg.d, bias = False)
        self.k_norm = nn.LayerNorm(cfg.d, bias = False)
        self.out = nn.Linear(cfg.d, cfg.d, bias = False)

    def forward(self, x, cos, sin, key_mask = None):
        B, L, d = x.shape
        q, k, v = self.qkv(self.norm(x)).split(d, dim = -1)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.view(B, L, self.n_head, self.d_head).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask = key_mask)
        return self.out(o.transpose(1, 2).reshape(B, L, d))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d)
        self.w13 = nn.Linear(cfg.d, 2 * cfg.d_ff, bias = False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d, bias = False)

    def forward(self, x):
        a, b = self.w13(self.norm(x)).chunk(2, dim = -1)
        return self.w2(F.silu(a) * b)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = Attention(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, key_mask = None):
        x = x + self.attn(x, cos, sin, key_mask)
        return x + self.ffn(x)


class MLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.n_layer))
        self.final_norm = nn.LayerNorm(cfg.d)
        self.head = nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.GELU(), nn.LayerNorm(cfg.d), nn.Linear(cfg.d, cfg.n_targets))
        cos, sin = rope_tables(cfg.d // cfg.n_head, cfg.max_len, cfg.rope_base)
        self.register_buffer('cos', cos, persistent = False)
        self.register_buffer('sin', sin, persistent = False)

    def hidden(self, ids, pad_id = 0):
        """Final hidden vectors [B, L, d]; <pad> keys are masked."""
        key_mask = (ids != pad_id)[:, None, None, :]
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, key_mask)
        return self.final_norm(x)

    def forward(self, ids, pad_id = 0):
        """Logits over the 22 residues at every position, [B, L, n_targets]."""
        return self.head(self.hidden(ids, pad_id))
