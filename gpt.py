"""Day 1, steps 6 and 7. Class bodies copied from d01_gpt_from_scratch.ipynb."""
import math
import torch
from torch import nn
from torch.nn import functional as F

T = 256

class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, ctx, flash=True):
        super().__init__()
        self.n_head, self.flash = n_head, flash
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx, dtype=torch.bool)), persistent=False)

    def forward(self, x):
        Bn, Tn, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = [t.view(Bn, Tn, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]  # [B, H, T, hd]
        if self.flash:   # fused kernel: same maths, faster, less memory
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:            # the maths, step by step
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))            # [B, H, T, T] similarity scores
            att = att.masked_fill(~self.mask[:Tn, :Tn], float("-inf"))         # no looking at the future
            att = att.softmax(dim=-1)                                          # each row sums to 1
            y = att @ v                                                        # weighted average of values
        return self.proj(y.transpose(1, 2).reshape(Bn, Tn, C))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc, self.proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))

class Block(nn.Module):
    def __init__(self, d, n_head, ctx):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, n_head, ctx)
        self.ln2, self.mlp = nn.LayerNorm(d), MLP(d)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class GPT1(nn.Module):
    def __init__(self, vocab, d=256, n_layer=6, n_head=8, ctx=T):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_head, ctx) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight          # weight tying
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
