"""Small, deterministic weight tables for the original Day 1 GPT1."""
import torch
from gpt import GPT1

words = ["i", "you", "me", "love"]


@torch.no_grad()
def build():
    # Keep the original modules and biases. Make all their values explicit.
    model = GPT1(vocab=4, d=4, n_layer=1, n_head=2, ctx=3).double()
    for parameter in model.parameters():
        parameter.zero_()
    block = model.blocks[0]
    for norm in (block.ln1, block.ln2, model.ln_f):
        norm.weight.fill_(1)
    model.tok.weight.copy_(torch.tensor([
        [2, 0, 0, -2], [0, 2, -2, 0], [3, -1, 1, -3], [1.5, 1.5, -1.5, -1.5]
    ]))
    model.pos.weight.copy_(torch.tensor([
        [-1, -1, 1, 1], [-0.5, -0.5, 0.5, 0.5], [0, 0, 0, 0]
    ]))
    # A Linear weight row is a dot product with four input numbers.
    s = torch.tensor([0.5, 0.5, 0., 0.], dtype=torch.float64)
    t = torch.tensor([0.5, -0.5, 0., 0.], dtype=torch.float64)
    zero = torch.zeros_like(s)
    qkv = block.attn.qkv
    qkv.weight.copy_(torch.stack([
        s, s, s, s,                 # Q
        -s, -s, s, s,               # K
        t, zero, zero, -s           # V
    ]))
    qkv.bias[[4, 5, 11]] = 1
    block.attn.proj.weight.copy_(torch.tensor([
        [-1, 0, 0, 1], [1, 0, 0, 1], [-1, 0, 0, -1], [1, 0, 0, -1]
    ]))
    # All 16 MLP units run. Only two start with nonzero weights.
    block.mlp.fc.weight[0] = t
    block.mlp.fc.weight[1] = -t
    block.mlp.proj.weight[:, :2].copy_(torch.tensor([
        [1, -1], [-1, 1], [1, -1], [-1, 1]
    ]))
    block.attn.flash = False
    return model
