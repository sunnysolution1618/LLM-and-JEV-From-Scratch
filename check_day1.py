"""Optional check using the existing local TinyStories checkpoint from Day 1."""
from pathlib import Path
import math
import torch
from tokenizers import Tokenizer
from gpt import GPT1


@torch.no_grad()
def check(folder):
    torch.set_num_threads(1)
    tok = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    saved = torch.load(folder / 'gpt_d01.pt', weights_only=True, map_location='cpu')
    net = GPT1(**saved['config']).eval()
    net.load_state_dict(saved['model'])
    print(saved['config'])
    data = tok.encode('Lily had a')
    print('Tokens', data.tokens, 'IDs', data.ids)
    ids = torch.tensor([data.ids[:-1]])
    x = net.tok(ids) + net.pos(torch.arange(ids.size(1)))
    for number, block in enumerate(net.blocks, 1):
        a = block.attn
        B, T, C = x.shape
        q, k, v = [t.view(B, T, a.n_head, C // a.n_head).transpose(1, 2)
                   for t in a.qkv(block.ln1(x)).chunk(3, -1)]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        w = scores.masked_fill(~a.mask[:T, :T], -torch.inf).softmax(-1)
        heads = (w @ v).transpose(1, 2).reshape(B, T, C)
        r = x + a.proj(heads)
        x = r + block.mlp(block.ln2(r))
        print(f'Block {number} | head 1 at had | Lily {w[0,0,-1,0]:.4%}  had {w[0,0,-1,1]:.4%}')
    traced = net.head(net.ln_f(x))
    full, _ = net(ids)
    print('Max score difference', (traced - full).abs().max().item())
    torch.testing.assert_close(traced, full, atol=1e-4, rtol=1e-4)
    p = full[0, -1].softmax(-1)
    for i in p.topk(3).indices.tolist():
        print(repr(tok.decode([i])), f'{float(p[i]):.4%}')
    print('Loss for a', -math.log(float(p[data.ids[-1]])))


if __name__ == '__main__':
    import sys
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'runs/d01'
    check(folder)
