"""GrooveTransformer and the small LSTM baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoteEncoder(nn.Module):
    """x_i = [continuous features, E_p(pitch class), E_o(octave)] -> d."""

    def __init__(self, n_cont: int, d: int, use_pitch: bool = True):
        super().__init__()
        self.use_pitch = use_pitch
        self.cont = nn.Linear(n_cont, 16)
        self.pc, self.oct = nn.Embedding(12, 24), nn.Embedding(11, 4)
        self.proj = nn.Linear(16 + 24 + 4, d)

    def forward(self, cont, pitch, valid):
        e = torch.cat([self.pc(pitch % 12), self.oct(pitch // 12)], -1)
        if not self.use_pitch:
            e = torch.zeros_like(e)
        return self.proj(torch.cat([self.cont(cont), e], -1)) * valid[..., None]


class Block(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.h, self.drop = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        p = self.drop if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)


class GrooveTransformer(nn.Module):
    def __init__(self, n_cont=3, ctx=32, d=128, layers=3, heads=4, ff=512, drop=0.1,
                 causal=True, use_pos=True, use_pitch=True, n_out=2):
        super().__init__()
        self.causal, self.use_pos = causal, use_pos
        self.enc = NoteEncoder(n_cont, d, use_pitch)
        self.pos = nn.Parameter(torch.randn(ctx, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, n_out))

    def forward(self, cont, pitch, valid):
        L = cont.shape[1]
        x = self.enc(cont, pitch, valid)
        if self.use_pos:
            x = x + self.pos[:L]
        m = valid[:, None, None, :].expand(-1, 1, L, L)
        if self.causal:
            m = m & torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        m = m | torch.eye(L, dtype=torch.bool, device=x.device)   # padding rows must attend to something
        for b in self.blocks:
            x = b(x, m)
        return self.head(self.norm(x))


class SmallLSTM(nn.Module):
    def __init__(self, n_cont=3, hidden=96, causal=True, n_out=2, **_):
        super().__init__()
        self.enc = NoteEncoder(n_cont, 64)
        self.rnn = nn.LSTM(64, hidden, batch_first=True, bidirectional=not causal)
        self.head = nn.Linear(hidden * (1 if causal else 2), n_out)

    def forward(self, cont, pitch, valid):
        return self.head(self.rnn(self.enc(cont, pitch, valid))[0])


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
