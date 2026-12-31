"""Windowing, training, evaluation and lookup baselines."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import GrooveTransformer, SmallLSTM, n_params

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
FEATS = {"score": ("phi", "log_dur", "log_spb"), "grid": ("phi", "log_dur", "vel_ctx")}


@dataclass
class Config:
    name: str
    track: str = "score"          # score | grid
    model: str = "transformer"    # transformer | lstm
    seed: int = 0
    split_seed: int = 0
    feats: tuple = ()             # default: FEATS[track]
    targets: tuple = ("dt", "dv")
    loss_weights: tuple = (1.0, 1.0)
    ctx: int = 32
    causal: bool = True
    use_pos: bool = True
    use_pitch: bool = True
    data_tag: str = ""            # "", "_narrow", "_wide": tempo-curve width
    random_windows: bool = False  # LEAKY: windows shuffled across splits
    epochs: int = 50
    patience: int = 10
    batch: int = 512
    lr: float = 3e-4
    wd: float = 0.01
    drop: float = 0.1
    d: int = 128                  # transformer width

    def __post_init__(self):
        self.feats = tuple(self.feats) or FEATS[self.track]


class Store:
    """Note arrays plus performance boundaries, split labels and groups."""

    def __init__(self, cfg: Config, arrays=None, split=None, group=None):
        if arrays is None:
            arrays = dict(np.load(PROC / f"{cfg.track}{cfg.data_tag}.npz"))
            idx = pd.read_csv(PROC / "score_index.csv" if cfg.track == "score"
                              else ROOT / "results/maestro_splits.csv")
            split, group = idx[f"split{cfg.split_seed}"].to_numpy(str), idx["group"].to_numpy()
        self.a, self.off = arrays, arrays["offsets"]
        self.split, self.group = np.asarray(split), np.asarray(group)
        assert len(self.split) == len(self.off) - 1
        self.x = np.stack([arrays[f] for f in cfg.feats], 1).astype(np.float32)
        self.y = np.stack([arrays[t] for t in cfg.targets], 1).astype(np.float32)
        self.pitch = arrays["pitch"].astype(np.int64)
        self.perf = np.repeat(np.arange(len(self.off) - 1), np.diff(self.off))

    def notes(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split[self.perf] == split)


def windows(off, perfs, ctx, stride, lead):
    """(start, lo, hi) rows. A window covers [start, start+ctx); indices outside
    the performance [lo, hi) are padding. Scoring positions lead..lead+stride
    partition every performance exactly once."""
    rows = []
    for p in perfs:
        lo, hi = off[p], off[p + 1]
        s = np.arange(lo, hi, stride) - lead
        rows.append(np.stack([s, np.full_like(s, lo), np.full_like(s, hi)], 1))
    return np.concatenate(rows)


def make_model(cfg: Config):
    if cfg.model == "lstm":
        return SmallLSTM(len(cfg.feats), causal=cfg.causal, n_out=len(cfg.targets))
    return GrooveTransformer(len(cfg.feats), cfg.ctx, causal=cfg.causal, use_pos=cfg.use_pos,
                             use_pitch=cfg.use_pitch, drop=cfg.drop, d=cfg.d, ff=4 * cfg.d,
                             n_out=len(cfg.targets))


def geometry(cfg):
    stride = max(1, cfg.ctx // 2)
    return stride, (cfg.ctx - stride if cfg.causal else cfg.ctx // 4)


NAMES = {"dt": "timing", "dv": "velocity", "dv_leaky": "velocity", "tempo": "tempo"}


def metrics(y, p, names=("timing", "velocity")):
    e = np.abs(y - p)
    out = {}
    for j, n in enumerate(names):
        k = 1e3 if n == "timing" else 1.0
        out[f"{n}_mae"] = float(e[:, j].mean(dtype=np.float64) * k)
        sp = float(p[:, j].std())
        out[f"{n}_r"] = float(np.corrcoef(y[:, j], p[:, j])[0, 1]) if sp > 1e-7 else 0.0
        out[f"{n}_sd_ratio"] = sp / float(y[:, j].std())
    return out


class Runner:
    def __init__(self, cfg: Config, store: Store | None = None, device=None):
        self.cfg, self.s = cfg, store or Store(cfg)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = self.s
        tr = s.notes("train")
        self.stats = dict(xm=s.x[tr].mean(0, dtype=np.float64), xs=s.x[tr].std(0, dtype=np.float64) + 1e-8,
                          ym=s.y[tr].mean(0, dtype=np.float64), ys=s.y[tr].std(0, dtype=np.float64) + 1e-8)
        z = lambda v, m, sd: torch.tensor(((v - m) / sd).astype(np.float32), device=self.dev)
        self.x, self.y = z(s.x, self.stats["xm"], self.stats["xs"]), z(s.y, self.stats["ym"], self.stats["ys"])
        self.pitch = torch.tensor(s.pitch, device=self.dev)
        self.ar = torch.arange(cfg.ctx, device=self.dev)
        self.stride, self.lead = geometry(cfg)

    def win(self, split):
        w = windows(self.s.off, np.flatnonzero(self.s.split == split), self.cfg.ctx, self.stride, self.lead)
        return torch.tensor(w, device=self.dev)

    def batch(self, w):
        i = w[:, :1] + self.ar
        ok = (i >= w[:, 1:2]) & (i < w[:, 2:3])
        i = torch.where(ok, i, w[:, 1:2])
        return self.x[i], self.pitch[i], self.y[i], ok, i

    def forward(self, m, x, p, ok):
        # bf16 forces PyTorch's slow LSTM path (18x slower), so the LSTM runs in float32
        with torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda" and self.cfg.model != "lstm"):
            return m(x, p, ok).float()

    @torch.no_grad()
    def predict(self, m, w):
        """z-scored predictions and note indices; every note exactly once."""
        m.eval()
        P, I = [], []
        for b in w.split(max(64, 4096 * 32 // self.cfg.ctx)):       # same notes per batch for any window
            x, p, _, ok, i = self.batch(b)
            q = self.forward(m, x, p, ok)
            sl = slice(self.lead, self.lead + self.stride)
            k = ok[:, sl]
            P.append(q[:, sl][k])
            I.append(i[:, sl][k])
        return torch.cat(P), torch.cat(I)

    def fit(self, log=False, score=("val", "test")):
        """Train, keep the best validation epoch, then score the listed splits."""
        c = self.cfg
        torch.manual_seed(c.seed)
        t0 = time.time()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = make_model(c).to(self.dev)
        opt = torch.optim.AdamW(m.parameters(), c.lr, weight_decay=c.wd)
        lw = torch.tensor(c.loss_weights, device=self.dev)
        W = {k: self.win(k) for k in dict.fromkeys(("train", "val", *score))}
        if c.random_windows:
            allw = torch.cat(list(W.values()))
            allw = allw[torch.randperm(len(allw), generator=torch.Generator().manual_seed(1000 + c.seed)).to(self.dev)]
            a, b = int(.7 * len(allw)), int(.85 * len(allw))
            W = dict(train=allw[:a], val=allw[a:b], test=allw[b:])
        best, state, bad, hist = np.inf, None, 0, []
        for ep in range(1, c.epochs + 1):
            m.train()
            for b in W["train"][torch.randperm(len(W["train"]), device=self.dev)].split(c.batch):
                x, p, y, ok, _ = self.batch(b)
                loss = (((self.forward(m, x, p, ok) - y).abs() * lw).sum(-1) * ok).sum() / ok.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            q, i = self.predict(m, W["val"])
            v = float(((q - self.y[i]).abs() * lw).sum(-1).mean())
            hist.append(v)
            if log:
                print(ep, round(v, 5), flush=True)
            if v < best:
                best, bad, best_ep = v, 0, ep
                state = {k: t.detach().clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= c.patience:
                    break
        m.load_state_dict(state)
        out = {"config": asdict(c), "params": n_params(m), "best_epoch": best_ep, "epochs_run": ep, "val_history": hist}
        preds = {}
        for sp in score:
            q, i = self.predict(m, W[sp])
            i = i.cpu().numpy()
            q = (q.cpu().numpy() * self.stats["ys"] + self.stats["ym"]).astype(np.float32)
            o = np.argsort(i)
            preds[sp] = (i[o], q[o])
            out[sp] = metrics(self.s.y[i[o]], q[o], [NAMES[k] for k in c.targets])
        out["seconds"] = time.time() - t0
        if self.dev.type == "cuda":
            out["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        return m, out, preds


def baselines(s: Store, seed=0) -> dict[str, np.ndarray]:
    """Predictions for the test notes; everything is fitted on train only."""
    tr, te = s.notes("train"), s.notes("test")
    phi = s.a["phi"]
    b = np.minimum((phi * 48).round().astype(int), 47)       # 48 bins: 16ths and triplets
    key2 = b * 11 + s.pitch // 12
    y = s.y
    mean = y[tr].mean(0, dtype=np.float64)

    def lookup(key, stat):
        d = pd.DataFrame(y[tr]).groupby(key[tr])
        t = getattr(d, stat)()[d.size() >= 50]
        fb = getattr(pd.DataFrame(y[tr]), stat)().to_numpy()
        return t.reindex(key[te]).fillna(dict(enumerate(fb))).to_numpy()

    rng = np.random.default_rng(seed)
    return {"none": np.zeros((len(te), 2)),
            "random": rng.normal(mean, y[tr].std(0, dtype=np.float64), (len(te), 2)),
            "avg_global": np.tile(mean, (len(te), 1)),
            "avg_beat_position": lookup(b, "mean"),
            "median_position_octave": lookup(key2, "median")}


def cluster_bootstrap(err: np.ndarray, groups: np.ndarray, n=2000, seed=0):
    """95% interval for the note-weighted mean of err, resampling whole groups."""
    g, inv = np.unique(groups, return_inverse=True)
    S = np.stack([np.bincount(inv, err[:, j]) for j in range(err.shape[1])], 1)
    N = np.bincount(inv)
    r = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(S[r].sum(1) / N[r].sum(1)[:, None], [2.5, 97.5], axis=0)
