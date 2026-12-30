import numpy as np
import pytest
import torch

from groove.engine import Config, Runner, Store, baselines, cluster_bootstrap, geometry, windows
from groove.model import GrooveTransformer, SmallLSTM, n_params


def inputs(L=32):
    torch.manual_seed(0)
    return torch.randn(2, L, 3), torch.randint(21, 109, (2, L)), torch.ones(2, L, dtype=torch.bool)


def test_parameter_count_matches_report():
    assert n_params(GrooveTransformer()) == 613_710


@pytest.mark.parametrize("m", [GrooveTransformer(), SmallLSTM()])
def test_causal(m):
    m.eval()
    x, p, ok = inputs()
    a = m(x, p, ok)
    x2, p2 = x.clone(), p.clone()
    x2[:, 20:] += 5
    p2[:, 20:] = 50
    b = m(x2, p2, ok)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5) and not torch.allclose(a[:, 20:], b[:, 20:])


def test_bidirectional_sees_future():
    m = GrooveTransformer(causal=False).eval()
    x, p, ok = inputs()
    x2 = x.clone()
    x2[:, 20:] += 5
    assert not torch.allclose(m(x, p, ok)[:, :20], m(x2, p, ok)[:, :20])


@pytest.mark.parametrize("m", [GrooveTransformer(), SmallLSTM()])
def test_padding_content_is_ignored(m):
    m.eval()
    x, p, ok = inputs()
    ok[:, :10] = False
    x2 = x.clone()
    x2[:, :10] = 99
    a = m(x, p, ok)
    assert torch.isfinite(a).all() and torch.allclose(a[:, 10:], m(x2, p, ok)[:, 10:], atol=1e-5)


@pytest.mark.parametrize("ctx,causal", [(1, True), (8, True), (32, True), (32, False), (128, True)])
def test_windows_score_each_note_once(ctx, causal):
    c = Config("t", ctx=ctx, causal=causal)
    st, lead = geometry(c)
    off = np.array([0, 70, 205])
    seen = []
    for s, lo, hi in windows(off, [0, 1], ctx, st, lead):
        i = np.arange(s + lead, s + lead + st)
        seen += i[(i >= lo) & (i < hi)].tolist()
    assert sorted(seen) == list(range(205))


def toy(signal=True, n=60, L=100):
    r = np.random.default_rng(0)
    N = n * L
    phi = r.integers(0, 4, N) / 4
    y = (phi - .4) * .1 * signal + r.normal(0, .01, N)
    a = dict(phi=phi, log_dur=r.normal(size=N), log_spb=np.zeros(N), pitch=r.integers(21, 109, N),
             dt=y, dv=y * 100, offsets=np.arange(0, N + 1, L))
    sp = np.array(["train"] * 40 + ["val"] * 10 + ["test"] * 10)
    return Store(Config("t"), a, sp, np.arange(n))


def test_learns_signal_and_is_deterministic():
    s = toy()
    c = Config("t", epochs=6, batch=32, lr=1e-3)
    runs = [Runner(c, s, "cpu").fit() for _ in range(2)]
    zero = np.abs(s.y[s.notes("test"), 0]).mean() * 1e3
    assert runs[0][1]["test"]["timing_mae"] < .5 * zero
    assert np.allclose(runs[0][2]["test"][1], runs[1][2]["test"][1])


def test_statistics_and_baselines_use_train_only():
    s = toy()
    a = Runner(Config("t"), s, "cpu").stats
    b0 = baselines(s)
    te = s.notes("test")
    s.y[te] += 100
    s.x[te] += 100
    b = Runner(Config("t"), s, "cpu").stats
    assert all(np.allclose(a[k], b[k]) for k in a)
    assert all(np.allclose(v, baselines(s)[k]) for k, v in b0.items())


def test_bootstrap_interval_covers_mean():
    r = np.random.default_rng(0)
    e = r.random((5000, 2))
    lo, hi = cluster_bootstrap(e, np.repeat(np.arange(50), 100))
    assert (lo < e.mean(0)).all() and (hi > e.mean(0)).all()
