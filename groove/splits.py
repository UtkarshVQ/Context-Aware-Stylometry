"""Composition-level splits.

MAESTRO titles are free text, so one piece can appear under several titles.
Performances are linked (union-find) when ANY of these agree:
  1. normalised composer + title;
  2. composer + catalogue number (Op./BWV/K./D./S./Hob./L./WoO ...);
  3. they are the same (n)ASAP score folder;
  4. they share a substantial amount of note content (pitch shingles).
Whole connected components are then assigned to train/val/test. Over-merging
only costs a little split balance; under-merging would leak.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict

import numpy as np

CATALOGUE = [
    ("op", r"\bop(?:us)?\.?\s*(?:posth\.?\s*)?(\d+)"), ("bwv", r"\bbwv\.?\s*(\d+)"),
    ("k", r"\bk(?:v|\.v\.)?\.?\s*(\d+)"), ("d", r"\bd\.?\s*(\d{2,3})\b"),
    ("s", r"\bs\.?\s*(\d{2,3})\b"), ("hob", r"\bhob\.?\s*([xvi]+\s*[:/]\s*\d+)"),
    ("l", r"\bl\.?\s*(\d{1,3})\b"), ("woo", r"\bwoo\.?\s*(\d+)"),
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.:/ ]", " ", s)).strip()


def composers(name: str) -> list[str]:
    """Surnames; 'Bach / Busoni' yields both so arrangements link to originals."""
    return [norm(p).split()[-1] for p in re.split(r"[/&]", str(name)) if norm(p)]


def title_keys(composer: str, title: str) -> set[str]:
    t = norm(title)
    keys = set()
    for c in composers(composer):
        keys.add(f"title|{c}|{re.sub(r'[^a-z0-9]', '', t)}")
        for tag, pat in CATALOGUE:
            for m in re.finditer(pat, t):
                keys.add(f"cat|{c}|{tag}{re.sub(r'[^a-z0-9]', '', m.group(1))}")
    return keys


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def shingles(pitch: np.ndarray, n: int = 12) -> np.ndarray:
    """Hashes of n-note pitch sequences (first pitch kept: same key required)."""
    if len(pitch) < n:
        return np.zeros(0, np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(pitch.astype(np.uint64), n)
    h = np.zeros(len(w), np.uint64)
    for j in range(n):
        h = h * np.uint64(1099511628211) + w[:, j] + np.uint64(1)
    return np.unique(h)


def content_pairs(pitches: list[np.ndarray], n: int = 12, min_shared: int = 20,
                  max_df: int = 60) -> dict[tuple[int, int], int]:
    """Pairs of performances sharing >= min_shared pitch shingles.

    Very common shingles (scales, trills; in > max_df files) are ignored.
    """
    sh = [shingles(p, n) for p in pitches]
    h = np.concatenate(sh)
    f = np.concatenate([np.full(len(s), i) for i, s in enumerate(sh)])
    o = np.argsort(h, kind="stable")
    h, f = h[o], f[o]
    cuts = np.flatnonzero(np.diff(h)) + 1
    st, en = np.r_[0, cuts], np.r_[cuts, len(h)]
    count: dict[tuple[int, int], int] = defaultdict(int)
    for a, b in zip(st, en):
        if 2 <= b - a <= max_df:
            g = sorted(f[a:b].tolist())
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    count[g[i], g[j]] += 1
    return {k: v for k, v in count.items() if v >= min_shared}


def build_groups(key_sets: list[set[str]], pairs=()) -> np.ndarray:
    uf, first = UnionFind(len(key_sets)), {}
    for i, ks in enumerate(key_sets):
        for k in ks:
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    for a, b in pairs:
        uf.union(a, b)
    return np.array([uf.find(i) for i in range(len(key_sets))])


def assign(groups: np.ndarray, weight: np.ndarray, seed: int = 0,
           frac=(0.70, 0.15, 0.15)) -> np.ndarray:
    """Assign whole groups to train/val/test, balancing `weight` (note counts).

    Groups are visited in a seeded hash order and go to the split furthest
    below its quota; groups too large for val/test always go to train.
    """
    ids = np.unique(groups)
    w = {g: float(weight[groups == g].sum()) for g in ids}
    total = sum(w.values())
    names = ("train", "val", "test")
    have = dict.fromkeys(names, 0.0)
    quota = dict(zip(names, [f * total for f in frac]))
    order = sorted(ids, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    out = {}
    for g in sorted(order, key=lambda g: w[g] <= 0.25 * quota["test"]):
        big = w[g] > 0.25 * quota["test"]
        s = "train" if big else max(names, key=lambda k: (quota[k] - have[k]) / quota[k])
        out[g] = s
        have[s] += w[g]
    return np.array([out[g] for g in groups])
