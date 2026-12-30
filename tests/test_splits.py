import json

import numpy as np
import pandas as pd

from groove.splits import assign, build_groups, content_pairs, title_keys


def test_title_variants_link():
    k = [title_keys("Franz Schubert", "Sonata in C Minor, D958"),
         title_keys("Franz Schubert", "Sonata in C Minor, D. 958 (Complete)"),
         title_keys("Franz Schubert", "Sonata in A Major, D. 959"),
         title_keys("Johann Sebastian Bach / Ferruccio Busoni", "Chaconne, BWV 1004"),
         title_keys("Johann Sebastian Bach", "Chaconne BWV1004")]
    g = build_groups(k)
    assert g[0] == g[1] != g[2] and g[3] == g[4]


def test_content_links_mislabelled_copies():
    r = np.random.default_rng(0)
    a, b = r.integers(30, 90, 500), r.integers(30, 90, 500)
    assert set(content_pairs([a, b, a[100:300]])) == {(0, 2)}


def test_groups_never_straddle():
    g = np.repeat(np.arange(100), 3)
    s = assign(g, np.ones(300), 0)
    assert pd.DataFrame({"g": g, "s": s}).groupby("g").s.nunique().max() == 1
    assert set(s) == {"train", "val", "test"}


def test_real_splits_are_disjoint(processed):
    m = pd.read_csv(processed / "results/maestro_splits.csv")
    i = pd.read_csv(processed / "data/processed/score_index.csv")
    for k in range(4):
        c = f"split{k}"
        assert m.groupby("group")[c].nunique().max() == 1
        assert m.groupby(["canonical_composer", "canonical_title"])[c].nunique().max() == 1
        assert i.groupby("folder")[c].nunique().max() == 1
        assert i.groupby("midi_filename")[c].nunique().max() == 1
        # the two tracks agree, so neither can leak into the other
        j = i.merge(m[["midi_filename", c]], on="midi_filename", suffixes=("", "_m"))
        assert (j[c] == j[c + "_m"]).all()
        # one ASAP folder can have '_no_repeat' style variants of the same piece
        base = i.folder.str.replace(r"_(no|repeat).*$", "", regex=True)
        assert i.groupby(base)[c].nunique().max() == 1
    assert json.loads((processed / "results/data_log.json").read_text())["our_split_cross_pairs"] == 0
