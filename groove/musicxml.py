"""Minimal MusicXML reader: notes, articulations and expression markings of a piano score."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
LEVEL = dict(pppp=-5, ppp=-4, pp=-3, p=-2, mp=-1, mf=0, f=1, ff=2, fff=3, ffff=4)
SOFT_AFTER = dict(fp=-2, sfp=-2, sfpp=-3)            # an accent, then this level
ACCENT = {"sf", "sfz", "fz", "sffz", "rf", "rfz", "fp", "sfp", "sfpp"}
SLOW = re.compile(r"\b(rit|rall|riten|ritard|slentando|smorz|calando|allarg)")
TEMPO = re.compile(r"tempo|allegr|adagio|andant|presto|lento|largo|vivace|moderato")


def read_score(path):
    """(notes, events, measures). Positions are quarter notes from the start of their measure.

    notes: m, off, dur, pitch, attr (ties merged into the first note; grace notes dropped)
    events: m, off, kind in {level, sforz, wedge, rit, atempo}, value
    measures: number, length (quarters), beat_type
    """
    notes, events, meas = [], [], {}
    for part in ET.parse(path).getroot().iter("part"):
        div, sig, bt, tr = 1, 4.0, 4, 0
        open_ties = {}
        for mi, me in enumerate(part.iter("measure")):
            t = last = far = 0
            for el in me:
                if el.tag == "attributes":
                    div = int(el.findtext("divisions") or div)
                    tr = int(el.findtext("transpose/chromatic") or tr)
                    if (el.findtext("time/beats") or "").isdigit():
                        bt = int(el.findtext("time/beat-type"))
                        sig = 4 * int(el.findtext("time/beats")) / bt
                elif el.tag in ("forward", "backup"):
                    t += (1 if el.tag == "forward" else -1) * float(el.findtext("duration") or 0)
                elif el.tag == "note":
                    d = float(el.findtext("duration") or 0)
                    at = last if el.find("chord") is not None else t
                    if el.find("chord") is None:
                        last, t = t, t + d
                    if el.find("pitch") is None or el.find("grace") is not None:
                        continue
                    p = 12 * (int(el.findtext("pitch/octave")) + 1) + STEP[el.findtext("pitch/step")] + int(float(el.findtext("pitch/alter") or 0)) + tr
                    ties = {x.get("type") for x in el.findall("tie")}
                    if "stop" in ties and p in open_ties:
                        notes[open_ties[p]][2] += d / div
                        if "start" not in ties:
                            del open_ties[p]
                        continue
                    attr = {x.tag for n in el.findall("notations") for x in n.iter()}
                    notes.append([mi, at / div, d / div, p, " ".join(sorted(attr))])
                    if "start" in ties:
                        open_ties[p] = len(notes) - 1
                elif el.tag == "direction":
                    at = (t + float(el.findtext("offset") or 0)) / div
                    for c in (c for ty in el.iter("direction-type") for c in ty):
                        if c.tag == "dynamics":
                            for x in c:
                                n = x.tag if x.tag != "other-dynamics" else (x.text or "").strip().lower()
                                if n in ACCENT:
                                    events.append((mi, at, "sforz", 1))
                                v = LEVEL.get(n, SOFT_AFTER.get(n))
                                if v is not None:
                                    events.append((mi, at, "level", v))
                        elif c.tag == "wedge" and c.get("type") in ("crescendo", "diminuendo", "stop"):
                            events.append((mi, at, "wedge", {"crescendo": 1, "diminuendo": -1, "stop": 0}[c.get("type")]))
                        elif c.tag == "words" and c.text:
                            w = c.text.lower()
                            if SLOW.search(w):
                                events.append((mi, at, "rit", 1))
                            elif TEMPO.search(w):
                                events += [(mi, at, "rit", 0), (mi, at, "atempo", 1)]
                            if "decresc" in w or re.search(r"\bdim", w):
                                events.append((mi, at, "wedge", -1))
                            elif "cresc" in w:
                                events.append((mi, at, "wedge", 1))
                            m = re.search(r"\b(ppp|pp|p|mp|mf|f|ff|fff)\b", w)
                            if m and len(w.strip()) <= 12:
                                events.append((mi, at, "level", LEVEL[m[1]]))
                far = max(far, t)
            n = re.sub(r"\D", "", me.get("number") or "")
            old = meas.get(mi, (0, 0, 4))
            meas[mi] = (int(n) if n else old[0], max(old[1], far / div) or sig, bt)
    return (pd.DataFrame(notes, columns=["m", "off", "dur", "pitch", "attr"]),
            pd.DataFrame(events, columns=["m", "off", "kind", "value"]),
            pd.DataFrame([meas[i] for i in range(len(meas))], columns=["number", "length", "beat_type"]))
