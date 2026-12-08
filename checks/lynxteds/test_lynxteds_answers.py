"""The reproduce scorer's TEDS-S step (reproduce/lynxtsr_repro/score.py, teds_struct) against IBM's scores recorded in answers.json.gz.

The scorer runs on LynxTEDS by default (in CI: installed fresh from PyPI) and on IBM's code with scorer="ibm"; both must give the
recorded score of every pair to the last bit.  The scores were made by record_answers.py with IBM's code itself
(reproduce/lynxtsr_repro/teds.py) on 369 table pairs; the one pair with no truth is dropped by the scorer, as in a real run.

    python -m pytest checks/lynxteds -q
"""
import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))

from lynxtsr_repro.score import scorer_name, teds_struct  # noqa: E402

DATA = json.load(gzip.open(HERE / "answers.json.gz", "rt", encoding="utf-8"))
NORM = {str(i): {"pred": p["pred"], "gt": p["true"]} for i, p in enumerate(DATA["pairs"])}
WANT = {str(i): 100.0 * p["teds_s"] for i, p in enumerate(DATA["pairs"]) if p["true"]}


def _differ(got, scorer, show=5):
    bad = [(i, got.get(i), w) for i, w in WANT.items() if got.get(i) != w]
    lines = [f"pair {i}: scorer {g!r}, IBM recorded {w!r}" for i, g, w in bad[:show]]
    return f"{len(bad)} of {len(WANT)} pairs differ ({scorer_name(scorer)}):\n" + "\n".join(lines) if bad else ""


def test_the_answers_tell_scores_apart():
    s = list(WANT.values())
    assert len(NORM) == 369 and len(WANT) == 368
    assert len(set(s)) > 100 and s.count(100.0) < len(s) // 2 and min(s) == 0.0      # not one score repeated


def test_the_scorer_on_lynxteds_gives_ibms_scores_to_the_last_bit():
    got = teds_struct(NORM, log=None)                                                 # the default: LynxTEDS
    assert set(got) == set(WANT)
    assert not (msg := _differ(got, "lynxteds")), msg


def test_the_scorer_on_ibms_code_gives_the_recorded_scores():
    pytest.importorskip("apted")
    pytest.importorskip("distance")
    got = teds_struct(NORM, workers=1, log=None, scorer="ibm")                       # IBM's code, with the equal-tree shortcut
    assert set(got) == set(WANT)
    assert not (msg := _differ(got, "ibm")), msg


def test_an_unknown_scorer_stops():
    with pytest.raises(ValueError):
        teds_struct(NORM, log=None, scorer="teds")
