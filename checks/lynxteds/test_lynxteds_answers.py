"""LynxTEDS, as installed (in CI: fresh from PyPI), against IBM's scores recorded in answers.json.gz.

LynxTEDS promises IBM's TEDS-S to the last bit and IBM's TEDS within floating point rounding; this file holds it to both, on 369
table pairs. The scores were made by record_answers.py with IBM's code (reproduce/lynxtsr_repro/teds.py), and the last test runs
that code again, so a wrong file cannot pass unseen.

    python -m pytest checks/lynxteds -q
"""
import gzip
import json
import sys
from pathlib import Path

import pytest

import lynxteds
from lynxteds import TEDS, teds, teds_s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = json.load(gzip.open(HERE / "answers.json.gz", "rt", encoding="utf-8"))
PAIRS = [(p["pred"], p["true"]) for p in DATA["pairs"]]
S = [p["teds_s"] for p in DATA["pairs"]]
T = [p["teds"] for p in DATA["pairs"]]
ROUNDING = 1e-12


def _differ(got, want, exact=True, show=5):
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if (g != w if exact else abs(g - w) > ROUNDING)]
    lines = [f"pair {i}: LynxTEDS {g!r}, IBM {w!r}" for i, g, w in bad[:show]]
    return f"{len(bad)} of {len(want)} pairs differ (lynxteds {lynxteds.__version__}):\n" + "\n".join(lines) if bad else ""


def test_the_answers_tell_scores_apart():
    assert len(PAIRS) == 369
    assert len(set(S)) > 100 and S.count(1.0) < len(S) // 2 and min(S) == 0.0      # not one score repeated
    assert sum(t < s for s, t in zip(S, T)) > 100                                      # the text changes TEDS on many pairs


def test_teds_s_to_the_last_bit():
    assert not (msg := _differ([teds_s(p, t) for p, t in PAIRS], S)), msg


def test_teds_within_rounding():
    assert not (msg := _differ([teds(p, t) for p, t in PAIRS], T, exact=False)), msg


def test_the_class_gives_the_same():
    s, t = TEDS(structure_only=True), TEDS(structure_only=False)
    assert not (msg := _differ([s.evaluate(p, g) for p, g in PAIRS], S)), msg
    assert not (msg := _differ([t.evaluate(p, g) for p, g in PAIRS], T, exact=False)), msg


def test_the_batch_on_two_processes_gives_the_same():
    preds, trues = [p for p, _ in PAIRS], [t for _, t in PAIRS]
    assert not (msg := _differ(TEDS(structure_only=True, n_jobs=2).batch_evaluate_html(preds, trues), S)), msg


def test_ibm_still_gives_the_recorded_answers():
    pytest.importorskip("apted")
    pytest.importorskip("distance")
    sys.path.insert(0, str(ROOT / "reproduce"))
    from lynxtsr_repro.teds import TEDS as IBM

    s, t = IBM(structure_only=True), IBM(structure_only=False)
    assert [s.evaluate(p, g) for p, g in PAIRS] == S
    assert [t.evaluate(p, g) for p, g in PAIRS] == T
