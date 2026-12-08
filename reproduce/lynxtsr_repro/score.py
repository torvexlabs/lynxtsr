"""TEDS-S (structure only, spans counted) as it is scored for every number in the paper.  Three steps:

  1. html   OTSL -> HTML with PaddleX's own converter (paddlex 3.7.2, convert_otsl_to_html)
  2. norm   OmniDocBench's table normalisation (its repository's table_post_process) on the ground truth and the prediction alike
  3. teds   TEDS-S times 100; the mean over the tables.  By default LynxTEDS (pip install lynxteds), our compiled TEDS: the same scores
            as the PubTabNet reference implementation to the last bit, 78 times faster on the paper's 20,498 tables.  scorer="ibm"
            runs that reference implementation itself (teds.py, IBM's code), the scorer of the paper's own runs.

  python -m lynxtsr_repro.score all  --otsl answers.json --gt gt.json --odb OmniDocBench --out scores.json [--scorer ibm]
  (or the three steps one by one: html --in --out | norm --preds --gt --odb --out | teds --norm --out [--scorer ibm])
"""
import argparse
import io
import json
import os
import sys
import time
import types

MAX_ROWS, MAX_COLS = 100, 100   # a prediction beyond this is clipped before conversion (it scores near zero either way)
SCORERS = ("lynxteds", "ibm")   # step 3: LynxTEDS (the default) or IBM's reference implementation, the same scores
_TPP = None
_TEDS = None


def J(p):
    return json.load(io.open(p, encoding="utf-8"))


def W(obj, p):
    json.dump(obj, io.open(p, "w", encoding="utf-8"), ensure_ascii=False)


# ---- 1. OTSL -> HTML ------------------------------------------------------------------------------------------------------------
def otsl_to_html(otsl, log=print):
    """{id: OTSL} -> {id: "<table>...</table>"}.  The converter needs a real character in every cell, hence the 'x'."""
    from paddlex.inference.pipelines.paddleocr_vl.uilts import convert_otsl_to_html
    out, fails, clipped = {}, 0, 0
    for cid, s in otsl.items():
        for t in ("<ched>", "<rhed>", "<srow>", "<ecel>"):
            s = s.replace(t, "<fcel>")
        rows = [r for r in s.split("<nl>") if r]
        if len(rows) > MAX_ROWS or any(r.count("<") > MAX_COLS for r in rows):
            clipped += 1
            rows = [r[: MAX_COLS * 7] for r in rows[:MAX_ROWS]]
            s = "<nl>".join(rows) + "<nl>"
        s = s.replace("<fcel>", "<fcel>x")
        try:
            out[cid] = convert_otsl_to_html(s)
        except Exception:
            fails += 1
            out[cid] = "<table><tr><td></td></tr></table>"
    if log:
        log("   html: %d converted, %d failed, %d clipped" % (len(out), fails, clipped))
    return out


# ---- 2. OmniDocBench's normalisation --------------------------------------------------------------------------------------------
def _bind_normaliser(odb_repo):
    """OmniDocBench's own table_post_process.  Its LaTeX-to-text pass rewrites cell text only, which a structure-only score never
    reads, so it is switched off with the repository's own switch (it is slow)."""
    global _TPP
    if _TPP is not None:
        return _TPP
    os.environ["OMNIDOCBENCH_DISABLE_LATEX_TO_TEXT"] = "1"
    import warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)       # the repository's own regex strings warn on new Pythons
    odb_repo = os.path.abspath(odb_repo)
    if odb_repo not in sys.path:
        sys.path.insert(0, odb_repo)
    for pkg, rel in (("src", "src"), ("src.core", "src/core"), ("src.core.preprocess", "src/core/preprocess")):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg); m.__path__ = [os.path.join(odb_repo, rel)]; sys.modules[pkg] = m
    from src.core.preprocess.table_postprocess import table_post_process
    _TPP = table_post_process
    return _TPP


def normalise(html_preds, gt, odb_repo, log=print, progress=None):
    """{id: html}, {id: {"html": ...}} -> {id: {"gt": ..., "pred": ...}}.  A prediction with no ground truth is dropped."""
    tpp = _bind_normaliser(odb_repo); t0 = time.time()
    ids = sorted(k for k in html_preds if k in gt); out = {}
    for i, c in enumerate(ids):
        out[c] = {"gt": tpp(gt[c]["html"]), "pred": tpp(html_preds[c])}
        if progress and i % 100 == 0:
            progress(i, "normalising")
    empty = [c for c in out if not out[c]["gt"]]
    if log:
        log("   norm: %d tables in %.0f s, ground truth empty after normalisation on %d (expect 0)" % (len(out), time.time() - t0, len(empty)))
    return out


# ---- 3. TEDS, structure only ----------------------------------------------------------------------------------------------------
def _teds():
    global _TEDS
    if _TEDS is None:
        try:
            from .teds import TEDS
        except ImportError:
            from teds import TEDS
        _TEDS = TEDS(structure_only=True)
    return _TEDS


def _one(args):
    cid, p, g = args
    try:
        return cid, 100.0 * _teds().evaluate(p, g)
    except Exception:
        return cid, None


def _tree(s):
    """a table as TEDS itself loads it (its parser, its tree, structure only), written out; None when there is no table."""
    from lxml import html
    d = html.fromstring(s, parser=html.HTMLParser(remove_comments=True, encoding="utf-8"))
    t = d.xpath("body/table")
    return _teds().load_html_tree(t[0]).bracket() if t else None


def _same_tree(p, g):
    try:
        a = _tree(p)
        return a is not None and a == _tree(g)
    except Exception:
        return False


def scorer_name(scorer="lynxteds"):
    """the scorer of step 3 as the report names it, with its version."""
    if scorer == "lynxteds":
        from importlib.metadata import version
        return "LynxTEDS %s" % version("lynxteds")
    return "IBM's TEDS (PubTabNet reference implementation)"


def _lynxteds(pairs, log, progress):
    """step 3 with LynxTEDS, in this process (it needs no workers): {id: TEDS-S x 100 or None}."""
    from lynxteds import teds_s
    t0 = time.time(); res = {}
    for c, p, g in pairs:
        try:
            res[c] = 100.0 * teds_s(p, g)
        except Exception:
            res[c] = None
        if progress and len(res) % 200 == 0:
            progress(len(res), "comparing")
    if progress:
        progress(len(res), "comparing")
    if log:
        log("   teds: %d tables in %.1f s with %s" % (len(res), time.time() - t0, scorer_name("lynxteds")))
    return res


def teds_struct(norm, workers=0, log=print, progress=None, skip_equal=True, scorer="lynxteds"):
    """{id: {"gt", "pred"}} -> {id: TEDS-S x 100 or None}.
    scorer: "lynxteds" (the default) or "ibm"; they give the same scores.  workers and skip_equal apply to "ibm" only.
    skip_equal: when the two tables, loaded by TEDS's own parser and tree loader, are the same tree, the edit distance is zero and
    the score is 100 by definition; the tree comparison (the slow part) is then not run.  It changes no score: on the 20,498
    tables of the paper's four benchmarks every pair it skips scored exactly 100 in the full computation.  skip_equal=False runs
    the full computation on every pair."""
    import multiprocessing as mp
    if scorer not in SCORERS:
        raise ValueError("scorer is 'lynxteds' or 'ibm', not %r" % (scorer,))
    pairs = [(c, v["pred"], v["gt"]) for c, v in norm.items() if v.get("gt") and v.get("pred") is not None]
    if scorer == "lynxteds":
        return _lynxteds(pairs, log, progress)
    workers = workers or max(1, (os.cpu_count() or 2))
    t0 = time.time(); res = {}; tasks = pairs
    if skip_equal:
        tasks = []
        for t in pairs:
            if _same_tree(t[1], t[2]):
                res[t[0]] = 100.0
            else:
                tasks.append(t)
    skipped = len(res)
    if progress:
        progress(len(res), "comparing")
    if workers <= 1:
        for t in tasks:
            c, v = _one(t); res[c] = v
            if progress and len(res) % 20 == 0:
                progress(len(res), "comparing")
    elif tasks:
        with mp.Pool(workers) as pool:
            for c, v in pool.imap_unordered(_one, tasks, chunksize=8):
                res[c] = v
                if progress and len(res) % 20 == 0:
                    progress(len(res), "comparing")
    if log:
        log("   teds: %d tables in %.1f min on %d workers with %s (%d equal trees answered without the comparison)" % (
            len(res), (time.time() - t0) / 60, workers, scorer_name("ibm"), skipped))
    return res


def mean_of(scores):
    vals = [v for v in scores.values() if v is not None]
    return sum(vals) / len(vals), len(vals)


def score(otsl_json, gt_json, odb_repo, out_json=None, workers=0, log=print, progress=None, skip_equal=True, scorer="lynxteds"):
    """the whole scorer: {id: OTSL} + {id: {"html"}} -> (mean TEDS-S, tables scored, {id: score}).
    progress(done, note): called as the work advances; done runs from 0 to twice the number of tables (normalising, then comparing)."""
    html_preds = otsl_to_html(J(otsl_json), log)
    norm = normalise(html_preds, J(gt_json), odb_repo, log, progress)
    n0 = len(norm)
    scores = teds_struct(norm, workers, log, (lambda d, note: progress(n0 + d, note)) if progress else None, skip_equal, scorer)
    m, n = mean_of(scores)
    if out_json:
        W({"mean": m, "n": n, "scorer": scorer_name(scorer), "scores": scores}, out_json)
    return m, n, scores


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["all", "html", "norm", "teds"])
    ap.add_argument("--otsl"); ap.add_argument("--gt"); ap.add_argument("--odb"); ap.add_argument("--out")
    ap.add_argument("--in", dest="inp"); ap.add_argument("--preds"); ap.add_argument("--norm"); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--scorer", choices=SCORERS, default="lynxteds", help="step 3: LynxTEDS (default) or IBM's code; the same scores")
    a = ap.parse_args()
    if a.step == "all":
        m, n, _ = score(a.otsl, a.gt, a.odb, a.out, a.workers, scorer=a.scorer); print("TEDS-S %.2f on %d tables" % (m, n))
    elif a.step == "html":
        W(otsl_to_html(J(a.inp)), a.out)
    elif a.step == "norm":
        W(normalise(J(a.preds), J(a.gt), a.odb), a.out)
    else:
        s = teds_struct(J(a.norm), a.workers, scorer=a.scorer); m, n = mean_of(s)
        W({"mean": m, "n": n, "scorer": scorer_name(a.scorer), "scores": s}, a.out)
        print("TEDS-S %.2f on %d tables" % (m, n))


if __name__ == "__main__":
    main()
