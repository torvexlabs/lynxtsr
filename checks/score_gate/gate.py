"""The score gate: LynxTSR's mean TEDS-S on OmniDocBench's 665 tables must not fall below the floor (95.00).

    python checks/score_gate/gate.py                        the 665 fetched from OmniDocBench at the pinned revision, every picture
                                                            and label checked by SHA-256; the model files from Hugging Face
    python checks/score_gate/gate.py --list L --gt G        a copy of the 665 already built (list.json and gt.json as prepare() writes)

The model is LynxTSR as installed (in CI: built from the commit), the FP32 files on the CPU at batch 16, the batch of the authors'
recorded FP32 run. The paper's chain scores it: PaddleX's converter, OmniDocBench's normalisation, TEDS-S by LynxTEDS. The run fails
when the mean is below --floor or a table goes unscored. The authors' recorded run and every table whose answer changed are shown
for information only. In GitHub Actions the result also goes to the run's summary page.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "reproduce"
FLOOR = 95.00
BUILD, BATCH = "fp32", 16
SHOW = 30                                  # changed tables listed in the summary


def _v(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def summary(r):
    """the result as Markdown, for the log and the run's summary page."""
    head = "passed" if r["passed"] else "FAILED"
    lines = [f"## Score gate: {head}", "",
             f"TEDS-S on OmniDocBench's {r['tables']} tables, the FP32 files on the CPU, batch {BATCH}.", "",
             "| | TEDS-S |", "|---|---|",
             f"| this commit, scored by {r['scorer']} | **{r['mean']:.2f}** |",
             f"| the authors' recorded run (GPU, FP32, IBM's TEDS) | {r['recorded']:.2f} |",
             f"| the floor | {r['floor']:.2f} |", "",
             f"Exact mean {r['mean']:.4f} on {r['scored']} of {r['tables']} tables. "
             f"Answers equal to the recorded run: {r['tables'] - len(r['changed'])} of {r['tables']}."]
    if not r["passed"]:
        why = []
        if r["mean"] < r["floor"]:
            why.append(f"the mean is below the floor of {r['floor']:.2f}")
        if r["scored"] < r["tables"]:
            why.append(f"{r['tables'] - r['scored']} tables could not be scored")
        lines += ["", "**Why it failed:** " + "; ".join(why) + "."]
    if r["changed"]:
        lines += ["", "Tables whose answer changed (information only):", "", "| table | recorded | this commit |", "|---|---|---|"]
        for i, before, now in r["changed"][:SHOW]:
            lines.append(f"| {i} | {before:.2f} | {'not scored' if now is None else f'{now:.2f}'} |")
        if len(r["changed"]) > SHOW:
            lines.append(f"| and {len(r['changed']) - SHOW} more, in gate.json | | |")
    p = r["packages"]
    lines += ["", ", ".join(f"{k} {v}" for k, v in p.items() if v) + f". CPU: {r['cpu']}. "
              f"Model {r['model_s']:.0f} s, whole gate {r['total_s']:.0f} s."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="LynxTSR's mean TEDS-S on the 665 must not fall below the floor.")
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--list", help="list.json of a copy of the 665 already built (with --gt)")
    ap.add_argument("--gt", help="gt.json of that copy")
    ap.add_argument("--data", default=str(REPRO / "data"), help="where the 665 are built when fetched")
    ap.add_argument("--odb", default=str(REPRO / "OmniDocBench"), help="OmniDocBench's repository, for its table normalisation")
    ap.add_argument("--weights", help="a folder with the model files (default: LYNXTSR_WEIGHTS, else Hugging Face)")
    ap.add_argument("--scorer", default="lynxteds", choices=["lynxteds", "ibm"])
    ap.add_argument("--out", default=str(REPRO / "out" / "gate"))
    a = ap.parse_args()

    sys.path.insert(0, str(REPRO))
    from lynxtsr.weights import FILES, get_weights
    from lynxtsr_repro import report as R
    from lynxtsr_repro.benchmarks import prepare
    from lynxtsr_repro.model import run_benchmark
    from lynxtsr_repro.score import score, scorer_name

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    protocol = str(REPRO / "protocol")
    scored_by = scorer_name(a.scorer)                                   # a missing scorer stops the gate here, before the model
    if a.list and a.gt:
        lst, gt = a.list, a.gt
    else:
        info = prepare("odb", a.data, protocol)                         # strict: stops if a picture or a label is not the paper's
        lst, gt = info["list"], info["gt"]
    weights = os.path.dirname(os.fspath(get_weights(BUILD, a.weights)[0]))     # SHA-256 checked
    answers = os.path.join(a.out, "odb_fp32.json")
    t1 = time.time()
    otsl = run_benchmark(lst, answers, BUILD, weights, "cpu", BATCH)
    model_s = time.time() - t1
    mean, scored, per = score(answers, gt, a.odb, os.path.join(a.out, "odb_fp32_scores.json"), scorer=a.scorer)

    rec = json.loads(gzip.open(os.path.join(protocol, "reference.json.gz")).read())[BUILD]["odb"]["tables"]
    changed = [(i, rec[i][1], per.get(i)) for i in sorted(rec)
               if hashlib.sha1(otsl.get(i, "").encode("utf-8")).hexdigest()[:12] != rec[i][0]]
    env = R.environment(weights, a.odb, FILES[BUILD])
    r = {"passed": scored == len(rec) and mean >= a.floor, "mean": mean, "floor": a.floor, "tables": len(rec), "scored": scored,
         "recorded": sum(v[1] for v in rec.values()) / len(rec), "scorer": scored_by, "changed": changed,
         "packages": {n: _v(n) for n in ("lynxtsr", "onnxruntime", "numpy", "opencv-python-headless", "lynxteds", "paddlex")},
         "cpu": "%s, %s threads" % (env.get("cpu") or "?", env.get("cpu_threads")), "omnidocbench_commit": env.get("omnidocbench_commit"),
         "model_s": model_s, "total_s": time.time() - t0}
    text = summary(r)
    print(text)
    json.dump(r, open(os.path.join(a.out, "gate.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
