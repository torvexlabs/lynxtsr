"""The whole run, start to finish: the four benchmarks, the model on the GPU, TEDS-S, the result table and the report.

  from lynxtsr_repro.run_all import run
  report = run(build="fp16")                  # shows a live dashboard in a notebook, plain lines elsewhere

build   "fp16" = the optimised build, the one the paper recommends on a GPU (Appendix C) | "fp32" = the FP32 files the main text times
batch   set by the build: 8 for the optimised build (the batch size the paper reports it at), 16 for the FP32 files
limit   0 = every table; N = the first N tables of each benchmark (a quick try)
scorer  "lynxteds" = LynxTEDS, the default | "ibm" = IBM's TEDS code, the scorer of the paper's own runs; the same scores
"""
import functools
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time

from lynxtsr.weights import FILES, get_weights

from . import report as R
from .benchmarks import KEYS, load_protocol, prepare
from .ui import Dash, beep, clock

BUILD_NAME = {"fp16": "optimised (FP16)", "fp32": "FP32"}
BATCH = {"fp16": 8, "fp32": 16}      # one batch size per build, fixed: the reference run of each build was made at this size


def _model(python, args, on_progress):
    """the model in its own process (so the GPU memory read is that run's alone); its '@@ done total rate' lines drive the bar.
    It starts in the run's own folder, so the picture paths of the benchmark lists (relative to it) mean the same in both; this
    package is put on its path, wherever that folder is."""
    env = dict(os.environ)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([here] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    p = subprocess.Popen([python, "-u", "-m", "lynxtsr_repro.model"] + args, cwd=os.getcwd(), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        if line.startswith("@@ "):
            try:
                d, t, rate = line.split()[1:4]; on_progress(int(d), "%.0f tables / s" % float(rate) if float(rate) else "warming up", float(rate))
            except Exception:
                pass
        else:
            tail.append(line); tail = tail[-30:]
    if p.wait() != 0:
        raise RuntimeError("the model run failed:\n" + "".join(tail))


def run(build="fp16", batch=None, benchmarks=KEYS, limit=0, weights=None, data="data", protocol="protocol", odb_repo="OmniDocBench", out="out",
        python=sys.executable, local=None, workers=0, dashboard=None, snapshot=None, record=None, sound=True, look="flat", scorer="lynxteds"):
    """dashboard: "live" (an app in the notebook cell), "simple" (a picture redrawn in place, no script), "text" (printed lines);
    None = live inside a notebook, text elsewhere."""
    from .score import SCORERS, scorer_name
    assert build in FILES, "build is 'fp16' or 'fp32'"
    assert scorer in SCORERS, "scorer is 'lynxteds' or 'ibm'"
    scored_by = scorer_name(scorer)                 # before the long steps: a missing scorer stops the run here
    batch = batch or BATCH[build]
    try:                                            # the hub's progress bars off before the model files too: the dashboard shows the run
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    weights = os.path.dirname(os.fspath(get_weights(build, weights)[0]))        # both files of a build, their SHA-256 checked
    print("The model files of the %s build: %s, fetched and SHA-256 checked" % (BUILD_NAME[build], ", ".join(FILES[build])), flush=True)
    os.makedirs(out, exist_ok=True); t_start = time.time(); steps = {}
    A = os.path.abspath
    protos = {k: load_protocol(k, protocol) for k in benchmarks}
    n_run = {k: (min(limit, protos[k]["n"]) if limit else protos[k]["n"]) for k in benchmarks}
    env = R.environment(weights, odb_repo, FILES[build])
    dash = Dash("Reproduction run", ["%s build" % BUILD_NAME[build], "batch %d" % batch, env.get("gpu") or "no GPU found",
                                                   "%s tables" % format(sum(n_run.values()), ",")] + (["LIMIT %d" % limit] if limit else []),
                mode=dashboard, unit=batch, snapshot=snapshot, record=record, look=look)
    for k in benchmarks:
        dash.add(0, "get_" + k, k, protos[k]["name"], protos[k]["n"])
    for k in benchmarks:
        dash.add(1, "run_" + k, k, protos[k]["name"], n_run[k])
    for k in benchmarks:
        dash.add(2, "score_" + k, k, protos[k]["name"], n_run[k])
    key = None
    try:
        sets = {}; t0 = time.time()
        for k in benchmarks:
            key = "get_" + k; dash.start(key)
            sets[k] = prepare(k, data, protocol, local=(local or {}).get(k), log=None, progress=functools.partial(dash.tick, key))
            dash.done(key, "already built and checked" if sets[k]["reused"] else "%s pictures equal the paper's" % format(sets[k]["n"], ","))
        steps["benchmarks"] = clock(time.time() - t0); t0 = time.time()
        for k in benchmarks:
            key = "run_" + k; dash.start(key, "loading the model")
            ans = os.path.join(out, "%s_%s.json" % (k, build))
            _model(python, ["--list", A(sets[k]["list"]), "--out", A(ans), "--build", build, "--weights", A(weights), "--batch", str(batch), "--limit", str(limit)],
                   functools.partial(dash.tick, key))
            st = json.load(open(os.path.splitext(ans)[0] + "_run.json"))
            dash.done(key, "%s tables / s, GPU memory %s MB" % ("%.0f" % st["tables_per_s"] if st["tables_per_s"] else "-",
                                                                format(int(st["gpu_memory_mb"]), ",") if st["gpu_memory_mb"] is not None else "-"))
        steps["model"] = clock(time.time() - t0); t0 = time.time()
        from .score import score
        ref = json.loads(gzip.open(os.path.join(protocol, "reference.json.gz")).read())[build]; rows = []
        for k in benchmarks:
            key = "score_" + k; dash.start(key, "converting")
            base = os.path.join(out, "%s_%s" % (k, build))
            mean, n, per = score(base + ".json", sets[k]["gt"], odb_repo, base + "_scores.json", workers, log=None,
                                 progress=lambda d, note, key=key: dash.tick(key, d // 2, note), scorer=scorer)  # two passes per table
            ans = json.load(open(base + ".json")); st = json.load(open(base + "_run.json")); r = ref[k]["tables"]
            same = sum(1 for i, s in ans.items() if hashlib.sha1(s.encode("utf-8")).hexdigest()[:12] == r[i][0])
            theirs = [r[i][1] for i in per if r[i][1] is not None]; theirs = sum(theirs) / len(theirs)
            rows.append({"key": k, "name": sets[k]["name"], "tables": n, "teds": mean, "paper": ref[k]["paper"], "authors_same_tables": theirs,
                         "reference": theirs, "identical": same, "answers": len(ans), "tables_per_s": st["tables_per_s"],
                         "gpu_memory_mb": st["gpu_memory_mb"], "tables_checked": sets[k]["n"], "differ": len(sets[k]["differ"])})
            dash.done(key, "TEDS-S %.2f" % mean)
        steps["scoring"] = clock(time.time() - t0)
    except BaseException as e:
        if key:
            dash.fail(key, "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:160] if str(e) else ""))
        dash.finish("The run stopped at a step that failed. The error is printed below.", ok=False)
        raise
    rep = {"build": build, "build_name": BUILD_NAME[build], "batch": batch, "limit": limit, "scorer": scored_by, "rows": rows, "env": env,
           "reference_name": "the authors' run, same tables" if limit else "the authors' run of these files", "peak_gpu_memory_seen_mb": dash.machine.peak_gpu_mb,
           "time": {"total": clock(time.time() - t_start), "steps": steps}}
    rep["match"] = R.verdict(rep); paths = R.write(rep, out); rep["files"] = paths; rep["port"] = dash.port
    io.open(paths["json"], "w", encoding="utf-8").write(json.dumps(rep, indent=1, ensure_ascii=False))
    kinds = {"pdf": "application/pdf", "html": "text/html; charset=utf-8", "json": "application/json"}
    dash.files = {"report." + k: (os.path.abspath(v), kinds[k]) for k, v in paths.items() if k in kinds}      # the small server shows them in the browser
    dash.finish(("Run complete in %s. Every score matches. " if rep["match"] else "Run complete in %s. Something differs: see the table. ") % rep["time"]["total"]
                + "Report saved: " + ", ".join(os.path.basename(v) for k, v in paths.items() if k != "pdf_error"), ok=rep["match"], result_html=R.result_html(rep))
    if sound and dash.mode != "text":
        beep()
    return rep
