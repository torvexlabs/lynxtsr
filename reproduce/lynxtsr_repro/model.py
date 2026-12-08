"""A benchmark through the released model: every table in batches -> {id: OTSL}, and the run's speed and memory.

  python -m lynxtsr_repro.model --list data/odb/list.json --out odb.json --build fp16 --batch 8
"""
import argparse
import io
import json
import os
import subprocess
import time

from lynxtsr import TableReader, load_image


def gpu_query(field):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[0]
    except Exception:
        return None


def run_benchmark(list_json, out_json, build="fp32", weights=None, device="cuda", batch=16, limit=0, log=print):
    """Speed: tables per second over the full batches after the first; the pictures are decoded outside the clock.
    GPU memory: nvidia-smi's memory.used after the run minus its reading before the model is loaded (run one benchmark per process)."""
    lst = json.load(io.open(list_json, encoding="utf-8"))
    if limit:
        lst = lst[:limit]
    g0 = gpu_query("memory.used") if device == "cuda" else None
    reader = TableReader(weights, device, build)
    otsl, t0, timed_s, timed_n, shown = {}, time.time(), 0.0, 0, 0.0
    for s in range(0, len(lst), batch):
        part = lst[s:s + batch]
        ims = [load_image(e["src"]) for e in part]
        t1 = time.perf_counter()
        res = reader.read_many(ims, batch) if batch > 1 else [reader.read(ims[0])]
        dt = time.perf_counter() - t1
        if s > 0 and len(part) == batch:
            timed_s += dt
            timed_n += len(part)
        for e, t in zip(part, res):
            otsl[e["id"]] = t.otsl
        if time.time() - shown >= 1.0:  # a progress line for whoever started this process
            shown = time.time()
            print("@@ %d %d %.1f" % (len(otsl), len(lst), (timed_n / timed_s) if timed_s else 0.0), flush=True)
    g1 = gpu_query("memory.used") if device == "cuda" else None
    stats = {"build": build, "batch": batch, "tables": len(lst), "provider": reader.device, "seconds_with_disk": time.time() - t0,
             "tables_per_s": (timed_n / timed_s) if timed_s else None, "gpu": gpu_query("name") if device == "cuda" else None,
             "gpu_memory_mb": (float(g1) - float(g0)) if g0 is not None and g1 is not None else None}
    json.dump(otsl, io.open(out_json, "w", encoding="utf-8"))
    json.dump(stats, io.open(os.path.splitext(out_json)[0] + "_run.json", "w", encoding="utf-8"), indent=1)
    if log:
        log("   %d tables in %.0f s, batch %d, %s tables/s (%s, %s)" % (
            len(lst), stats["seconds_with_disk"], batch, "%.1f" % stats["tables_per_s"] if stats["tables_per_s"] else "-", build, reader.device))
    return otsl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--weights")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run_benchmark(a.list, a.out, a.build, a.weights, a.device, a.batch, a.limit)


if __name__ == "__main__":
    main()
