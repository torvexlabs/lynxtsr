"""The four benchmarks, taken from their public homes and checked picture by picture against the files the paper was scored on.

  key      benchmark             tables  public source (Hugging Face dataset, pinned revision)
  ftn      FinTabNet.c test       9,289  bsmock/FinTabNet.c            FinTabNet.c-Structure.tar.gz (3.2 GB)
  odb      OmniDocBench tables      665  opendatalab/OmniDocBench      OmniDocBench.json + the 458 pages that hold a table
  ptn      PubTabNet val          9,115  apoidea/pubtabnet-html        the validation parquet (230 MB)
  mustard  MUSTARD                1,429  badrivishalk/MUSTARD          testset/

protocol/<key>.json.gz lists, for every table, its id, where its picture is in the source and the picture's SHA-256; a picture
that differs is reported and, by default, stops the run.  The ground truth of FinTabNet.c, PubTabNet and MUSTARD is in the
protocol file as structure-only HTML (their public annotations, no cell text); the ground truth of the OmniDocBench tables is read
from OmniDocBench.json itself and checked by hash.  An OmniDocBench table is cut from its page at the annotation's box,
page[round(y0):round(y1), round(x0):round(x1)]; the 11 tables that lie sideways on their page are turned upright (the list is in
the protocol file).

A benchmark that was built and passed its check is not built again (data/<key>/ok.json records the protocol file it passed).

  from lynxtsr_repro.benchmarks import prepare; info = prepare("odb", "data")     -> data/odb/list.json, data/odb/gt.json
"""
import gzip
import hashlib
import io
import json
import os
import stat
import tarfile
import threading
import time

import numpy as np

KEYS = ["ftn", "odb", "ptn", "mustard"]
PNG = b"\x89PNG\r\n\x1a\n"


def load_protocol(key, protocol_dir="protocol"):
    with gzip.open(os.path.join(protocol_dir, key + ".json.gz"), "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pix_sha(a):
    return hashlib.sha256(("%d,%d,%d|" % a.shape).encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def _decode(b):
    import cv2
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def _hub(repo, name, revision):
    """one file from the hub.  The hub's own progress bars are switched off: with hundreds of small files they fill the page, and
    the dashboard already counts the files and the megabytes."""
    from huggingface_hub import hf_hub_download
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    return hf_hub_download(repo, name, repo_type="dataset", revision=revision)


DOWNLOAD_MB = {"ftn": 3173, "ptn": 230, "mustard": 572, "odb": 324}       # what each benchmark downloads


class _Arrival(threading.Thread):
    """while ONE big file downloads: how many MB have arrived, once a second - the growth of the hub's folders on disk (this
    dataset's folder and the hub's chunk store, where a download may land first).  The count never goes back.  It only feeds the
    progress display; if the folders cannot be read it reports nothing."""

    def __init__(self, repo, total_mb, report):
        super().__init__(daemon=True); self.total, self.report = float(total_mb), report; self._stop = threading.Event(); self.dirs = []
        try:
            from huggingface_hub import constants as C
            self.dirs = [os.path.join(C.HF_HUB_CACHE, "datasets--" + repo.replace("/", "--")), os.path.join(C.HF_HOME, "xet")]
        except Exception:
            pass
        self.base = self._size()

    def _size(self):
        n = 0
        for top in self.dirs:
            for d, _, fs in os.walk(top):
                for f in fs:
                    try:
                        st = os.lstat(os.path.join(d, f))
                        if not stat.S_ISLNK(st.st_mode):
                            n += st.st_size
                    except OSError:
                        pass
        return n

    def run(self):
        best, last, t = 0.0, 0.0, time.time()
        while not self._stop.wait(1.0):
            best = max(best, (self._size() - self.base) / 1e6); now = time.time(); speed = (best - last) / max(now - t, 1e-6); last, t = best, now
            try:
                self.report(min(1.0, best / self.total), "downloading %s of %s MB%s" % (format(int(min(best, self.total)), ","), format(int(self.total), ","),
                                                                                         ", %d MB / s" % speed if speed > 0.5 else ""))
            except Exception:
                pass

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *a):
        self._stop.set()


def _hub_many(repo, names, revision, report, what="file"):
    """many small files from the hub, eight at a time (the hub's own default; sixteen was no faster on Colab and MUSTARD's 1,429
    files took longer); the progress is the count of files that have arrived (exact, never back)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = {}
    with ThreadPoolExecutor(8) as ex:
        jobs = {ex.submit(_hub, repo, n, revision): n for n in names}
        for k, j in enumerate(as_completed(jobs), 1):
            out[jobs[j]] = j.result()
            if k % 4 == 0 or k == len(names):
                report(k / len(names), "downloading %s %s of %s" % (what, format(k, ","), format(len(names), ",")))
    return out


def _span(tick, n, lo, hi):
    """a part of a step's bar: f(fraction, note) moves the count between lo and hi of the n tables."""
    return lambda frac, note="": tick(int(n * (lo + (hi - lo) * max(0.0, min(1.0, frac)))), note)


# ---- FinTabNet.c test -----------------------------------------------------------------------------------------------------------
def _ftn(proto, out, local, tick):
    """local: a folder that already holds the pictures, or the path of FinTabNet.c-Structure.tar.gz; None = download the archive."""
    want = {name: (cid, sha) for cid, name, sha in proto["items"]}; img = os.path.join(out, "img"); os.makedirs(img, exist_ok=True)
    lst, bad = [], []
    if local and os.path.isdir(local):
        src = {name: os.path.join(local, name) for name in want}
    else:
        src = {name: os.path.join(img, name) for name in want}
        missing = {n for n, p in src.items() if not os.path.exists(p)}
        if missing:
            s = proto["source"]; tick(0, "downloading the 3.2 GB archive"); tar = local
            if not tar:
                with _Arrival(s["repo"], DOWNLOAD_MB["ftn"], _span(tick, len(want), 0.0, 0.4)):
                    tar = _hub(s["repo"], s["file"], s["revision"])
            n0 = len(missing); part = _span(tick, len(want), 0.4, 0.8)
            with tarfile.open(tar, "r|gz") as tf:                                   # read once, front to back
                for m in tf:
                    base = os.path.basename(m.name)
                    if m.isfile() and base in missing and os.path.basename(os.path.dirname(m.name)) == "images":
                        with open(src[base], "wb") as f:
                            f.write(tf.extractfile(m).read())
                        missing.discard(base)
                        if (n0 - len(missing)) % 25 == 0:
                            part((n0 - len(missing)) / n0, "taking picture %s of %s out of the archive" % (format(n0 - len(missing), ","), format(n0, ",")))
                        if not missing:
                            break
    part = _span(tick, len(want), 0.8 if not (local and os.path.isdir(local)) else 0.0, 1.0)
    for k, (cid, name, sha) in enumerate(proto["items"]):
        p = src[name]
        if not os.path.exists(p) or file_sha(p) != sha:
            bad.append(cid)
        lst.append({"id": cid, "src": p})
        if k % 50 == 0:
            part(k / len(want), "SHA-256 of picture %s of %s" % (format(k, ","), format(len(want), ",")))
    return lst, {c: {"html": h} for c, h in proto["gt"].items()}, bad


# ---- PubTabNet val --------------------------------------------------------------------------------------------------------------
def _ptn(proto, out, local, tick):
    """local: the path of the validation parquet; None = download it."""
    import cv2
    import pyarrow.parquet as pq
    want = dict(proto["items"]); img = os.path.join(out, "img"); os.makedirs(img, exist_ok=True); seen, bad = set(), []
    s = proto["source"]; tick(0, "downloading the validation file (230 MB)"); path = local
    if not path:
        with _Arrival(s["repo"], DOWNLOAD_MB["ptn"], _span(tick, len(want), 0.0, 0.3)):
            path = _hub(s["repo"], s["file"], s["revision"])
    part = _span(tick, len(want), 0.0 if local else 0.3, 1.0)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["imgid", "image"]):
        for r in batch.to_pylist():
            cid = str(r["imgid"])
            if cid not in want:
                continue
            b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]; im = _decode(b); p = os.path.join(img, cid + ".png")
            if im is None or pix_sha(im) != want[cid]:
                bad.append(cid)
            if b[:8] == PNG:
                with open(p, "wb") as f:
                    f.write(b)
            elif im is not None:
                cv2.imwrite(p, im)
            seen.add(cid)
        part(len(seen) / len(want), "writing and checking picture %s of %s" % (format(len(seen), ","), format(len(want), ",")))
    bad += [c for c in want if c not in seen]
    lst = [{"id": cid, "src": os.path.join(img, cid + ".png")} for cid, _ in proto["items"]]
    return lst, {c: {"html": h} for c, h in proto["gt"].items()}, bad


# ---- MUSTARD --------------------------------------------------------------------------------------------------------------------
def _mustard(proto, out, local, tick):
    """local: the testset/ folder; None = download it."""
    if local:
        root = local
    else:
        s = proto["source"]; tick(0, "downloading %s pictures (about 570 MB)" % format(proto["n"], ","))
        got = _hub_many(s["repo"], ["testset/" + rel for _, rel, _ in proto["items"]], s["revision"], _span(tick, proto["n"], 0.0, 0.7), "picture")
    lst, bad = [], []; part = _span(tick, proto["n"], 0.0 if local else 0.7, 1.0)
    for k, (cid, rel, sha) in enumerate(proto["items"]):
        p = os.path.join(root, *rel.split("/")) if local else got["testset/" + rel]
        if not os.path.exists(p) or file_sha(p) != sha:
            bad.append(cid)
        lst.append({"id": cid, "src": p})
        if k % 25 == 0:
            part(k / proto["n"], "SHA-256 of picture %s of %s" % (format(k, ","), format(proto["n"], ",")))
    return lst, {c: {"html": h} for c, h in proto["gt"].items()}, bad


# ---- the OmniDocBench tables ----------------------------------------------------------------------------------------------------
def _odb(proto, out, local, tick):
    """local: a folder with OmniDocBench.json and images/; None = download the annotation file and the pages that hold a table."""
    import cv2
    s = proto["source"]; pages_needed = sorted({it[1] for it in proto["items"]})
    if local:
        ann = os.path.join(local, "OmniDocBench.json"); page_path = {n: os.path.join(local, "images", n) for n in pages_needed}
    else:
        tick(0, "downloading the annotation file (42 MB)")
        ann = _hub(s["repo"], "OmniDocBench.json", s["revision"])
        got = _hub_many(s["repo"], ["images/" + n for n in pages_needed], s["revision"], _span(tick, proto["n"], 0.0, 0.6), "page")
        page_path = {n: got["images/" + n] for n in pages_needed}
    pages = {p["page_info"]["image_path"]: p for p in json.load(io.open(ann, encoding="utf-8"))}
    img = os.path.join(out, "img"); os.makedirs(img, exist_ok=True); lst, gt, bad = [], {}, []
    rot = {"CW": cv2.ROTATE_90_CLOCKWISE, "CCW": cv2.ROTATE_90_COUNTERCLOCKWISE}; cache = {}; part = _span(tick, proto["n"], 0.0 if local else 0.6, 1.0)
    for k, (cid, name, idx, turn, sha, gsha) in enumerate(proto["items"]):
        if name not in cache:
            cache.clear(); cache[name] = cv2.imdecode(np.fromfile(page_path[name], dtype=np.uint8), cv2.IMREAD_COLOR)
        b = pages[name]["layout_dets"][idx]; xs, ys = b["poly"][0::2], b["poly"][1::2]
        crop = cache[name][max(round(min(ys)), 0):round(max(ys)), max(round(min(xs)), 0):round(max(xs))]
        if turn:
            crop = cv2.rotate(crop, rot[turn])
        html = b.get("html") or ""
        if pix_sha(crop) != sha or hashlib.sha256(html.encode("utf-8")).hexdigest() != gsha:
            bad.append(cid)
        p = os.path.join(img, "%03d.png" % k); ok, enc = cv2.imencode(".png", crop); enc.tofile(p)
        lst.append({"id": cid, "src": p}); gt[cid] = {"html": html}
        if k % 5 == 0:
            part(k / proto["n"], "cutting table %d of %d from its page" % (k, proto["n"]))
    return lst, gt, bad


def prepare(key, data_dir="data", protocol_dir="protocol", local=None, strict=True, log=print, progress=None):
    """build one benchmark under data_dir/<key>/ and check it.  Returns {"name", "n", "list", "gt", "differ", "reused"}.
    progress(done, note): called as the work advances, done from 0 to the number of tables."""
    proto = load_protocol(key, protocol_dir); out = os.path.join(data_dir, key); os.makedirs(out, exist_ok=True); t0 = time.time()
    lp, gp, okp = os.path.join(out, "list.json"), os.path.join(out, "gt.json"), os.path.join(out, "ok.json")
    stamp = file_sha(os.path.join(protocol_dir, key + ".json.gz")); tick = progress or (lambda done, note="": None)
    if os.path.exists(okp) and json.load(open(okp)).get("protocol") == stamp and os.path.exists(lp) and os.path.exists(gp):
        lst = json.load(io.open(lp, encoding="utf-8"))
        if len(lst) == proto["n"] and all(os.path.exists(e["src"]) for e in lst):
            if log:
                log("%-20s %5d tables, already built and checked" % (proto["name"], len(lst)))
            return {"name": proto["name"], "n": len(lst), "list": lp, "gt": gp, "differ": [], "reused": True}
    lst, gt, bad = {"ftn": _ftn, "ptn": _ptn, "mustard": _mustard, "odb": _odb}[key](proto, out, local, tick)
    assert len(lst) == proto["n"] and all(e["id"] in gt for e in lst)
    json.dump(lst, io.open(lp, "w", encoding="utf-8"), ensure_ascii=False); json.dump(gt, io.open(gp, "w", encoding="utf-8"), ensure_ascii=False)
    if log:
        log("%-20s %5d tables, %d differ from the paper's files (%.0f s)" % (proto["name"], len(lst), len(bad), time.time() - t0))
    if bad and strict:
        raise RuntimeError("%s: %d pictures or labels differ from the paper's, e.g. %s" % (proto["name"], len(bad), bad[:3]))
    if not bad:
        json.dump({"protocol": stamp, "n": len(lst)}, open(okp, "w"))
    return {"name": proto["name"], "n": len(lst), "list": lp, "gt": gp, "differ": bad, "reused": False}


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("keys", nargs="*", default=KEYS); ap.add_argument("--data", default="data")
    ap.add_argument("--protocol", default="protocol"); ap.add_argument("--local", default=None); ap.add_argument("--loose", action="store_true")
    a = ap.parse_args()
    for k in a.keys:
        prepare(k, a.data, a.protocol, a.local, strict=not a.loose)


if __name__ == "__main__":
    main()
