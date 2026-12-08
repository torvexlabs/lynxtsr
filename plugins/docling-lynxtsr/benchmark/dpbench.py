"""DP-Bench through Docling: Docling as shipped against Docling with LynxTSR in its table slot, on whole PDFs.

DP-Bench (Upstage, MIT licence, https://huggingface.co/datasets/upstage/dp-bench) is 200 one-page PDFs with every element of each
page marked by hand. Its own evaluate.py scores
  NID                  the page: its text in reading order, with tables, figures and charts left out
  TEDS, TEDS-S, F1     the tables: each found table matched to a marked one, then compared cell by cell (TEDS-S: structure only)
  latency              seconds per PDF
Docling reads each PDF whole: its layout model finds the tables, paragraphs and headings, and only the table model differs between
the two arms. So the page's text outside its tables is the same in both, and NID must come out the same, except where Docling reads
a document index (DP-Bench's "Index") with its table model.

    pip install docling "docling-lynxtsr[cpu]"
    python dpbench.py run --arm docling        # Docling as shipped: TableFormer reads the tables
    python dpbench.py run --arm lynxtsr        # the same, with LynxTSR in the table slot
    pip install -r dp-bench/requirements.txt   # DP-Bench's scorer; give --scorer-python if it lives in another environment
    python dpbench.py score

`run` fetches DP-Bench into --data the first time, at a pinned revision. Docling can crash on a page in a native library (seen on
Windows); `run` then starts again where it stopped. Times are taken one PDF at a time, model loading left out: run it alone.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO, REVISION = "upstage/dp-bench", "24702c61a2fb13325534be664653bc6e60250d13"
ARMS = {"docling": "Docling as shipped (TableFormer)", "lynxtsr": "Docling with docling-lynxtsr (LynxTSR)"}
SCALE = 200 / 72        # DP-Bench marks elements in pixels at 200 dpi; Docling gives points (72 to the inch)
CATEGORY = {            # Docling's labels -> DP-Bench's 12 categories (anything else is a paragraph)
    "title": "Heading1", "section_header": "Heading1", "list_item": "List", "caption": "Caption", "footnote": "Footnote",
    "formula": "Equation", "page_header": "Header", "page_footer": "Footer", "picture": "Figure", "chart": "Chart",
    "table": "Table", "document_index": "Index",
}


def fetch(data: Path) -> Path:
    if not (data / "dataset" / "reference.json").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=data)
    return data


def converter(arm: str, device: str):
    from docling.datamodel.accelerator_options import AcceleratorDevice
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.datamodel.settings import settings
    from docling.document_converter import DocumentConverter, PdfFormatOption

    settings.debug.profile_pipeline_timings = True          # Docling's own time for its table step
    options = PdfPipelineOptions()                           # Docling's defaults, as shipped
    options.accelerator_options.device = AcceleratorDevice.CUDA if device == "cuda" else AcceleratorDevice.CPU
    if arm == "lynxtsr":
        from docling_lynxtsr import LynxTSROptions

        options.allow_external_plugins = True
        options.table_structure_options = LynxTSROptions(weights=os.environ.get("LYNXTSR_WEIGHTS"))
    conv = DocumentConverter(allowed_formats=[InputFormat.PDF],
                             format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    conv.initialize_pipeline(InputFormat.PDF)
    return conv


def elements(doc) -> list[dict]:
    """The document's elements in Docling's reading order, in DP-Bench's format."""
    out = []
    for item, _ in doc.iterate_items(traverse_pictures=True):
        label, prov = getattr(item, "label", None), getattr(item, "prov", None)
        if label is None or not prov:
            continue
        cat = CATEGORY.get(label.value, "Paragraph")
        b = prov[0].bbox.to_top_left_origin(page_height=doc.pages[prov[0].page_no].size.height)
        x0, y0, x1, y1 = b.l * SCALE, b.t * SCALE, b.r * SCALE, b.b * SCALE
        text, html = "", ""
        if cat == "Table":
            html = item.export_to_html(doc=doc)
        elif cat == "Index":                                 # read by the table model: its cells, row by row
            cells = sorted(item.data.table_cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))
            text = " ".join(c.text for c in cells if c.text)
        elif cat not in ("Figure", "Chart"):
            text = getattr(item, "text", "") or ""
        out.append({"coordinates": [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}],
                    "category": cat, "id": len(out), "page": prov[0].page_no,
                    "content": {"text": text, "html": html, "markdown": ""}})
    return out


def work(a) -> int:
    """Read every PDF not yet read, one line per PDF in <arm>_partial.jsonl; at the end, <arm>.json for DP-Bench's scorer."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    data, out = fetch(Path(a.data)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pdfs = sorted((data / "dataset" / "pdfs").glob("*.pdf"))[: a.limit or None]
    part = out / f"{a.arm}_partial.jsonl"
    done = {}
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["pdf"]] = r
    todo = [p for p in pdfs if p.name not in done]
    if todo:
        t = time.perf_counter()
        conv = converter(a.arm, a.device)
        try:                                                 # the table model Docling loaded, named in the log
            from docling.datamodel.base_models import InputFormat

            model = type(conv._get_pipeline(InputFormat.PDF).table_model).__name__
        except Exception:
            model = "(not named by this Docling)"
        print(f"{a.arm}: Docling ready in {time.perf_counter() - t:.0f} s, table model {model}; {len(done)} done, "
              f"{len(todo)} to go", flush=True)
        with part.open("a", encoding="utf-8") as fh:
            for i, p in enumerate(todo, 1):
                t = time.perf_counter()
                res = conv.convert(p)
                dt = time.perf_counter() - t
                els = elements(res.document)
                ts = res.timings.get("table_structure")
                r = {"pdf": p.name, "elements": els, "time_sec": dt, "table_step_sec": float(sum(ts.times)) if ts else 0.0,
                     "n_tables": sum(e["category"] == "Table" for e in els), "n_index": sum(e["category"] == "Index" for e in els),
                     "status": str(res.status)}
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                done[p.name] = r
                if i % 5 == 0 or i == len(todo):
                    print(f"{a.arm}: {len(done)}/{len(pdfs)} PDFs, last {dt:.1f} s", flush=True)
    preds = {p.name: {"elements": done[p.name]["elements"], "time_sec": done[p.name]["time_sec"]} for p in pdfs}
    (out / f"{a.arm}.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    print(f"{a.arm}: wrote {out / (a.arm + '.json')}", flush=True)
    return 0


def run(a) -> int:
    """`work` in a child process, started again after a crash, until every PDF is read or three starts in a row make no progress."""
    part, stuck = Path(a.out) / f"{a.arm}_partial.jsonl", 0
    count = lambda: sum(1 for ln in part.read_text(encoding="utf-8").splitlines() if ln.strip()) if part.exists() else 0
    while True:
        before = count()
        cmd = [sys.executable, __file__, "work", "--arm", a.arm, "--data", a.data, "--out", a.out, "--device", a.device,
               "--limit", str(a.limit)]
        if subprocess.call(cmd) == 0:
            return 0
        stuck = 0 if count() > before else stuck + 1
        print(f"{a.arm}: the reader stopped after {count()} PDFs; starting again", flush=True)
        if stuck == 3:
            print(f"{a.arm}: three starts without progress; stopping", file=sys.stderr)
            return 1


def score(a) -> int:
    data, out = fetch(Path(a.data)), Path(a.out)
    res, parts = {}, {}
    for arm in ARMS:
        pred = (out / f"{arm}.json").resolve()
        if not pred.exists():
            continue
        subprocess.run([a.scorer_python, "evaluate.py", "--ref-path", "dataset/reference.json", "--pred-path", str(pred),
                        "--mode", "all"], cwd=data, check=True, env={**os.environ, "PYTHONUTF8": "1"},
                       stdout=subprocess.DEVNULL)
        res[arm] = json.loads(pred.with_suffix(".eval.json").read_text(encoding="utf-8"))
        lines = (out / f"{arm}_partial.jsonl").read_text(encoding="utf-8").splitlines()
        parts[arm] = {r["pdf"]: r for r in (json.loads(ln) for ln in lines if ln.strip())}
    if not res:
        print("nothing to score: run an arm first", file=sys.stderr)
        return 1
    print("| | NID (the page, tables left out) | TEDS-S | TEDS | table F1 | seconds per PDF | table step, ms per table |")
    print("|---|---|---|---|---|---|---|")
    for arm, e in res.items():
        p = parts[arm].values()
        n_tab = sum(r["n_tables"] + r["n_index"] for r in p)
        print(f"| {ARMS[arm]} | {100 * e['layout']['nid_score']:.2f} | {100 * e['table']['teds_s_score']:.2f} | "
              f"{100 * e['table']['teds_score']:.2f} | {e['table']['table_f1_score']:.4f} | {e['speed']['avg_latency_sec']:.3f} | "
              f"{1000 * sum(r['table_step_sec'] for r in p) / max(n_tab, 1):.0f} |")
    if len(res) == 2:                                        # the checks: only the tables may differ
        d, t = res["docling"]["per_image_results"], res["lynxtsr"]["per_image_results"]
        index = {k for arm in ARMS for k, r in parts[arm].items() if r["n_index"]}
        nid = lambda r, k: r[k]["layout"]["nid_score"] if "layout" in r.get(k, {}) else None
        differ = sorted(k for k in d if nid(d, k) != nid(t, k))
        tables = sorted(k for k in parts["docling"] if parts["docling"][k]["n_tables"] != parts["lynxtsr"][k]["n_tables"])
        print(f"\nNID per PDF: differs on {len(differ)} of {len(d)} PDFs, {len(set(differ) - index)} of them without a document "
              f"index (expect 0)")
        print(f"tables found per PDF: differs on {len(tables)} PDFs (expect 0: the same layout model in both)")
        return 1 if set(differ) - index or tables else 0
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DP-Bench through Docling: TableFormer against LynxTSR in Docling's table slot.")
    ap.add_argument("command", choices=["run", "work", "score"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--data", default="dp-bench", help="DP-Bench's folder; fetched there if missing")
    ap.add_argument("--out", default="dpbench_out")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="the first N PDFs only (a quick look)")
    ap.add_argument("--scorer-python", default=sys.executable, help="the Python with DP-Bench's requirements")
    a = ap.parse_args()
    if a.command in ("run", "work") and not a.arm:
        ap.error("run needs --arm")
    return {"run": run, "work": work, "score": score}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
