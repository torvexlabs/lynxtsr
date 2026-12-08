"""The run's report: what machine, what files, what settings, and the result table - as JSON, as a page and as a PDF.

  environment()            the machine and the package versions
  result_html(report)      the result table as HTML (the dashboard shows the same)
  write(report, folder)    report.json, report.html, report.pdf (the PDF needs matplotlib; without it the other two are written)
"""
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time

try:
    from .ui import FONT, GREEN, INK, LINE, MUTED, RED, WASH, esc
except ImportError:
    from ui import FONT, GREEN, INK, LINE, MUTED, RED, WASH, esc

TOLERANCE = 0.05          # a score "matches" when it is within this of its reference


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _version(name):
    try:
        import importlib.metadata as m
        return m.version(name)
    except Exception:
        return None


def _cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def environment(weights="weights", odb_repo="OmniDocBench", files=()):
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    except Exception:
        pass
    ram = None
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).splitlines()
    env = {"date_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "system": "%s %s" % (platform.system(), platform.release()),
           "python": sys.version.split()[0], "cpu": cpu, "cpu_threads": os.cpu_count(), "ram_gb": ram, "gpu": gpu[0] if gpu else None,
           "packages": {n: _version(n) for n in ("onnxruntime-gpu", "onnxruntime", "numpy", "opencv-python", "opencv-python-headless", "paddlex", "lxml",
                                                  "lynxteds", "apted", "Distance", "beautifulsoup4", "huggingface_hub") if _version(n)},
           "omnidocbench_commit": _cmd(["git", "-C", odb_repo, "rev-parse", "HEAD"])[:12] or None,
           "weights_sha256": {f: _sha(os.path.join(weights, f))[:16] for f in files if os.path.exists(os.path.join(weights, f))}}
    return env


def _d(x):
    """a difference rounded for printing, never '-0.00'."""
    return round(x, 2) + 0.0


def verdict(report):
    rows = report["rows"]
    return all(abs(r["teds"] - r["reference"]) <= TOLERANCE for r in rows) and all(r["differ"] == 0 for r in rows)


def result_html(report):
    """the result table.  It takes its colours from where it is placed: text colour inherited, greys by opacity, rules in a neutral
    translucent grey - so the same markup sits in the dark console, the light console and the white report page."""
    rows = report["rows"]; rule = "rgba(128,128,128,.22)"; mono = "'Geist Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
    th = "padding:0 14px 8px 0;text-align:right;font-size:12px;font-weight:400;opacity:.62;white-space:nowrap"
    td = "padding:11px 14px 11px 0;text-align:right;border-top:1px solid %s;white-space:nowrap;font-variant-numeric:tabular-nums" % rule
    h = ["<div style=\"font-size:13px;line-height:1.45\">",
         "<div style='display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:12px'>"
         "<div style='font-weight:500'>Results<span style='font-weight:400;opacity:.5;margin-left:8px'>TEDS-S, structure only</span></div>"
         "<div style=\"font:12px %s;opacity:.62\">%s build &middot; batch %d &middot; reference: %s</div></div>"
         % (mono, esc(report["build_name"]), report["batch"], esc(report["reference_name"])),
         "<table style='border-collapse:collapse;width:100%'><tr>"]
    for i, c in enumerate(("Benchmark", "Tables", "This run", "Reference", "Difference", "Identical answers", "Tables / s", "GPU memory")):
        h.append("<th style='%s%s%s'>%s</th>" % (th, ";text-align:left" if i == 0 else "", ";padding-right:0" if i == 7 else "", esc(c)))
    h.append("</tr>")
    for r in rows:
        d = r["teds"] - r["reference"]; ok = abs(d) <= TOLERANCE; col = "#3ecf8e" if ok else "#ff5c5c"
        badge = ("<span style='display:inline-flex;align-items:center;gap:6px;padding:1px 8px 1px 7px;border:1px solid %s;border-radius:999px;font-size:12px'>"
                 "<span style='width:6px;height:6px;border-radius:50%%;background:%s'></span><span style=\"font-family:%s\">%+.2f</span></span>" % (rule, col, mono, _d(d)))
        h.append("<tr><td style='%s;text-align:left;font-weight:500'>%s</td><td style=\"%s;font-family:%s;opacity:.62\">%s</td>"
                 "<td style=\"%s;font-family:%s;font-size:14px;font-weight:500\">%.2f</td><td style=\"%s;font-family:%s;opacity:.62\">%.2f</td><td style='%s'>%s</td>"
                 "<td style=\"%s;font-family:%s\">%s<span style='opacity:.5'> / %s</span></td><td style=\"%s;font-family:%s\">%s</td><td style=\"%s;font-family:%s;padding-right:0\">%s</td></tr>"
                 % (td, esc(r["name"]), td, mono, format(r["tables"], ","), td, mono, r["teds"], td, mono, r["reference"], td, badge,
                    td, mono, format(r["identical"], ","), format(r["answers"], ","),
                    td, mono, "%.1f" % r["tables_per_s"] if r.get("tables_per_s") else "&ndash;",
                    td, mono, "%s MB" % format(int(r["gpu_memory_mb"]), ",") if r.get("gpu_memory_mb") is not None else "&ndash;"))
    if len(rows) > 1:
        m, p = sum(r["teds"] for r in rows) / len(rows), sum(r["reference"] for r in rows) / len(rows)
        h.append("<tr><td style='%s;text-align:left;opacity:.62'>Mean</td><td style='%s'></td><td style=\"%s;font-family:%s;font-size:14px;font-weight:500\">%.2f</td>"
                 "<td style=\"%s;font-family:%s;opacity:.62\">%.2f</td><td style=\"%s;font-family:%s;opacity:.62;font-size:12px\">%+.2f</td><td colspan='3' style='%s'></td></tr>"
                 % (td, td, td, mono, m, td, mono, p, td, mono, _d(m - p), td))
    h.append("</table>")
    notes = ["A score matches when it is within %.2f of the reference." % TOLERANCE,
             "Identical answers: tables whose structure is character for character that of the authors' own batch-%d run of the same files." % report["batch"],
             "The paper's TEDS-S is 97.42 / 95.15 / 93.21 / 90.39; the released reader has one column rule more than the paper's."]
    if report.get("limit"):
        notes.append("LIMIT = %d: only the first %d tables of each benchmark were run; the reference is the authors' batch-%d run on those same tables."
                     % (report["limit"], report["limit"], report["batch"]))
    notes.append("Pictures verified by SHA-256 against the paper's: %s of %s equal." % (format(sum(r["tables_checked"] - r["differ"] for r in rows), ","),
                                                                                     format(sum(r["tables_checked"] for r in rows), ",")))
    notes.append("Tables / s and GPU memory are this machine's (%s, %s CPU threads). The paper's speeds were measured on a laptop with an RTX 3070 Ti "
                 "and an 8-core CPU; the code between the two networks runs on the CPU, so a runtime with fewer cores reads fewer tables per second."
                 % (report["env"].get("gpu") or "no GPU found", report["env"].get("cpu_threads")))
    h.append("<div style='margin-top:12px;font-size:12px;line-height:1.55;opacity:.55'>%s</div></div>" % "<br>".join(esc(n) for n in notes))
    return "".join(h)


def _meta_lines(report):
    e = report["env"]; pk = e.get("packages", {})
    lines = [("date", e["date_utc"]), ("GPU", e.get("gpu") or "none"), ("CPU", "%s, %s threads" % (e.get("cpu") or "?", e.get("cpu_threads"))),
             ("RAM", "%s GB" % e["ram_gb"] if e.get("ram_gb") else "?"), ("system", "%s, Python %s" % (e["system"], e["python"])),
             ("packages", ", ".join("%s %s" % kv for kv in pk.items())), ("scorer", "PaddleX converter, OmniDocBench %s, TEDS structure-only by %s" % (e.get("omnidocbench_commit") or "?",
                                                                                                     report.get("scorer") or "IBM's TEDS")),
             ("build", "%s, batches of %d%s" % (report["build_name"], report["batch"], ", LIMIT %d" % report["limit"] if report.get("limit") else "")),
             ("weights", ", ".join("%s sha256 %s" % kv for kv in e.get("weights_sha256", {}).items())),
             ("time", "whole run %s; %s" % (report["time"]["total"], ", ".join("%s %s" % kv for kv in report["time"]["steps"].items())))]
    return lines


def download_link(folder="out"):
    """links, as HTML, that save the report when the reader clicks them (the PDF if it was made, and the JSON).  The files travel
    inside the link itself, so it needs no server and works after the run has ended; nothing is downloaded until it is clicked."""
    import base64
    style = ("display:inline-block;margin:10px 10px 4px 0;padding:7px 14px;border:1px solid rgba(128,128,128,.45);border-radius:8px;"
             "font:500 13px system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:inherit;text-decoration:none")
    out = []
    for name, kind, text in (("report.pdf", "application/pdf", "Download the report (PDF)"), ("report.json", "application/json", "Download the numbers (JSON)")):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            with open(p, "rb") as f:
                out.append("<a download='%s' href='data:%s;base64,%s' style='%s'>%s</a>" % (name, kind, base64.b64encode(f.read()).decode("ascii"), style, text))
    return "".join(out) or "<span>The report is in the folder %s.</span>" % esc(folder)


def write(report, folder="out"):
    os.makedirs(folder, exist_ok=True); paths = {}
    p = os.path.join(folder, "report.json"); json.dump(report, io.open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False); paths["json"] = p
    meta = "".join("<tr><td style='padding:3px 14px 3px 0;color:%s;vertical-align:top;white-space:nowrap'>%s</td><td style='padding:3px 0'>%s</td></tr>"
                   % (MUTED, esc(k), esc(v)) for k, v in _meta_lines(report))
    ok = verdict(report)
    page = ("<!doctype html><meta charset='utf-8'><title>Reproduction report</title><body style=\"margin:0;background:#eef1f5;font-family:%s;color:%s\">"
            "<div style='max-width:1000px;margin:24px auto;background:#fff;color:#18202c;font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
            "border:1px solid %s;border-radius:14px;overflow:hidden'>"       # its own text colour: shown inside a dark notebook it must not take the page's
            "<div style='padding:18px 22px;background:%s;color:#fff;font-size:18px;font-weight:650'>Reproduction report: %s</div>"
            "<div style='padding:4px 22px 18px'>%s</div><div style='padding:14px 22px 20px;background:%s;border-top:1px solid %s'>"
            "<div style='font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:%s;font-weight:650;margin-bottom:6px'>the run</div>"
            "<table style='font-size:12.5px;border-collapse:collapse'>%s</table></div></div>"
            % (FONT, INK, LINE, GREEN if ok else RED, "every score matches" if ok else "something differs", result_html(report), WASH, LINE, MUTED, meta))
    p = os.path.join(folder, "report.html"); io.open(p, "w", encoding="utf-8").write(page); paths["html"] = p
    try:
        paths["pdf"] = _pdf(report, os.path.join(folder, "report.pdf"))
    except Exception as e:                      # no matplotlib, or no font: the JSON and the page are enough
        paths["pdf_error"] = "%s: %s" % (type(e).__name__, e)
    return paths


def _pdf(report, path):
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = report["rows"]; ok = verdict(report); ref = report["reference_name"]
    fig = plt.figure(figsize=(11.69, 8.27)); fig.patch.set_facecolor("white")
    fig.text(0.05, 0.93, "Reproduction report", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.05, 0.895, "TEDS-S on the four benchmarks: %s" % ("every score matches" if ok else "something differs"), fontsize=12, color=GREEN if ok else RED)
    ax = fig.add_axes([0.05, 0.50, 0.90, 0.36]); ax.axis("off")
    cols = ["benchmark", "tables", "this run", "reference", "difference", "match", "identical answers", "tables / s", "GPU memory"]
    cells = []
    for r in rows:
        d = r["teds"] - r["reference"]
        cells.append([r["name"], format(r["tables"], ","), "%.2f" % r["teds"], "%.2f" % r["reference"], "%+.2f" % _d(d), "yes" if abs(d) <= TOLERANCE else "NO",
                      "%s / %s" % (format(r["identical"], ","), format(r["answers"], ",")), "%.1f" % r["tables_per_s"] if r.get("tables_per_s") else "-",
                      "%s MB" % format(int(r["gpu_memory_mb"]), ",") if r.get("gpu_memory_mb") is not None else "-"])
    if len(rows) > 1:
        m, p = sum(r["teds"] for r in rows) / len(rows), sum(r["reference"] for r in rows) / len(rows)
        cells.append(["mean", "", "%.2f" % m, "%.2f" % p, "%+.2f" % _d(m - p), "", "", "", ""])
    t = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="right", colLoc="right", colWidths=[0.21, 0.075, 0.09, 0.1, 0.095, 0.07, 0.155, 0.09, 0.115])
    t.auto_set_font_size(False); t.set_fontsize(10.5); t.scale(1, 2.0)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(LINE); c.set_linewidth(0.6)
        if i == 0:
            c.set_facecolor(WASH); c.set_text_props(color=MUTED, fontweight="bold", fontsize=9)
        if j == 0:
            c.set_text_props(ha="left", fontweight="bold" if i > 0 else "bold"); c._loc = "left"
        if i > 0 and j == 2:
            c.set_text_props(fontweight="bold", fontsize=12)
        if i > 0 and j == 5 and cells[i - 1][5]:
            c.set_text_props(color=GREEN if cells[i - 1][5] == "yes" else RED, fontweight="bold")
    y = 0.44
    fig.text(0.05, y, "Reference: %s. A score matches when it is within %.2f of it." % (ref, TOLERANCE), fontsize=8.5, color=MUTED); y -= 0.022
    fig.text(0.05, y, "Identical answers: tables whose structure is character for character that of the authors' own batch-%d run of the same files."
             % report["batch"], fontsize=8.5, color=MUTED)
    y -= 0.045
    fig.text(0.05, y, "THE RUN", fontsize=8.5, color=MUTED, fontweight="bold"); y -= 0.03
    for k, v in _meta_lines(report):
        fig.text(0.05, y, k, fontsize=8.5, color=MUTED)
        for line in textwrap.wrap(str(v), 135) or [""]:
            fig.text(0.14, y, line, fontsize=8.5, color=INK); y -= 0.024
    fig.savefig(path, format="pdf"); plt.close(fig)
    return path
