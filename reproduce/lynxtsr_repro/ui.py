"""The run's dashboard.  Three ways of showing the same run, chosen by `mode`:

  "live"    a small app in the notebook cell: counters that tick, bars that move, a clock and a time-left that keep counting, live
            graphs of the GPU, the CPU and the speed, and a field of cells, one per batch, that fills as the batches are checked,
            read and scored.  Python only sends it numbers; the browser draws.
  "simple"  the same information as a picture that is redrawn in place (no script runs in the page).
  "text"    printed lines.

It only shows the run.  Nothing in the run depends on it: outside a notebook, or if drawing fails for any reason, it falls back to
printed lines and the run goes on.
"""
import html as _html
import json
import os
import subprocess
import threading
import time
import uuid

FONT = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
INK, MUTED, LINE, PAPER, WASH = "#18202c", "#667085", "#e3e7ee", "#ffffff", "#f6f8fb"
BLUE, GREEN, RED, AMBER = "#2f6fed", "#1a9b62", "#d1493f", "#b7791f"
GROUPS = ["Fetch and check", "Model on the GPU", "TEDS-S"]


def clock(s):
    s = int(max(0, s)); h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return "%d:%02d:%02d" % (h, m, sec) if h else "%d:%02d" % (m, sec)


def esc(x):
    return _html.escape(str(x))


class Machine(threading.Thread):
    """reads the machine every two seconds: GPU memory and load (nvidia-smi), CPU and RAM (psutil when present)."""

    def __init__(self, every=2.0, on_read=None):
        super().__init__(daemon=True); self.every = every; self.now = {}; self.peak_gpu_mb = 0.0; self._stop = threading.Event(); self.on_read = on_read
        try:
            import psutil
            self.ps = psutil; psutil.cpu_percent(None)
        except Exception:
            self.ps = None

    def read(self):
        d = {}
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            u, t, g = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
            d.update(gpu_mb=u, gpu_total_mb=t, gpu_load=g); self.peak_gpu_mb = max(self.peak_gpu_mb, u)
        except Exception:
            pass
        if self.ps:
            try:
                m = self.ps.virtual_memory(); d.update(cpu=self.ps.cpu_percent(None), ram_gb=m.used / 2 ** 30, ram_total_gb=m.total / 2 ** 30)
            except Exception:
                pass
        self.now = d

    def run(self):
        while not self._stop.is_set():
            self.read()
            if self.on_read:
                try:
                    self.on_read()
                except Exception:
                    pass
            self._stop.wait(self.every)

    def stop(self):
        self._stop.set()


class Dash:
    def __init__(self, title, chips=(), mode=None, unit=16, snapshot=None, record=None, look="flat", serve=None):
        self.look = look                                   # "flat" (ruled, no effects) or "glass" (the floating layer as glass)
        self.port = None; self._state = "{}"; self._linked = False; self.files = {}
        self.title, self.chips, self.unit = title, list(chips), int(unit); self.rows = []; self.by = {}; self.t0 = time.time(); self.result = ""; self.banner = None
        self.snapshot, self.record = snapshot, record; self._last = 0.0; self._said = {}; self._h = None; self._js = None; self._lock = threading.Lock()
        self.uid = uuid.uuid4().hex[:8]; self.rate = 0.0
        if mode is None:
            try:
                ip = get_ipython()  # noqa: F821  (defined inside a notebook only)
                mode = "live" if hasattr(ip, "kernel") else "text"
            except Exception:
                mode = "text"
        self.mode = mode; self.plain = mode == "text"
        if record:
            open(record, "w").close()
        self.machine = Machine(on_read=self._beat); self.machine.read(); self.machine.start()
        if serve:                                          # off unless asked for: on Colab the proxied page of its own does not load
            self._serve()                                  # (404 behind its port proxy, tried 26 Nov), so the notebook does not offer it

    # ---- the same dashboard on a page of its own -------------------------------------------------------------------------------
    def _serve(self):
        """a very small web server inside this process: '/' is the dashboard as a full page, '/state' its latest numbers (the page
        asks for them every 0.7 s), and, once the run has written its report, '/report.pdf', '/report.html' and '/report.json' -
        shown in the browser, not pushed as a download.  Read-only, on this machine only.  If it cannot start, the run goes on
        without it."""
        self.files = {}                                    # name -> (path, content type), set when the report is written
        try:
            import http.server
            dash = self

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    name = self.path.split("?")[0].rstrip("/").rsplit("/", 1)[-1]; extra = []
                    if name in dash.files:
                        with open(dash.files[name][0], "rb") as f:
                            body = f.read()
                        kind = dash.files[name][1]; extra = [("Content-Disposition", "inline; filename=\"%s\"" % name)]
                    elif name == "state":
                        body, kind = dash._state.encode("utf-8"), "application/json"
                    else:
                        body, kind = dash._page().encode("utf-8"), "text/html; charset=utf-8"
                    self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Cache-Control", "no-store")
                    for k, v in extra:
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler); self.port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        except Exception:
            self.port = None

    def _page(self):
        poll = ("<script>(function(){var api=window.__tsrDash_tab;function go(){fetch('state',{cache:'no-store'}).then(function(r){return r.json()})"
                ".then(function(s){api.update(s)}).catch(function(){}).then(function(){setTimeout(go,700)})}go()})();</script>")
        return ("<!doctype html><meta charset='utf-8'><title>Reproduction run</title><style>body{margin:0;padding:20px 12px;background:#000}</style><body>"
                + app_html("tab", json.loads(self._state) if self._state != "{}" else self.state()) + poll)

    def _link(self):
        """a link to the page of its own, shown once above the dashboard (a browser does not let a page open a tab by itself)."""
        if self._linked or not self.port:
            return
        self._linked = True
        link(self.port, "/", "Open the dashboard in its own tab")

    # ---- the steps --------------------------------------------------------------------------------------------------------------
    def add(self, group, key, bench, label, total):
        r = {"g": int(group), "key": key, "b": bench, "label": label, "total": int(total), "done": 0, "note": "", "state": "waiting", "t0": None, "t1": None, "summary": ""}
        self.rows.append(r); self.by[key] = r

    def start(self, key, note=""):
        r = self.by[key]; r.update(state="running", t0=time.time(), note=note)
        if self.plain:
            print("[%s] %s: %s ..." % (clock(time.time() - self.t0), GROUPS[r["g"]], r["label"]), flush=True)
        self._draw(force=True)

    def tick(self, key, done, note="", rate=None):
        r = self.by[key]; done = min(int(done), r["total"]) if r["total"] else int(done)
        r["done"] = max(r["done"], done)                   # a step's count never goes back
        if note:
            r["note"] = note
        if rate is not None:
            self.rate = float(rate)
        if self.plain and time.time() - self._said.get(key, 0) >= 20:
            self._said[key] = time.time()
            print("    %s  %s / %s  %s  %s" % (r["label"], format(r["done"], ","), format(r["total"], ","), r["note"], self._eta_text(r)), flush=True)
        self._draw()

    def done(self, key, summary=""):
        r = self.by[key]; r.update(state="done", t1=time.time(), done=r["total"], summary=summary)
        if r["g"] == 1:
            self.rate = 0.0
        if self.plain:
            print("[%s] %s: %s done in %s. %s" % (clock(time.time() - self.t0), GROUPS[r["g"]], r["label"], clock(r["t1"] - (r["t0"] or r["t1"])), summary), flush=True)
        self._draw(force=True)

    def fail(self, key, message):
        r = self.by[key]; r.update(state="failed", t1=time.time(), summary=message)
        if self.plain:
            print("FAILED %s: %s - %s" % (GROUPS[r["g"]], r["label"], message), flush=True)
        self._draw(force=True)

    def finish(self, text, ok=True, result_html=""):
        self.banner = (text, ok); self.result = result_html
        if self.plain:
            print("\n" + text, flush=True)
        self.machine.stop(); self._draw(force=True)

    # ---- the numbers the page is drawn from -------------------------------------------------------------------------------------
    def _eta(self, r):
        if r["state"] != "running" or not r["t0"] or r["done"] <= 0 or not r["total"]:
            return None
        return (time.time() - r["t0"]) * (r["total"] - r["done"]) / r["done"]

    def _eta_text(self, r):
        e = self._eta(r)
        return "about %s left" % clock(e) if e is not None else ""

    def _whole(self):
        """seconds left for the whole run, roughly: per step, what is left over the speed seen so far; a step not started yet gets
        a prior speed (model 60 tables / s; scoring 10 tables / s per CPU thread, at most 80)."""
        prior = {0: None, 1: 60.0, 2: min(80.0, 10.0 * (os.cpu_count() or 2))}; left = 0.0; now = time.time()
        for g in (0, 1, 2):
            rows = [r for r in self.rows if r["g"] == g]; todo = sum(r["total"] - r["done"] for r in rows if r["state"] in ("waiting", "running"))
            if not todo:
                continue
            spent = sum(((r["t1"] or now) - r["t0"]) for r in rows if r["t0"]); did = sum(r["done"] for r in rows if r["t0"])
            speed = (did / spent) if spent > 3 and did > 0 else prior[g]
            if not speed:
                return None
            left += todo / speed
        return left

    def state(self):
        now = time.time(); rows = []
        for r in self.rows:
            rows.append({"g": r["g"], "key": r["key"], "b": r["b"], "label": r["label"], "total": r["total"], "done": r["done"], "state": r["state"],
                         "note": r["note"], "summary": r["summary"], "secs": ((r["t1"] or now) - r["t0"]) if r["t0"] else 0, "eta": self._eta(r)})
        run = next((r for r in self.rows if r["state"] == "running"), None)
        w = (0.25, 0.30, 0.45); frac = 0.0
        for g in (0, 1, 2):
            rs = [r for r in self.rows if r["g"] == g]; tot = sum(r["total"] for r in rs) or 1
            frac += w[g] * sum(r["done"] for r in rs) / tot
        return {"title": self.title, "chips": self.chips, "unit": self.unit, "look": self.look, "elapsed": now - self.t0, "rows": rows, "machine": self.machine.now, "rate": self.rate,
                "now": ({"g": run["g"], "step": GROUPS[run["g"]], "label": run["label"], "note": run["note"], "eta": self._eta(run)} if run else None),
                "frac": frac, "whole": self._whole() if not self.banner else 0, "groups": GROUPS,
                "banner": ({"text": self.banner[0], "ok": self.banner[1]} if self.banner else None), "result": self.result}

    # ---- drawing ----------------------------------------------------------------------------------------------------------------
    def _beat(self):
        """the machine was read: redraw even if no step reported (a long download), so the page is never still."""
        if not self.banner:
            self._draw()

    def _draw(self, force=False):
        if not force and time.time() - self._last < 0.5:
            return
        if not self._lock.acquire(blocking=force):
            return
        try:
            self._last = time.time(); st = None
            if self.record or self.mode == "live" or self.port:
                st = self.state(); self._state = json.dumps(st)
            if self.mode in ("live", "simple"):
                self._link()
            if self.record:
                with open(self.record, "a", encoding="utf-8") as f:
                    f.write(json.dumps(st) + "\n")
            if self.snapshot:
                with open(self.snapshot, "w", encoding="utf-8") as f:
                    f.write("<!doctype html><meta charset='utf-8'><body style='margin:0;background:#eef1f5'>" + self.html())
            if self.mode == "live":
                from IPython.display import HTML, Javascript, display
                call = "window.__tsrDash_%s&&window.__tsrDash_%s.update(%s)" % (self.uid, self.uid, json.dumps(st))
                if self._h is None:
                    self._h = display(HTML(app_html(self.uid, st)), display_id=True); self._js = display(Javascript(call), display_id=True)
                else:
                    self._js.update(Javascript(call))
            elif self.mode == "simple":
                from IPython.display import HTML, display
                if self._h is None:
                    self._h = display(HTML(self.html()), display_id=True)
                else:
                    self._h.update(HTML(self.html()))
        except Exception:
            self.mode = "text"; self.plain = True          # never let the picture stop the run
        finally:
            self._lock.release()

    # ---- the "simple" picture ---------------------------------------------------------------------------------------------------
    def _bar(self, frac, color):
        return ("<div style='height:8px;background:%s;border-radius:6px;overflow:hidden'><div style='height:8px;width:%.1f%%;background:%s;"
                "border-radius:6px'></div></div>") % (LINE, 100 * max(0.0, min(1.0, frac)), color)

    def _gauge(self, label, value, frac, color=BLUE):
        return ("<div style='flex:1;min-width:150px'><div style='display:flex;justify-content:space-between;font-size:12px;color:%s'>"
                "<span>%s</span><span style='color:%s;font-variant-numeric:tabular-nums'>%s</span></div><div style='margin-top:5px'>%s</div></div>"
                ) % (MUTED, esc(label), INK, esc(value), self._bar(frac, color))

    def html(self):
        m = self.machine.now; el = time.time() - self.t0; out = []
        out.append("<div style=\"font-family:%s;max-width:1000px;margin:10px auto;border:1px solid %s;border-radius:14px;background:%s;color:%s;"
                   "overflow:hidden;line-height:1.35\">" % (FONT, LINE, PAPER, INK))
        chips = "".join("<span style='display:inline-block;margin:0 6px 4px 0;padding:3px 10px;border:1px solid %s;border-radius:999px;font-size:12px;"
                        "color:%s;background:%s'>%s</span>" % (LINE, INK, WASH, esc(c)) for c in self.chips)
        out.append("<div style='padding:18px 22px 12px;border-bottom:1px solid %s'><div style='display:flex;justify-content:space-between;align-items:baseline;"
                   "gap:12px;flex-wrap:wrap'><div style='font-size:19px;font-weight:650'>%s</div><div style='font-size:13px;color:%s;"
                   "font-variant-numeric:tabular-nums'>elapsed %s</div></div><div style='margin-top:9px'>%s</div></div>" % (LINE, esc(self.title), MUTED, clock(el), chips))
        g = []
        if "gpu_mb" in m:
            g.append(self._gauge("GPU memory", "%s / %s MB" % (format(int(m["gpu_mb"]), ","), format(int(m["gpu_total_mb"]), ",")), m["gpu_mb"] / max(m["gpu_total_mb"], 1)))
            g.append(self._gauge("GPU load", "%d %%" % m["gpu_load"], m["gpu_load"] / 100.0))
        if "cpu" in m:
            g.append(self._gauge("CPU", "%d %%" % m["cpu"], m["cpu"] / 100.0, AMBER))
            g.append(self._gauge("RAM", "%.1f / %.1f GB" % (m["ram_gb"], m["ram_total_gb"]), m["ram_gb"] / max(m["ram_total_gb"], 1e-9), AMBER))
        if g:
            out.append("<div style='display:flex;gap:22px;flex-wrap:wrap;padding:12px 22px;background:%s;border-bottom:1px solid %s'>%s</div>" % (WASH, LINE, "".join(g)))
        group = None
        out.append("<div style='padding:6px 22px 14px'>")
        for r in self.rows:
            if r["g"] != group:
                group = r["g"]
                out.append("<div style='margin:14px 0 6px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:%s;font-weight:650'>%d &middot; %s</div>"
                           % (MUTED, group + 1, esc(GROUPS[group])))
            st = r["state"]; frac = (r["done"] / r["total"]) if r["total"] else (1.0 if st == "done" else 0.0)
            color = {"waiting": LINE, "running": BLUE, "done": GREEN, "failed": RED}[st]
            mark = {"waiting": "&#9675;", "running": "&#9679;", "done": "&#10003;", "failed": "&#10007;"}[st]
            dur = clock(((r["t1"] or time.time()) - r["t0"])) if r["t0"] else ""
            if st == "done":
                right = "%s &middot; %s" % (esc(r["summary"]), dur) if r["summary"] else dur
            elif st == "failed":
                right = esc(r["summary"])
            elif st == "running":
                right = " &middot; ".join(x for x in (esc(r["note"]), esc(self._eta_text(r))) if x)
            else:
                right = "waiting"
            count = "%s / %s" % (format(r["done"], ","), format(r["total"], ",")) if r["total"] and st in ("running", "done") else ""
            out.append("<div style='display:grid;grid-template-columns:22px 190px 1fr 130px;gap:10px;align-items:center;padding:5px 0;font-size:13.5px'>"
                       "<div style='color:%s;font-size:14px;text-align:center'>%s</div><div style='font-weight:%s;color:%s'>%s</div><div>%s</div>"
                       "<div style='text-align:right;color:%s;font-variant-numeric:tabular-nums;font-size:12.5px'>%s</div></div>"
                       "<div style='margin:-2px 0 4px 32px;font-size:12px;color:%s;min-height:15px'>%s</div>"
                       % (color if st != "waiting" else MUTED, mark, "600" if st == "running" else "500", INK if st != "waiting" else MUTED, esc(r["label"]),
                          self._bar(frac, color), MUTED, count, RED if st == "failed" else MUTED, right))
        out.append("</div>")
        if self.result:
            out.append("<div style='padding:4px 22px 20px;border-top:1px solid %s'>%s</div>" % (LINE, self.result))
        if self.banner:
            text, ok = self.banner
            out.append("<div style='padding:13px 22px;background:%s;color:#fff;font-weight:600;font-size:14px'>%s</div>" % (GREEN if ok else RED, esc(text)))
        out.append("</div>")
        return "".join(out)


# ---- the "live" app -------------------------------------------------------------------------------------------------------------------
# Its markup, style and script are in live.html beside this file: __UID__ is replaced by a fresh id (several dashboards can share a
# page) and __STATE__ by the first state.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "live.html"), encoding="utf-8") as _f:
    APP = _f.read()


def app_html(uid, state):
    return APP.replace("__UID__", uid).replace("__STATE__", json.dumps(state).replace("</", "<\\/"))


def write_replay(record, out_html, speed=1.0, note="Replay of a recorded run", keep=110, look=None):
    """a recorded run (one state per line, written by Dash(record=...)) as a page that plays it back; at most `keep` states,
    evenly taken, plus the last."""
    states = [json.loads(line) for line in open(record, encoding="utf-8") if line.strip()]
    if len(states) > keep:
        step = len(states) / float(keep); states = [states[int(i * step)] for i in range(keep)] + [states[-1]]
    for s in states:
        s["chips"] = [note] + [c for c in s["chips"] if c != note]
        if look:
            s["look"] = look
        if s.get("now") and "g" not in s["now"]:
            s["now"]["g"] = GROUPS.index(s["now"]["step"])
    uid = "replay01"; first = states[0]
    player = ("<script>(function(){var T=%s,sp=%s,i=0,api=window.__tsrDash_%s;function go(){if(i>=T.length)return;api.update(T[i]);var d=i+1<T.length?(T[i+1].elapsed-T[i].elapsed)*1000/sp:0;"
              "i++;setTimeout(go,Math.max(30,d))}setTimeout(go,300)})();</script>") % (json.dumps(states).replace("</", "<\\/"), json.dumps(speed), uid)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>Run dashboard replay</title><style>body{margin:0;padding:20px 12px;background:#000}</style><body>"
                + app_html(uid, first) + player)
    return out_html


def link(port, path="/", text="Open"):
    """a link, shown in the notebook, to a page this process serves on `port`.  On Colab it goes through Colab's own port proxy
    (its helper's printed warning is kept off the page); elsewhere it is a plain localhost link.  Returns False if no link could be
    shown.  If a browser's privacy settings stop the new tab from loading, nothing is lost: the dashboard is in the cell and the
    report files are in out/."""
    try:
        from google.colab import output
        try:
            output.serve_kernel_port_as_window(port, path=path, anchor_text=text, skip_warning=True)
        except TypeError:                                  # a Colab without that argument: the same call, its print kept off the page
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                output.serve_kernel_port_as_window(port, path=path, anchor_text=text)
        return True
    except Exception:
        try:
            from IPython.display import HTML, display
            display(HTML("<a href='http://localhost:%d%s' target='_blank'>%s</a>" % (port, path, esc(text))))
            return True
        except Exception:
            return False


def beep():
    """a short sound when the run ends (the browser may keep it silent until the page has been clicked once)."""
    try:
        import numpy as np
        from IPython.display import Audio, display
        t = np.linspace(0, 0.9, int(22050 * 0.9), False)
        wave = np.sin(2 * np.pi * 660 * t) * (t < 0.28) + np.sin(2 * np.pi * 880 * t) * ((t > 0.33) & (t < 0.9)) * np.exp(-3 * (t - 0.33))
        display(Audio(wave, rate=22050, autoplay=True))
    except Exception:
        pass
