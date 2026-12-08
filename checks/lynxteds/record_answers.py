"""Makes answers.json.gz: table pairs and their scores by IBM's TEDS, the code in reproduce/lynxtsr_repro/teds.py.

    python checks/lynxteds/record_answers.py            (needs apted, distance and lxml)

The pairs come from a fixed seed: small tables, larger tables, and a few cases written by hand. Each pair carries IBM's TEDS-S
(structure only) and TEDS (structure and text). test_lynxteds_answers.py holds the reproduce scorer's TEDS-S step, on LynxTEDS and
on IBM's code, to the TEDS-S scores.
"""
from __future__ import annotations

import gzip
import io
import json
import platform
import random
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "answers.json.gz"
SEED = 20261208
WORDS = ["12", "3.4", "Total", "(5)", "—", "net", "Ж", "表", "a b", "", "1,204", "Brake pad", "  x  "]


def page(body: str) -> str:
    return f"<html><body><table>{body}</table></body></html>"


def cell(rng: random.Random) -> str:
    text = rng.choice(WORDS)
    if rng.random() < 0.15:
        text = f"<b>{text}</b>{rng.choice(WORDS)}"
    span = ""
    if rng.random() < 0.15:
        span += f' colspan="{rng.choice([2, 3])}"'
    if rng.random() < 0.1:
        span += f' rowspan="{rng.choice([2, 3])}"'
    return f"<td{span}>{text}</td>"


def table(rng: random.Random, rows: tuple[int, int], cols: tuple[int, int]) -> str:
    body = ["<tr>" + "".join(cell(rng) for _ in range(rng.randint(*cols))) + "</tr>" for _ in range(rng.randint(*rows))]
    if rng.random() < 0.4:
        k = rng.randint(1, len(body))
        return page("<thead>" + "".join(body[:k]) + "</thead><tbody>" + "".join(body[k:]) + "</tbody>")
    return page("".join(body))


def changed(html: str, rng: random.Random, most: int) -> str:
    """The table with up to `most` edits: a span added, a cell added or removed, a row removed, a word changed."""
    for _ in range(rng.randint(0, most)):
        r = rng.random()
        if r < 0.2 and "<td>" in html:
            html = html.replace("<td>", '<td colspan="2">', 1)
        elif r < 0.4:
            ends = [m.start() for m in re.finditer("</tr>", html)]
            i = rng.choice(ends)
            html = html[:i] + cell(rng) + html[i:]
        elif r < 0.6 and html.count("<td") > 1:
            starts = [m.start() for m in re.finditer("<td", html)]
            i = rng.choice(starts)
            html = html[:i] + html[html.find("</td>", i) + 5:]
        elif r < 0.7 and html.count("<tr>") > 1:
            starts = [m.start() for m in re.finditer("<tr>", html)]
            i = rng.choice(starts)
            html = html[:i] + html[html.find("</tr>", i) + 5:]
        else:
            old = rng.choice([w for w in WORDS if w and w in html] or ["x"])
            html = html.replace(old, rng.choice(WORDS), 1)
    return html


def by_hand() -> list[tuple[str, str]]:
    t = page("<tr><td>Part</td><td>2025</td></tr><tr><td>Brake pad</td><td>1,204</td></tr>")
    return [
        (t, t),                                                                          # the same table
        ("", t),                                                                         # nothing read
        (t, ""),                                                                         # no truth
        ("<html><body><p>a</p></body></html>", t),                                       # no table read
        (page("<thead><tr><td>Part</td><td>2025</td></tr></thead><tbody><tr><td>Brake pad</td><td>1,204</td></tr></tbody>"), t),
        (page("<tr><td><b><i>Part</i></b></td><td>2025<sup>1</sup></td></tr><tr><td>Brake pad</td><td>1,204</td></tr>"), t),
        (page('<tr><td colspan="2">Part 2025</td></tr><tr><td>Brake pad</td><td>1,204</td></tr>'), t),
        (page('<tr><td rowspan="2">Part</td><td>2025</td></tr><tr><td>1,204</td></tr>'), t),
        (page("<tr><td>   </td><td>2025</td></tr><tr><td>Brake pad</td><td></td></tr>"), t),
    ]


def pairs() -> list[tuple[str, str]]:
    rng = random.Random(SEED)
    out = by_hand()
    for _ in range(300):                                   # small tables: 1 to 6 rows, 1 to 5 cells a row
        t = table(rng, (1, 6), (1, 5))
        out.append((changed(t, rng, 3), t))
    for _ in range(60):                                    # larger tables: 8 to 20 rows, 3 to 8 cells a row
        t = table(rng, (8, 20), (3, 8))
        out.append((changed(t, rng, 6), t))
    return out


def main() -> None:
    sys.path.insert(0, str(ROOT / "reproduce"))
    from lynxtsr_repro.teds import TEDS

    structure, words = TEDS(structure_only=True), TEDS(structure_only=False)
    rows, t0 = [], time.perf_counter()
    for i, (pred, true) in enumerate(pairs()):
        rows.append({"pred": pred, "true": true, "teds_s": structure.evaluate(pred, true), "teds": words.evaluate(pred, true)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1} pairs scored, {time.perf_counter() - t0:.1f} s", flush=True)
    data = {
        "about": "Table pairs and their scores by IBM's TEDS (reproduce/lynxtsr_repro/teds.py), made by record_answers.py",
        "made_with": {"seed": SEED, "python": platform.python_version(), "apted": version("apted"),
                      "distance": version("distance"), "lxml": version("lxml")},
        "pairs": rows,
    }
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as f:
        f.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    OUT.write_bytes(buf.getvalue())
    print(f"{len(rows)} pairs in {time.perf_counter() - t0:.1f} s -> {OUT.name}, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
