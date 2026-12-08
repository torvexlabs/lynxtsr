"""lynxtsr PICTURE|FOLDER ...: whole tables (structure and text) as HTML, Markdown, JSON, CSV or Excel; --structure for LynxTSR
alone."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from . import __version__

PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUFFIX = {"html": ".html", "markdown": ".md", "json": ".json", "csv": ".csv", "xlsx": ".xlsx", "otsl": ".txt"}


def pictures(paths: list[str]) -> list[Path]:
    """The pictures named, a folder standing for the pictures in it (not its subfolders), in name order."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in PICTURES)
        else:
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lynxtsr", description="Read tables from pictures: rows, columns, merged cells and the text in them.")
    ap.add_argument("images", nargs="+", help="pictures of one table each, or folders of them")
    ap.add_argument("--format", choices=list(SUFFIX), default="html", help="xlsx needs --out (one Excel file per picture)")
    ap.add_argument("--structure", action="store_true", help="LynxTSR alone: the structure without the text")
    ap.add_argument("--out", help="a folder: one file per picture (default: print)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--build", choices=["auto", "fp32", "fp16"], default="auto")
    ap.add_argument("--weights", help="the folder with the model files (default: fetched from Hugging Face)")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.format == "xlsx" and not a.out:
        ap.error("--format xlsx writes Excel files: give --out FOLDER")
    if a.format == "xlsx" and importlib.util.find_spec("openpyxl") is None:
        print('--format xlsx needs openpyxl: pip install "lynxtsr[excel]"', file=sys.stderr)
        return 1
    files = pictures(a.images)
    if not files:
        print("no pictures found", file=sys.stderr)
        return 1
    if a.structure:
        from .reader import TableReader as Reader
    else:
        from .whole import WholeTableReader as Reader
    reader = Reader(a.weights, a.device, a.build)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    else:
        try:
            sys.stdout.reconfigure(encoding="utf-8")          # the text can be in any script
        except (AttributeError, ValueError):
            pass
    failed = 0
    for i, f in enumerate(files):
        try:
            t = reader.read(f)
        except (OSError, ValueError) as e:
            print(f"{f}: {e}", file=sys.stderr)
            failed += 1
            continue
        if a.format == "xlsx":
            t.to_excel(out / f"{f.stem}.xlsx")
            continue
        text = {"html": t.to_html, "markdown": t.to_markdown, "csv": t.to_csv, "otsl": lambda: t.otsl,
                "json": lambda: json.dumps(t.to_dict(), ensure_ascii=False)}[a.format]()
        if out:
            (out / f"{f.stem}{SUFFIX[a.format]}").write_text(text, encoding="utf-8", newline="" if a.format == "csv" else None)
        else:
            print(("\n" if i and a.format in ("markdown", "csv") else "") + text.rstrip("\n"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
