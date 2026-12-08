"""The answer: a table's rows, columns and cells."""
from __future__ import annotations

import html as _html
from dataclasses import dataclass, field
from functools import cached_property
from typing import Iterable, Mapping, Sequence

import numpy as np

from . import glue


@dataclass(frozen=True)
class Cell:
    """One cell. `box` is (x0, y0, x1, y1) in pixels of the picture that was read."""

    row: int
    col: int
    row_span: int
    col_span: int
    box: tuple[float, float, float, float]


@dataclass
class Table:
    """A table: its structure, and its text when it was read.

    grid       rows x columns of OTSL classes (see lynxtsr.glue)
    row_edges  the rows' edges from top to bottom, in pixels (rows + 1 values)
    col_edges  the columns' edges from left to right, in pixels (columns + 1 values)
    merged     False when the grid was too large for the merger (more than 2,560 cells) and every place is its own cell
    text       {(row, column): the cell's text}, filled by WholeTableReader; None when only the structure was read
    lines      the lines of text read, [(text, (x0, y0, x1, y1), score)], filled by WholeTableReader
    """

    grid: np.ndarray
    row_edges: list[float]
    col_edges: list[float]
    merged: bool = True
    seconds: float = field(default=0.0, compare=False)
    text: dict[tuple[int, int], str] | None = field(default=None, compare=False)
    lines: list[tuple[str, tuple[float, float, float, float], float]] | None = field(default=None, compare=False)

    @property
    def n_rows(self) -> int:
        return int(self.grid.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.grid.shape[1])

    @property
    def otsl(self) -> str:
        """The structure as OTSL tokens: <fcel>, <lcel>, <ucel>, <xcel> and <nl>."""
        return glue.otsl(self.grid)

    @cached_property
    def cells(self) -> list[Cell]:
        """The cells, row by row. Every place of the grid belongs to exactly one cell: where the grid implies two cells that
        overlap, a span stops at the other cell, and a place left over is its own cell."""
        g = self.grid
        nr, nc = g.shape
        taken = np.zeros((nr, nc), bool)
        out: list[Cell] = []
        for r in range(nr):
            for c in range(nc):
                if g[r, c] != glue.START or taken[r, c]:
                    continue
                c1 = c + 1
                while c1 < nc and g[r, c1] == glue.LEFT and not taken[r, c1]:
                    c1 += 1
                r1 = r + 1
                while r1 < nr and g[r1, c] == glue.UP and not (taken[r1, c:c1].any() or (g[r1, c:c1] == glue.START).any()):
                    r1 += 1
                taken[r:r1, c:c1] = True
                out.append(self._cell(r, c, r1, c1))
        for r, c in zip(*np.nonzero(~taken)):
            out.append(self._cell(int(r), int(c), int(r) + 1, int(c) + 1))
        return sorted(out, key=lambda k: (k.row, k.col))

    def _cell(self, r: int, c: int, r1: int, c1: int) -> Cell:
        box = (self.col_edges[c], self.row_edges[r], self.col_edges[c1], self.row_edges[r1])
        return Cell(r, c, r1 - r, c1 - c, box)

    # ---- output ------------------------------------------------------------------------------------------------------
    def to_html(self, text: Mapping[tuple[int, int], str] | None = None) -> str:
        """The table as HTML. `text` gives the words of a cell by its (row, column); by default the table's own text (none when
        only the structure was read)."""
        text = (self.text if text is None else text) or {}
        rows: list[list[str]] = [[] for _ in range(self.n_rows)]
        for k in self.cells:
            span = (f' rowspan="{k.row_span}"' if k.row_span > 1 else "") + (f' colspan="{k.col_span}"' if k.col_span > 1 else "")
            rows[k.row].append(f"<td{span}>{_html.escape(text.get((k.row, k.col), ''))}</td>")
        return "<table>" + "".join("<tr>" + "".join(r) + "</tr>" for r in rows) + "</table>"

    def to_markdown(self, text: Mapping[tuple[int, int], str] | None = None) -> str:
        """The table as a Markdown (GitHub) table; the first row is its header. Markdown has no merged cells, so a merged cell's
        text is written in every place it covers. `text` as for to_html."""
        text = (self.text if text is None else text) or {}
        g = [[""] * self.n_cols for _ in range(self.n_rows)]
        for k in self.cells:
            s = " ".join(text.get((k.row, k.col), "").replace("\\", "\\\\").replace("|", "\\|").split())
            for r in range(k.row, k.row + k.row_span):
                for c in range(k.col, k.col + k.col_span):
                    g[r][c] = s
        out = ["| " + " | ".join(r) + " |" for r in g]
        out.insert(1, "|" + "|".join(["---"] * self.n_cols) + "|")
        return "\n".join(out)

    def to_dict(self) -> dict:
        """The table as plain data, for JSON. With its text read, every cell has a "text" and the table its "lines"."""
        d = self._dict()
        if self.text is not None:
            for c, k in zip(d["cells"], self.cells):
                c["text"] = self.text.get((k.row, k.col), "")
        if self.lines is not None:
            d["lines"] = [{"text": s, "box": [round(v, 2) for v in q], "score": round(float(sc), 4)} for s, q, sc in self.lines]
        return d

    def _dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "merged": self.merged,
            "row_edges": [round(v, 2) for v in self.row_edges],
            "col_edges": [round(v, 2) for v in self.col_edges],
            "otsl": self.otsl,
            "cells": [
                {"row": k.row, "col": k.col, "row_span": k.row_span, "col_span": k.col_span, "box": [round(v, 2) for v in k.box]}
                for k in self.cells
            ],
        }

    def assign(self, words: Iterable[tuple[str, Sequence[float]]]) -> dict[tuple[int, int], str]:
        """Put words into cells. `words` yields (text, box), the box (x0, y0, x1, y1) in pixels of the picture that was read,
        from a PDF's text layer or from any OCR. A word belongs to the cell that holds its centre; inside a cell, lines go
        from top to bottom and words from left to right. The result goes to `to_html`."""
        owner = np.full(self.grid.shape, -1, np.int64)
        for i, k in enumerate(self.cells):
            owner[k.row:k.row + k.row_span, k.col:k.col + k.col_span] = i
        ya, xa = np.asarray(self.row_edges[1:-1]), np.asarray(self.col_edges[1:-1])
        bag: list[list[tuple[float, float, float, str]]] = [[] for _ in self.cells]
        for txt, (x0, y0, x1, y1) in words:
            cy, cx = (y0 + y1) / 2.0, (x0 + x1) / 2.0
            r = min(int(np.searchsorted(ya, cy, side="right")), self.n_rows - 1)
            c = min(int(np.searchsorted(xa, cx, side="right")), self.n_cols - 1)
            bag[owner[r, c]].append((cy, x0, abs(y1 - y0), txt))
        return {(k.row, k.col): _lines(b) for k, b in zip(self.cells, bag) if b}


def _lines(words: list[tuple[float, float, float, str]]) -> str:
    """The words of one cell in reading order: a new line starts when a word's centre drops by half a word's height."""
    lines: list[list[tuple[float, str]]] = []
    cur: list[tuple[float, str]] = []
    top, height = 0.0, 0.0
    for cy, x0, h, txt in sorted(words):
        if cur and cy - top > 0.5 * max(height, h, 1e-6):
            lines.append(cur)
            cur = []
        if not cur:
            top, height = cy, h
        cur.append((x0, txt))
    if cur:
        lines.append(cur)
    return " ".join(" ".join(t for _, t in sorted(ln)) for ln in lines)
