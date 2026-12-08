"""LynxTSR + LynxOCR: a picture of one table in, its structure and its text out."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import cv2
import numpy as np

from .ocr.boxes import crops, rects_of
from .ocr.engine import LEAST, TextReader
from .ocr.grid import cut_plan, empty_boxes, text_height
from .reader import Image, TableReader, load_image
from .table import Table


class WholeTableReader:
    """Reads whole tables: rows, columns, merged cells and the text in every cell.

        reader = WholeTableReader()
        table = reader.read("table.png")
        table.to_markdown()                     # or to_html(), to_dict(); table.text[(row, col)] is one cell's text

    LynxTSR reads the structure while LynxOCR finds and reads every line of text in a thread beside it. Once the grid is known, a
    line that runs across a column edge is cut there and its pieces are read again, and a cell left empty that holds ink is read
    directly. The structure is LynxTSR's own, the same as TableReader's.

    weights, device, build and threads as for TableReader. Use one reader per thread.
    """

    def __init__(self, weights: str | os.PathLike | None = None, device: str = "auto", build: str = "auto", threads: int = 0):
        self.structure = TableReader(weights, device, build, threads)
        self.device, self.build = self.structure.device, self.structure.build
        self._side = ThreadPoolExecutor(1, thread_name_prefix="lynxocr")          # every OCR call runs in this one thread
        self.text = self._side.submit(TextReader, weights, self.device, self.build, threads).result()
        if self.device == "cuda":                     # record every CUDA graph now, one network at a time
            blank = np.full((488, 488, 3), 255, np.uint8)
            for _ in range(3):
                self._side.submit(self.text.warm).result()
                self.structure.read(blank)

    def _every_line(self, im, f):
        b = f.result()
        return self.text.recognise(crops(im, b)) if b else []

    def read(self, image: Image) -> Table:
        """One picture -> its table, with `text` and `lines` filled. `seconds` times the whole read."""
        im = load_image(image)
        t0 = time.perf_counter()
        o, go = self.text, self._side.submit
        f1 = go(o.detect, im)
        f2 = go(self._every_line, im, f1)                  # every line, as if the grid changed nothing
        t = self.structure.read(im)
        b = f1.result()
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        whole, pieces, _ = cut_plan(grey, b, t)
        new = [q for i in sorted(pieces) for q in pieces[i]]
        R = [tuple(q) for q in rects_of(b).tolist()]
        N = [tuple(q) for q in rects_of(new).tolist()]
        e = empty_boxes(grey, t, t.assign([("x", R[i]) for i in whole] + [("x", q) for q in N]), text_height(b))
        strips = crops(im, new) + crops(im, [q for _, q in e])
        f3 = go(o.recognise, strips) if strips else None
        out = []
        for i, (txt, sc) in enumerate(f2.result()):
            if i in whole and sc >= LEAST and txt.strip():
                out.append((txt, R[i], sc))
        if f3:
            for j, (txt, sc) in enumerate(f3.result()):
                if sc >= LEAST and txt.strip():
                    if j < len(new):
                        out.append((txt, N[j], sc))
                    else:
                        i, q = e[j - len(new)]
                        x0, y0, x1, y1 = t.cells[i].box
                        a = rects_of([q])[0].tolist()
                        out.append((txt, (max(a[0], x0), max(a[1], y0), min(a[2], x1), min(a[3], y1)), sc))
        t.lines = out
        t.text = t.assign([(x, q) for x, q, _ in out])
        t.seconds = time.perf_counter() - t0
        return t

    def read_many(self, images: Iterable[Image]) -> list[Table]:
        """Many pictures -> their tables, in order."""
        return [self.read(x) for x in images]

    def close(self) -> None:
        self._side.shutdown()
