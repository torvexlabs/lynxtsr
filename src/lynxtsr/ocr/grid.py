"""What the text reader does once LynxTSR's grid is known.

  cut    a line that runs across a column edge between two different cells is cut there, when a blank gap lies within 0.35 of the
         line's height of the edge; the pieces are read again
  empty  a cell that got no text but holds ink (ruling lines removed, specks and rows of dots skipped) is read directly, line by line
"""
from __future__ import annotations

import cv2
import numpy as np

from .boxes import rects_of

INK = 40          # grey levels away from the local background
NEAR = 0.35       # a cut's gap lies this many line heights from the column edge at most


def owner_of(t) -> np.ndarray:
    """rows x columns: the index of the cell that holds each place."""
    o = np.full(t.grid.shape, -1, np.int64)
    for i, k in enumerate(t.cells):
        o[k.row:k.row + k.row_span, k.col:k.col + k.col_span] = i
    return o


def ink_of(g: np.ndarray) -> np.ndarray:
    """a piece of the picture (grey) -> where its ink is: away from its own background."""
    if g.size == 0:
        return np.zeros(g.shape, bool)
    m = _median(g)
    return (g > m + INK) | (g < m - INK) if m - INK >= 0 else g > m + INK


def _median(g: np.ndarray) -> int:
    """int(np.median(g)) of bytes, from their counts."""
    c = np.bincount(g.ravel(), minlength=256).cumsum()
    n = g.size
    return int((int(np.searchsorted(c, (n - 1) // 2, side="right")) + int(np.searchsorted(c, n // 2, side="right"))) / 2)


def text_height(boxes) -> float | None:
    """the median height of the lines that are wider than high (None for fewer than 3)."""
    if not len(boxes):
        return None
    q = rects_of(boxes)
    h = (q[:, 3] - q[:, 1])[q[:, 2] - q[:, 0] >= 0.6 * (q[:, 3] - q[:, 1])]
    return float(np.median(h)) if len(h) >= 3 else None


def cut_plan(grey: np.ndarray, boxes, t):
    """-> (the set of boxes left whole, {box: its pieces}, how many cuts)."""
    if not len(boxes):
        return set(), {}, 0
    A = np.asarray(boxes, np.float32)
    Q = rects_of(A)
    tilts = np.abs(np.stack([A[:, 0, 1] - A[:, 1, 1], A[:, 3, 1] - A[:, 2, 1], A[:, 0, 0] - A[:, 3, 0], A[:, 1, 0] - A[:, 2, 0]])).max(0)
    hs = Q[:, 3] - Q[:, 1]
    inner = np.asarray(t.col_edges[1:-1], np.float64)
    if len(inner):
        cross = (inner[None] > (Q[:, 0] + 0.3 * hs)[:, None]) & (inner[None] < (Q[:, 2] - 0.3 * hs)[:, None])
    else:
        cross = np.zeros((len(Q), 0), bool)
    maybe = (tilts <= np.maximum(1.0, 0.15 * hs)) & (Q[:, 2] - Q[:, 0] >= 1.2 * hs) & cross.any(1)
    own = owner_of(t)
    ya, xe = np.asarray(t.row_edges[1:-1]), t.col_edges
    whole, pieces, n = set(), {}, 0
    for i, p in enumerate(boxes):
        if not maybe[i]:
            whole.add(i)
            continue
        x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
        tilt = max(abs(p[0, 1] - p[1, 1]), abs(p[3, 1] - p[2, 1]), abs(p[0, 0] - p[3, 0]), abs(p[1, 0] - p[2, 0]))
        h = y1 - y0
        if tilt > max(1.0, 0.15 * h) or x1 - x0 < 1.2 * h:
            whole.add(i)
            continue
        r = min(int(np.searchsorted(ya, (y0 + y1) / 2, side="right")), t.n_rows - 1)
        edges = [c for c in range(1, t.n_cols) if x0 + 0.3 * h < xe[c] < x1 - 0.3 * h and own[r, c - 1] != own[r, c]]
        if not edges:
            whole.add(i)
            continue
        X0, X1, Y0, Y1 = int(x0), int(np.ceil(x1)), int(y0), int(np.ceil(y1))
        a, b = Y0 + int(round(0.12 * (Y1 - Y0))), Y1 - int(round(0.12 * (Y1 - Y0)))
        col = ink_of(grey[a:max(b, a + 1), X0:X1]).any(0)
        cuts = []
        for c in edges:
            e = xe[c] - X0
            lo, hi = max(0, int(np.floor(e - NEAR * h))), min(len(col), int(np.ceil(e + NEAR * h)) + 1)
            free = [q for q in range(lo, hi) if not col[q]]
            if not free:
                continue
            left = max((q for q in free if q <= e), default=None)
            right = min((q for q in free if q >= e), default=None)
            left = right if left is None else left
            right = left if right is None else right
            cuts.append((X0 + left, X0 + right))
        if not cuts:
            whole.add(i)
            continue
        s = x0
        piece = []
        for left, q in cuts + [(x1, None)]:
            if left - s > 0.15 * h and ink_of(grey[a:max(b, a + 1), int(s):int(np.ceil(left))]).any():
                piece.append(np.array([[s, y0], [left, y0], [left, y1], [s, y1]], np.float32))
            s = q
        pieces[i] = piece
        n += len(cuts)
    return whole, pieces, n


def empty_boxes(grey: np.ndarray, t, filled, text_h: float | None = None):
    """the ink lines inside the cells that got no text -> [(cell index, 4 x 2 corners)]."""
    out = []
    for i, k in enumerate(t.cells):
        if (k.row, k.col) in filled:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in k.box)
        x0, y0, x1, y1 = max(0, x0 + 1), max(0, y0 + 1), min(grey.shape[1], x1 - 1), min(grey.shape[0], y1 - 1)
        if x1 - x0 < 4 or y1 - y0 < 5:
            continue
        g = grey[y0:y1, x0:x1]
        lo, hi, _, _ = cv2.minMaxLoc(g)
        if hi - lo <= INK:                     # no ink can be in it
            continue
        m = ink_of(g)
        m[m.mean(1) > 0.7, :] = False          # ruling lines
        m[:, m.mean(0) > 0.7] = False
        if m.any():
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for j in range(1, n):
                w, h, a = st[j, cv2.CC_STAT_WIDTH], st[j, cv2.CC_STAT_HEIGHT], st[j, cv2.CC_STAT_AREA]
                touch = st[j, cv2.CC_STAT_LEFT] == 0 or st[j, cv2.CC_STAT_LEFT] + w == m.shape[1] or st[j, cv2.CC_STAT_TOP] == 0 or st[j, cv2.CC_STAT_TOP] + h == m.shape[0]
                if a < 4 or (touch and (w <= 2 or h <= 2)):      # specks, and slivers of a border or of a neighbour's letter
                    m[lab == j] = False
        if not m.any():
            continue
        rows = np.flatnonzero(m.any(1))
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
        for q in runs:
            a, b = int(q[0]), int(q[-1]) + 1
            cs = np.flatnonzero(m[a:b].any(0))
            left, right = int(cs[0]), int(cs[-1]) + 1
            if b - a < 2 or right - left < 2 or (b - a < 4 and right - left < 4):
                continue
            if text_h:                              # specks and rows of dots: every piece far smaller than the table's letters, and none a dash
                k2, _, sq, _ = cv2.connectedComponentsWithStats(m[a:b].astype(np.uint8), connectivity=8)
                big = [max(sq[j, cv2.CC_STAT_WIDTH], sq[j, cv2.CC_STAT_HEIGHT]) for j in range(1, k2)]
                if max(big) < 0.35 * text_h and not (k2 == 2 and right - left >= 0.6 * text_h):
                    continue
            pad = max(2, int(round(0.25 * (b - a))))
            pad_y = max(pad, 5) if b - a < 5 else pad          # a dash gets a line's height
            X0, X1 = max(0, x0 + left - pad), min(grey.shape[1], x0 + right + pad)
            Y0, Y1 = max(0, y0 + a - pad_y), min(grey.shape[0], y0 + b + pad_y)
            out.append((i, np.array([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], np.float32)))
    return out
