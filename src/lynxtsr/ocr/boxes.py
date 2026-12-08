"""The text detector's probability map -> the boxes of its lines, and the lines' strips cut out of the picture.

A box is 4 x 2 corners in pixels of the picture, clockwise from the top left. The rules are PP-OCRv6's own (DBNet's post-processing,
PaddlePaddle's inference.yml): a line is a region of the map over THRESH whose mean is at least BOX, grown by UNCLIP.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

THRESH = 0.2        # a pixel of the map belongs to a line above this
BOX = 0.45          # a region is a line when the map's mean over it is at least this
UNCLIP = 1.4        # the region grows by area * UNCLIP / perimeter on every side
MOST = 3000         # at most this many regions are looked at
PAD = 127           # mid grey, the recogniser's padding


def boxes_of(prob: np.ndarray, size: tuple[int, int]) -> list[np.ndarray]:
    """prob: the map as bytes (0..255) at the detector's size; size: the picture's (height, width). The boxes that stand exactly
    upright (most of a table's) are done together in arrays, the tilted ones one by one."""
    H, W = prob.shape
    h, w = size
    mask = cv2.threshold(prob, int(THRESH * 255.0), 1, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0][:MOST]
    if not len(contours):
        return []
    rects = [cv2.minAreaRect(c) for c in contours]
    q = np.array([(c[0], c[1], d[0], d[1], g) for c, d, g in rects], np.float32)
    ok = np.minimum(q[:, 2], q[:, 3]) >= 3
    flat = q[:, 4] == 0.0
    up = ok & (flat | (np.abs(q[:, 4]) == 90.0))
    out: list[np.ndarray | None] = [None] * len(contours)
    u = np.flatnonzero(up)
    if len(u):
        cx, cy = q[u, 0], q[u, 1]
        a, b = np.where(flat[u], q[u, 2], q[u, 3]), np.where(flat[u], q[u, 3], q[u, 2])          # across, down
        x0, x1 = np.maximum(np.floor(cx - a / 2), 0).astype(np.int64), np.minimum(np.ceil(cx + a / 2), W - 1).astype(np.int64)
        y0, y1 = np.maximum(np.floor(cy - b / 2), 0).astype(np.int64), np.minimum(np.ceil(cy + b / 2), H - 1).astype(np.int64)
        integral = cv2.integral(prob, sdepth=cv2.CV_32S)
        total = integral[y1 + 1, x1 + 1].astype(np.int64) - integral[y0, x1 + 1] - integral[y1 + 1, x0] + integral[y0, x0]
        good = total >= BOX * 255.0 * ((x1 - x0 + 1) * (y1 - y0 + 1))
        d = a * b * UNCLIP / (2 * (a + b))
        tx, ty = np.trunc(cx - a / 2), np.trunc(cy - b / 2)                                       # whole pixels, as the polygon library
        bx, by = np.trunc(cx + a / 2), np.trunc(cy + b / 2)
        sx, sy = w / W, h / H
        X0, X1 = np.clip(np.clip(np.round((tx - d) * sx), 0, w), 0, w - 1), np.clip(np.clip(np.round((bx + d) * sx), 0, w), 0, w - 1)
        Y0, Y1 = np.clip(np.clip(np.round((ty - d) * sy), 0, h), 0, h - 1), np.clip(np.clip(np.round((by + d) * sy), 0, h), 0, h - 1)
        good &= ((X1 - X0).astype(np.int64) > 3) & ((Y1 - Y0).astype(np.int64) > 3)
        for j in np.flatnonzero(good):
            out[u[j]] = np.array([[X0[j], Y0[j]], [X1[j], Y0[j]], [X1[j], Y1[j]], [X0[j], Y1[j]]], np.float32)
    for i in np.flatnonzero(ok & ~up):
        out[i] = _tilted(prob, rects[i], (H, W), (h, w))
    return [p for p in out if p is not None]


def _tilted(prob, r, HW, hw):
    (H, W), (h, w) = HW, hw
    p = cv2.boxPoints(r)
    (a, b) = r[1]
    x0, y0 = max(0, int(math.floor(p[:, 0].min()))), max(0, int(math.floor(p[:, 1].min())))
    x1, y1 = min(W - 1, int(math.ceil(p[:, 0].max()))), min(H - 1, int(math.ceil(p[:, 1].max())))
    x0, y0 = min(x0, W - 1), min(y0, H - 1)
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(m, (p - (x0, y0)).astype(np.int32)[None], 1)
    if cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], m)[0] < BOX * 255.0:
        return None
    d = a * b * UNCLIP / (2 * (a + b))
    (cx, cy), (a, b), ang = cv2.minAreaRect(np.trunc(p))
    p = cv2.boxPoints(((cx, cy), (a + 2 * d, b + 2 * d), ang))
    p[:, 0] = np.clip(np.round(p[:, 0] * (w / W)), 0, w)
    p[:, 1] = np.clip(np.round(p[:, 1] * (h / H)), 0, h)
    p = _ordered(p)
    p[:, 0] = np.clip(p[:, 0], 0, w - 1)
    p[:, 1] = np.clip(p[:, 1], 0, h - 1)
    if int(np.linalg.norm(p[0] - p[1])) <= 3 or int(np.linalg.norm(p[0] - p[3])) <= 3:
        return None
    return p


def _ordered(p):
    s = p[np.argsort(p[:, 0], kind="stable")]
    left, right = s[:2], s[2:]
    left, right = left[np.argsort(left[:, 1], kind="stable")], right[np.argsort(right[:, 1], kind="stable")]
    return np.array([left[0], right[0], right[1], left[1]], np.float32)


def crop(im: np.ndarray, p) -> np.ndarray:
    """One line's strip: a slice when the box stands straight, else a perspective warp; an upright strip is turned."""
    p = np.asarray(p, np.float32)
    ww = int(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3])))
    hh = int(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2])))
    tilt = max(abs(p[0, 1] - p[1, 1]), abs(p[3, 1] - p[2, 1]), abs(p[0, 0] - p[3, 0]), abs(p[1, 0] - p[2, 0]))
    if tilt <= 1:
        x0, y0, x1, y1 = int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())
        s = im[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    else:
        ww, hh = max(1, ww), max(1, hh)
        t = cv2.getPerspectiveTransform(p, np.array([[0, 0], [ww, 0], [ww, hh], [0, hh]], np.float32))
        s = cv2.warpPerspective(im, t, (ww, hh), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if s.shape[0] / max(1, s.shape[1]) >= 1.5:
        s = np.rot90(s)
    return s


def crops(im: np.ndarray, boxes) -> list[np.ndarray]:
    """crop() for many boxes: the straight ones by slices together, the tilted ones one by one."""
    if not len(boxes):
        return []
    A = np.asarray(boxes, np.float32)
    tilt = np.abs(np.stack([A[:, 0, 1] - A[:, 1, 1], A[:, 3, 1] - A[:, 2, 1], A[:, 0, 0] - A[:, 3, 0], A[:, 1, 0] - A[:, 2, 0]])).max(0)
    lo, hi = A.min(1).astype(np.int64).tolist(), A.max(1).astype(np.int64).tolist()
    out = []
    for i, p in enumerate(boxes):
        if tilt[i] > 1:
            out.append(crop(im, p))
            continue
        (x0, y0), (x1, y1) = lo[i], hi[i]
        s = im[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        out.append(np.rot90(s) if s.shape[0] / max(1, s.shape[1]) >= 1.5 else s)
    return out


def rects_of(boxes) -> np.ndarray:
    """n x 4: x0, y0, x1, y1 of every box."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4, 2)
    return np.concatenate([b.min(1), b.max(1)], 1)
