"""LynxOCR: PP-OCRv6 (PaddlePaddle) read on a few fixed shapes.

    picture -> one of 3 canvases -> [small detector] -> line boxes -> strips 48 px high -> [tiny recogniser] -> text and score
                                                                                       -> [small recogniser] for the lines under 0.98

Every picture goes on one of a few canvases and every batch of lines on one of a few strip shapes, all holding 1,920 columns. On a GPU
each shape is its own recorded CUDA graph (a new shape would make cuDNN set every convolution up again); on a CPU the same shapes go
through plain sessions, so both devices see the same pixels and differ only by FP16 against FP32.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..reader import Image, _NoGPU, _onnxruntime, load_image
from ..weights import OCR_FILES, get_files
from .boxes import PAD, boxes_of, crops, rects_of

CANVASES = ((320, 960), (480, 960), (960, 960))          # the detector's canvases, height x width, the smallest first
LONG = 960            # a picture's long side at the detector, at most
ENLARGE = 4.0         # a small picture is enlarged towards the canvas, at most this many times
PIXELS = 1920         # every batch of strips holds this many columns
STRIPS = {"tiny": (160, 320, 480, 640, 960, 1920), "small": (320, 480, 640, 960, 1920)}
FILL = {"tiny": 99, "small": 0}   # a batch's free places go to lines at most this many strip widths narrower
DIM = {"tiny": 80, "small": 120}  # the width of the recogniser's features
SURE = 0.98           # the tiny recogniser's lines under this score are read again by the small one
LEAST = 0.5           # a line under this score is dropped


def _session(ort, path, device: str, threads: int = 0, shape: dict | None = None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if device == "cpu":
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    so.intra_op_num_threads = 1                                   # every kernel is on the GPU: no CPU threads spinning
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for k, v in (shape or {}).items():
        so.add_free_dimension_override_by_name(k, v)
    opt = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0",
           "enable_cuda_graph": "1"}
    s = ort.InferenceSession(str(path), so, providers=[("CUDAExecutionProvider", opt), "CPUExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise _NoGPU("ONNX Runtime did not start its GPU backend: the CUDA 12 / cuDNN 9 libraries were not found")
    return s


# ---- the networks, on a GPU (one CUDA graph per shape) or a CPU ------------------------------------------------------------------
class _GpuDetector:
    def __init__(self, ort, path):
        self.ort, self.path, self.nets = ort, path, {}

    def __call__(self, canvas: np.ndarray) -> np.ndarray:
        c = canvas.shape[1:3]
        if c not in self.nets:
            s = _session(self.ort, self.path, "cuda", shape={"H": c[0], "W": c[1]})
            x = self.ort.OrtValue.ortvalue_from_numpy(canvas, "cuda", 0)
            y = self.ort.OrtValue.ortvalue_from_shape_and_type([1, c[0], c[1]], np.uint8, "cuda", 0)
            b = s.io_binding()
            b.bind_ortvalue_input("picture", x)
            b.bind_ortvalue_output("map", y)
            self.nets[c] = (s, b, x, y)
        s, b, x, y = self.nets[c]
        x.update_inplace(canvas)
        s.run_with_iobinding(b)
        return y.numpy()


class _CpuDetector:
    def __init__(self, ort, path, threads):
        self.s = _session(ort, path, "cpu", threads)

    def __call__(self, canvas: np.ndarray) -> np.ndarray:
        return self.s.run(["map"], {"picture": canvas})[0]


class _GpuRecogniser:
    """body (strips -> features) per strip shape, all writing one feature buffer that the head (features -> letter, score) reads."""

    def __init__(self, ort, body, head, dim, half):
        self.ort, self.body, self.dim = ort, body, dim
        self.f = np.float16 if half else np.float32
        steps = PIXELS // 8
        OV = ort.OrtValue
        self.feat = OV.ortvalue_from_shape_and_type([steps, dim], self.f, "cuda", 0)
        self.head = _session(ort, head, "cuda", shape={"N": steps})
        self.hb = self.head.io_binding()
        self.hb.bind_input("tokens", "cuda", 0, self.f, [steps, dim], self.feat.data_ptr())
        self.letter = OV.ortvalue_from_shape_and_type([steps], np.int32, "cuda", 0)
        self.score = OV.ortvalue_from_shape_and_type([steps], np.float32, "cuda", 0)
        self.hb.bind_ortvalue_output("letter", self.letter)
        self.hb.bind_ortvalue_output("score", self.score)
        self.nets = {}

    def __call__(self, strips: np.ndarray):
        b, w = len(strips), strips.shape[2]
        if w not in self.nets:
            s = _session(self.ort, self.body, "cuda", shape={"B": b, "W": w})
            x = self.ort.OrtValue.ortvalue_from_numpy(strips, "cuda", 0)
            ib = s.io_binding()
            ib.bind_ortvalue_input("strips", x)
            ib.bind_output("features", "cuda", 0, self.f, [b, w // 8, self.dim], self.feat.data_ptr())
            self.nets[w] = (s, ib, x)
        s, ib, x = self.nets[w]
        x.update_inplace(strips)
        s.run_with_iobinding(ib)
        self.head.run_with_iobinding(self.hb)
        k = b * (w // 8)
        return self.letter.numpy()[:k].reshape(b, -1), self.score.numpy()[:k].reshape(b, -1)


class _CpuRecogniser:
    def __init__(self, ort, body, head, dim, threads):
        self.body, self.head, self.dim = _session(ort, body, "cpu", threads), _session(ort, head, "cpu", threads), dim

    def __call__(self, strips: np.ndarray):
        f = self.body.run(["features"], {"strips": strips})[0]
        letter, score = self.head.run(["letter", "score"], {"tokens": f.reshape(-1, self.dim)})
        return letter.reshape(len(strips), -1), score.reshape(len(strips), -1)


class _Recogniser:
    """strips of any size -> [(text, score)]: the widest lines first, a batch's free places to the next widest."""

    def __init__(self, net, letters: Path, widths: Sequence[int], fill: int):
        self.net, self.widths, self.fill = net, tuple(widths), fill
        self.letters = [""] + Path(letters).read_text(encoding="utf-8").split("\n") + [" "]
        self.bufs: dict[int, np.ndarray] = {}

    def _buf(self, w: int) -> np.ndarray:
        if w not in self.bufs:
            self.bufs[w] = np.full((PIXELS // w, 48, w, 3), PAD, np.uint8)
        return self.bufs[w]

    def warm(self) -> None:
        for w in self.widths[::-1]:
            self.net(self._buf(w))

    def __call__(self, strips: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        n = len(strips)
        need = [max(1, int(math.ceil(48.0 * s.shape[1] / max(1, s.shape[0])))) for s in strips]
        order = sorted(range(n), key=lambda i: -need[i])
        out = [("", 0.0)] * n
        W, a = self.widths, 0
        while a < n:
            w = next((q for q in W if need[order[a]] <= q), W[-1])
            buf = self._buf(w)
            lo = W.index(w) - self.fill
            idx = [i for i in order[a:a + len(buf)] if lo <= 0 or need[i] > W[lo - 1]]
            a += len(idx)
            buf.fill(PAD)
            for j, i in enumerate(idx):
                nw = min(need[i], w)
                buf[j, :, :nw] = cv2.resize(np.ascontiguousarray(strips[i]), (nw, 48))
            L, S = self.net(buf)
            for j, i in enumerate(idx):
                out[i] = self._text(L[j], S[j])
        return out

    def _text(self, ids: np.ndarray, sc: np.ndarray) -> tuple[str, float]:
        keep = ids != 0
        keep[1:] &= ids[1:] != ids[:-1]
        if not keep.any():
            return "", 0.0
        return "".join(self.letters[k] for k in ids[keep]), float(sc[keep].mean())


# ---- the reader ------------------------------------------------------------------------------------------------------------------
class TextReader:
    """LynxOCR: the lines of text in a picture, with their boxes.

        ocr = TextReader()
        ocr.read("table.png")          # [(text, (x0, y0, x1, y1), score)], boxes in pixels of the picture

    PP-OCRv6 (PaddlePaddle): the small detector finds the lines, the tiny recogniser reads every line, and the small recogniser
    reads again the lines the tiny one is not sure of.

    weights  the folder with the ONNX files; by default they come from Hugging Face (or the LYNXTSR_WEIGHTS folder)
    device   "cpu", "cuda" or "auto" (the GPU when ONNX Runtime can start it, the CPU otherwise)
    build    "fp16" (GPU only), "fp32", or "auto" = fp16 on a GPU, fp32 on a CPU
    threads  ONNX Runtime's CPU threads; 0 = its own choice

    On a GPU the reader's CUDA graphs belong to the thread that records them: make and use a reader in one thread.
    """

    def __init__(self, weights: str | os.PathLike | None = None, device: str = "auto", build: str = "auto", threads: int = 0):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device is 'auto', 'cpu' or 'cuda', not {device!r}")
        if build not in ("auto", "fp32", "fp16"):
            raise ValueError(f"build is 'auto', 'fp32' or 'fp16', not {build!r}")
        ort = _onnxruntime(gpu=device != "cpu")
        auto = device == "auto"
        if auto:
            device = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        try:
            self._start(ort, weights, device, build, threads)
        except _NoGPU:
            if not auto or build == "fp16":
                raise
            self._start(ort, weights, "cpu", build, threads)

    def _start(self, ort, weights, device: str, build: str, threads: int) -> None:
        if build == "auto":
            build = "fp16" if device == "cuda" else "fp32"
        if build == "fp16" and device == "cpu":
            raise ValueError("the fp16 build runs on a GPU; use build='fp32' on a CPU")
        f = get_files(OCR_FILES[build], weights)
        det, tb, th, sb, sh, tl, sl = (f[k] for k in OCR_FILES[build])
        if device == "cuda":
            half = build == "fp16"
            self._det = _GpuDetector(ort, det)
            tiny, small = _GpuRecogniser(ort, tb, th, DIM["tiny"], half), _GpuRecogniser(ort, sb, sh, DIM["small"], half)
        else:
            self._det = _CpuDetector(ort, det, threads)
            tiny, small = _CpuRecogniser(ort, tb, th, DIM["tiny"], threads), _CpuRecogniser(ort, sb, sh, DIM["small"], threads)
        self._tiny = _Recogniser(tiny, tl, STRIPS["tiny"], FILL["tiny"])
        self._small = _Recogniser(small, sl, STRIPS["small"], FILL["small"])
        self._canvas = {c: np.full((1, c[0], c[1], 3), 255, np.uint8) for c in CANVASES}
        self.device, self.build = device, build

    def warm(self) -> "TextReader":
        """Runs every shape once: on a GPU this records all the CUDA graphs now instead of on first use, the largest first."""
        for c in CANVASES[::-1]:
            self._det(self._canvas[c])
        self._small.warm()
        self._tiny.warm()
        return self

    def detect(self, image: Image) -> list[np.ndarray]:
        """The lines' boxes: 4 x 2 corners each, in pixels of the picture."""
        im = load_image(image)
        h, w = im.shape[:2]
        r = min(ENLARGE, LONG / max(h, w))
        hh, ww = max(1, int(round(h * r))), max(1, int(round(w * r)))
        c = next(q for q in CANVASES if q[0] >= hh and q[1] >= ww)
        buf = self._canvas[c]
        buf[0].fill(255)
        buf[0, :hh, :ww] = im if (hh, ww) == (h, w) else cv2.resize(im, (ww, hh), interpolation=cv2.INTER_LINEAR)
        return boxes_of(self._det(buf)[0, :hh, :ww], (h, w))

    def recognise(self, strips: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Strips of text (BGR, any size, one line each) -> [(text, score)]."""
        out = self._tiny(strips)
        again = [i for i, (_, s) in enumerate(out) if s < SURE]
        if again:
            for i, r in zip(again, self._small([strips[i] for i in again])):
                out[i] = r
        return out

    def read(self, image: Image) -> list[tuple[str, tuple[float, float, float, float], float]]:
        """One picture -> its lines: [(text, (x0, y0, x1, y1), score)]."""
        im = load_image(image)
        b = self.detect(im)
        out = []
        if b:
            for q, (txt, sc) in zip(rects_of(b).tolist(), self.recognise(crops(im, b))):
                if sc >= LEAST and txt.strip():
                    out.append((txt, tuple(q), sc))
        return out
