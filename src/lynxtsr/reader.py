"""The reader: a picture of one table in, its structure out."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence, Union

import cv2
import numpy as np

from . import glue
from .table import Table
from .weights import get_weights

Image = Union[str, os.PathLike, np.ndarray, "PIL.Image.Image"]  # noqa: F821
GRAPH_SIZES = (1, 8, 16)  # the optimised build keeps one CUDA graph per batch size


def load_image(image: Image) -> np.ndarray:
    """A picture as BGR uint8: a path, a PIL image, or an array as OpenCV reads it (BGR or grey)."""
    if isinstance(image, (str, os.PathLike)):
        data = np.fromfile(os.fspath(image), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
        if im is None:
            raise ValueError(f"not a picture: {os.fspath(image)}")
        return im
    if not isinstance(image, np.ndarray):  # a PIL image
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    if image.dtype != np.uint8:
        raise ValueError(f"an array must be uint8, not {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return np.ascontiguousarray(image)
    raise ValueError(f"an array must be H x W, H x W x 3 or H x W x 4, not {image.shape}")


class TableReader:
    """Reads the structure of table pictures.

        reader = TableReader()
        table = reader.read("table.png")
        table.to_html()

    weights  the folder with the ONNX files; by default they come from Hugging Face (or the LYNXTSR_WEIGHTS folder)
    device   "cpu", "cuda" or "auto" (the GPU when ONNX Runtime can start it, the CPU otherwise)
    build    "fp32" = the files as released; "fp16" = the optimised build, GPU only, the same scores, faster and lighter;
             "auto" = fp16 on a GPU, fp32 on a CPU
    threads  ONNX Runtime's CPU threads; 0 = its own choice

    A reader keeps its buffers between calls: use one reader per thread.
    """

    def __init__(self, weights: str | os.PathLike | None = None, device: str = "auto", build: str = "auto", threads: int = 0):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device is 'auto', 'cpu' or 'cuda', not {device!r}")
        if build not in ("auto", "fp32", "fp16"):
            raise ValueError(f"build is 'auto', 'fp32' or 'fp16', not {build!r}")
        ort = _onnxruntime(gpu=device != "cpu")
        if device == "auto":
            device = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
            auto = True
        else:
            auto = False
        try:
            self._start(ort, weights, device, build, threads)
        except _NoGPU:
            if not auto:
                raise
            if build == "fp16":
                raise
            self._start(ort, weights, "cpu", build, threads)

    def _start(self, ort, weights, device: str, build: str, threads: int) -> None:
        if build == "auto":
            build = "fp16" if device == "cuda" else "fp32"
        if build == "fp16" and device == "cpu":
            raise ValueError("the fp16 build runs on a GPU; use build='fp32' on a CPU")
        splitter, merger = get_weights(build, weights)
        cls = _CudaGraph if build == "fp16" else _Plain
        self._net = cls(ort, str(splitter), str(merger), device, threads)
        self._beside = ThreadPoolExecutor(1, thread_name_prefix="lynxtsr")  # the picture's own part, beside the splitter
        self.device, self.build = device, build

    def read(self, image: Image) -> Table:
        """One picture -> its structure. `seconds` on the result times the canvas, the networks and the printer."""
        return self._run([load_image(image)])[0]

    def read_many(self, images: Iterable[Image], batch: int | None = None) -> list[Table]:
        """Many pictures -> their structures, in order. `batch` is 8 for the optimised build and 16 for fp32 by default."""
        batch = batch or (8 if self.build == "fp16" else 16)
        if self.build == "fp16":
            batch = min(batch, GRAPH_SIZES[-1])
        out: list[Table] = []
        part: list[np.ndarray] = []
        for image in images:
            part.append(load_image(image))
            if len(part) == batch:
                out.extend(self._run(part))
                part = []
        if part:
            out.extend(self._run(part))
        return out

    def _run(self, ims: Sequence[np.ndarray]) -> list[Table]:
        t0 = time.perf_counter()
        canvas = self._net.canvases(len(ims))
        covered = [glue.canvas_into(im, canvas[i]) for i, im in enumerate(ims)]
        beside = self._beside.submit(lambda: [glue.text_map(canvas[i], im.shape[:2]) for i, im in enumerate(ims)])
        rows, cols, counts, feats = self._net.split(canvas, len(ims))
        text = beside.result()
        out = []
        for i, (im, (down, across)) in enumerate(zip(ims, covered)):
            out.append(self._one(im.shape[:2], text[i], down, across, rows[i], cols[i], counts[i], feats, i))
        dt = (time.perf_counter() - t0) / len(ims)
        for t in out:
            t.seconds = dt
        return out

    def _one(self, size, text, down, across, row_scores, col_scores, count, feats, i) -> Table:
        h, w = size
        r = glue.CANVAS / max(h, w)
        scores = row_scores.copy()
        scores[down:] = -1e9
        rc = glue.row_cuts(scores)
        cc = glue.column_cuts(col_scores, across, count.argmax(), text)
        ye = [0.0] + [(q + 0.5) * glue.BAND for q in rc] + [h * r]
        xe = [0.0] + [(q + 0.5) * glue.BAND for q in cc] + [w * r]
        nr, nc = len(ye) - 1, len(xe) - 1
        if nr * nc > glue.MAX_CELLS:
            grid, kr, kc, merged = np.zeros((nr, nc), np.int64), list(range(nr)), list(range(nc)), False
        else:
            lg, row = self._net.merge(feats, i, glue.cell_boxes(xe, ye))
            grid, kr, kc = glue.printer(lg, row)
            merged = True
        return Table(
            grid,
            [ye[k] / r for k in kr] + [ye[-1] / r],
            [xe[k] / r for k in kc] + [xe[-1] / r],
            merged,
        )


# ---- the two networks ------------------------------------------------------------------------------------------------
class _NoGPU(RuntimeError):
    pass


def _onnxruntime(gpu: bool):
    """ONNX Runtime. Its GPU backend needs NVIDIA's CUDA and cuDNN libraries of the CUDA version it was built for (12 or 13) in
    the process. `lynxtsr[gpu]` installs them as pip packages (onnxruntime-gpu[cuda,cudnn]); a PyTorch built for the same CUDA
    version carries them too. They are loaded here, before the first session is made."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError("install ONNX Runtime: pip install 'lynxtsr[cpu]' (or 'lynxtsr[gpu]')") from e
    if gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            import torch

            loaded = bool(torch.version.cuda) and torch.version.cuda.split(".")[0] == _cuda_major()
        except Exception:
            loaded = False
        if not loaded:                                    # no PyTorch, or one for another CUDA: NVIDIA's pip packages
            try:
                ort.preload_dlls()
            except Exception:
                pass
    return ort


def _cuda_major() -> str:
    """The CUDA major version the installed onnxruntime-gpu was built for ("12", "13"), or "" when it does not say."""
    try:
        from onnxruntime.capi import build_and_package_info as info

        return str(getattr(info, "cuda_version", "") or "").split(".")[0]
    except Exception:
        return ""


def _no_gpu() -> _NoGPU:
    v = _cuda_major() or "12 or 13"
    return _NoGPU(f"ONNX Runtime did not start its GPU backend: NVIDIA's CUDA {v} and cuDNN 9 libraries were not found. "
                  f"pip install \"lynxtsr[gpu]\" installs them; the NVIDIA driver must support CUDA {v}.")


def _session(ort, path: str, device: str, threads: int = 0, cuda_options: dict | None = None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        providers.insert(0, ("CUDAExecutionProvider", cuda_options) if cuda_options else "CUDAExecutionProvider")
    s = ort.InferenceSession(path, so, providers=providers)
    if device == "cuda" and s.get_providers()[0] != "CUDAExecutionProvider":
        raise _no_gpu()
    return s


class _Plain:
    """The released FP32 files, on a CPU or a GPU."""

    def __init__(self, ort, splitter: str, merger: str, device: str, threads: int):
        self.es = _session(ort, splitter, device, threads)
        self.hd = _session(ort, merger, device, threads)
        self._one = np.zeros((1, 488, 488, 3), np.uint8)

    def canvases(self, n: int) -> np.ndarray:
        return self._one if n == 1 else np.zeros((n, 488, 488, 3), np.uint8)

    def split(self, canvas: np.ndarray, n: int):
        rows, cols, counts, f0, f1 = self.es.run(None, {"canvas": canvas})
        return rows, cols, counts, (f0, f1)

    def merge(self, feats, i: int, boxes: np.ndarray):
        f0, f1 = feats
        return self.hd.run(None, {"f0": f0[i:i + 1], "f1": f1[i:i + 1], "boxes": boxes})


class _CudaGraph:
    """The optimised build: the FP16 backbone + splitter, its features kept in fixed GPU buffers where the merger reads each
    table's slice in place, and one recorded CUDA graph per batch size, made on first use. A short batch is padded with blank
    canvases to the next size and the padding's outputs are dropped."""

    def __init__(self, ort, splitter: str, merger: str, device: str, threads: int):
        self.ort, self.path = ort, splitter
        probe = _session(ort, splitter, device)
        outs = probe.run(None, {probe.get_inputs()[0].name: np.zeros((1, 488, 488, 3), np.uint8)})
        self.per = [(list(a.shape[1:]), a.dtype.type) for a in outs]
        del probe
        self.bytes_per = [int(np.prod(s)) * np.dtype(t).itemsize for s, t in self.per]
        self.hd = _session(ort, merger, device)
        self.hd_out = [o.name for o in self.hd.get_outputs()]
        self.f_shape = [[1] + self.per[3][0], [1] + self.per[4][0]]
        self.f_type = [self.per[3][1], self.per[4][1]]
        self.graphs: dict = {}
        self.buffers: dict[int, np.ndarray] = {}

    def _size(self, n: int) -> int:
        return next((s for s in GRAPH_SIZES if s >= n), n)

    def canvases(self, n: int) -> np.ndarray:
        b = self._size(n)
        if b not in self.buffers:
            self.buffers[b] = np.zeros((b, 488, 488, 3), np.uint8)
        buf = self.buffers[b]
        buf[n:].fill(0)
        return buf

    def _graph(self, b: int):
        if b not in self.graphs:
            s = _session(self.ort, self.path, "cuda", cuda_options={"enable_cuda_graph": "1"})
            x = self.ort.OrtValue.ortvalue_from_numpy(np.zeros((b, 488, 488, 3), np.uint8), "cuda", 0)
            outs = [self.ort.OrtValue.ortvalue_from_shape_and_type([b] + sh, t, "cuda", 0) for sh, t in self.per]
            iob = s.io_binding()
            iob.bind_ortvalue_input(s.get_inputs()[0].name, x)
            for o, ov in zip(s.get_outputs(), outs):
                iob.bind_ortvalue_output(o.name, ov)
            self.graphs[b] = (s, x, outs, iob)
        return self.graphs[b]

    def split(self, canvas: np.ndarray, n: int):
        s, x, outs, iob = self._graph(len(canvas))
        x.update_inplace(canvas)
        s.run_with_iobinding(iob)
        return outs[0].numpy(), outs[1].numpy(), outs[2].numpy(), (outs[3], outs[4])

    def merge(self, feats, i: int, boxes: np.ndarray):
        b = self.hd.io_binding()
        for name, v, k in (("f0", feats[0], 3), ("f1", feats[1], 4)):
            b.bind_input(name, "cuda", 0, self.f_type[k - 3], self.f_shape[k - 3], v.data_ptr() + i * self.bytes_per[k])
        b.bind_cpu_input("boxes", boxes)
        for name in self.hd_out:
            b.bind_output(name, "cpu")
        self.hd.run_with_iobinding(b)
        return b.copy_outputs_to_cpu()
