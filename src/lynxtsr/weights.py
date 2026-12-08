"""The model's files: found locally or fetched once from Hugging Face, and always checked by SHA-256."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

REPO_ID = "torvexlabs/lynxtsr"
ENV = "LYNXTSR_WEIGHTS"

# LynxTSR, the structure
FP32 = "eyes_splitter.onnx"          # backbone + splitter
FP16 = "eyes_splitter_fp16.onnx"     # the same in half precision, for a GPU
HEAD = "head.onnx"                   # the merger, used by both builds
FILES = {"fp32": (FP32, HEAD), "fp16": (FP16, HEAD)}

# LynxOCR, the text: PP-OCRv6 (PaddlePaddle) - the small detector, the tiny and the small recogniser (body + head), their letters
OCR_FILES = {
    b: (f"ocr_det_{b}.onnx", f"ocr_tiny_body_{b}.onnx", f"ocr_tiny_head_{b}.onnx", f"ocr_small_body_{b}.onnx", f"ocr_small_head_{b}.onnx",
        "ocr_tiny_letters.txt", "ocr_small_letters.txt")
    for b in ("fp32", "fp16")
}

SHA256 = {
    FP32: "49fce9ac7aed286352c6590e5e3fd954039b309ada764f92d6a0c49566402198",
    FP16: "668854607f6fa4b945b2b589ddde22696d2d3130858eababcd599a91484046b2",
    HEAD: "f1e88cd6255c7083ce0a49fbd0210949686a0be921984e21e5507d9b114103bb",
    "ocr_det_fp16.onnx": "1ea19791ce24c5a54b08f0fbc36e1cfc8dc3f79ed1a84f48d5da3390ef3dfc00",
    "ocr_det_fp32.onnx": "5004390879d3d761c7187d2112256b9923f79bdfd7cf52a6192d253099e69f99",
    "ocr_small_body_fp16.onnx": "4b2f814fe4ba6a4a5d36091f2e562c15c7dd91385a330882d968321ddbd2f82c",
    "ocr_small_body_fp32.onnx": "639c504b7bd91004a0ffeb4b823c8955f9e5ef62f966d8ef0f2d816ae2a9ac62",
    "ocr_small_head_fp16.onnx": "0463179633a5f9748d950c7ddd86afbe9910447b0eea1f57ede9b92b79e21f76",
    "ocr_small_head_fp32.onnx": "94cb7ff2d76680c0fa13f0c2b08f41addfd3760162905ccdbd65c596ebbb6363",
    "ocr_small_letters.txt": "f7aa897ca828a4c7c9e2739c30f9161a33306d532f020bcdb91dcfb664a5507e",
    "ocr_tiny_body_fp16.onnx": "a349ddc247ea04a1edd782d89a55762630f2d42986d645be65a7e20c21bd1559",
    "ocr_tiny_body_fp32.onnx": "4098651fb150d629072efd67182afa0f85ebbcf85fd9b78c30c471921481c10f",
    "ocr_tiny_head_fp16.onnx": "dcc90ef3e1f60ca67e9dccbfd3054e3697222011f5458afd0a4d4a33f0799a56",
    "ocr_tiny_head_fp32.onnx": "f75e4e88979d7066fce6f6adda641d503f6cf466b581d09426d7272d0c7867cd",
    "ocr_tiny_letters.txt": "34d139222b6e8d84830f57476e39f01e76be3baffde3e9df75a079e251140598",
}


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_files(names: Iterable[str], folder: str | os.PathLike | None = None) -> dict[str, Path]:
    """{name: path} of released files.

    folder  where the files are; by default the LYNXTSR_WEIGHTS environment variable, and without it they are downloaded
            from Hugging Face into its cache
    A file whose SHA-256 is not the released one stops the program."""
    folder = folder or os.environ.get(ENV)
    out = {}
    for name in names:
        if folder:
            path = Path(folder) / name
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing; the files are at https://huggingface.co/{REPO_ID}")
        else:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(REPO_ID, name))
        got = sha256(path)
        if got != SHA256[name]:
            raise RuntimeError(f"{path} is not the released file: SHA-256 {got}, expected {SHA256[name]}")
        out[name] = path
    return out


def get_weights(build: str = "fp32", folder: str | os.PathLike | None = None) -> tuple[Path, Path]:
    """LynxTSR's two ONNX files of a build, (backbone + splitter, merger); `folder` as for get_files."""
    if build not in FILES:
        raise ValueError(f"build is 'fp32' or 'fp16', not {build!r}")
    f = get_files(FILES[build], folder)
    return f[FILES[build][0]], f[FILES[build][1]]
