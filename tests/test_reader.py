"""The model itself. Needs the ONNX files: set LYNXTSR_WEIGHTS to their folder."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from lynxtsr import TableReader
from lynxtsr.cli import main

PICTURE = Path(__file__).resolve().parents[1] / "examples" / "table.png"
pytestmark = pytest.mark.skipif(not os.environ.get("LYNXTSR_WEIGHTS"), reason="LYNXTSR_WEIGHTS is not set")


@pytest.fixture(scope="module")
def reader():
    return TableReader(device="cpu")


def test_the_example_table(reader):
    t = reader.read(PICTURE)
    assert (t.n_rows, t.n_cols) == (7, 5) and t.merged
    k = {(c.row, c.col): (c.row_span, c.col_span) for c in t.cells}
    assert k[(0, 0)] == (2, 1) and k[(0, 1)] == (1, 2) and k[(0, 3)] == (1, 2)


def test_every_way_to_give_a_picture_reads_the_same(reader):
    from PIL import Image

    want = reader.read(PICTURE).otsl
    assert reader.read(str(PICTURE)).otsl == want
    assert reader.read(cv2.imread(str(PICTURE))).otsl == want
    assert reader.read(Image.open(PICTURE)).otsl == want
    assert [t.otsl for t in reader.read_many([PICTURE] * 3, batch=2)] == [want] * 3


def test_odd_pictures_do_not_crash(reader):
    for im in (np.full((1, 1, 3), 255, np.uint8), np.zeros((20, 2000, 3), np.uint8), np.full((2000, 20), 255, np.uint8)):
        t = reader.read(im)
        assert t.n_rows >= 1 and t.n_cols >= 1 and len(t.row_edges) == t.n_rows + 1


def test_a_wrong_file_is_refused(tmp_path):
    for f in ("eyes_splitter.onnx", "head.onnx"):
        (tmp_path / f).write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="SHA-256"):
        TableReader(weights=tmp_path, device="cpu")


def test_command_line(tmp_path, capsys):
    assert main([str(PICTURE), "--device", "cpu", "--format", "otsl"]) == 0
    assert capsys.readouterr().out.startswith("<fcel>")
    assert main([str(PICTURE), "--device", "cpu", "--format", "json", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "table.json").exists()
    assert main([str(tmp_path / "missing.png"), "--device", "cpu"]) == 1
