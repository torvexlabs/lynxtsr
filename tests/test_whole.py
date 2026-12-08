"""LynxTSR + LynxOCR: whole tables. The output tests need nothing; the reading tests need the model files: set LYNXTSR_WEIGHTS to their folder."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from lynxtsr import Table, TableReader, TextReader, WholeTableReader
from lynxtsr.cli import main

PICTURE = Path(__file__).resolve().parents[1] / "examples" / "table.png"
needs_weights = pytest.mark.skipif(not os.environ.get("LYNXTSR_WEIGHTS"), reason="LYNXTSR_WEIGHTS is not set")


# ---- output, no model needed -----------------------------------------------------------------------------------------------------
def test_markdown_repeats_a_merged_cell_and_escapes_bars():
    t = Table(np.array([[0, 1], [0, 0]]), [0.0, 10.0, 20.0], [0.0, 10.0, 20.0])
    t.text = {(0, 0): "a|b", (1, 0): "x", (1, 1): "y\nz"}
    assert t.to_markdown() == "| a\\|b | a\\|b |\n|---|---|\n| x | y z |"
    assert t.to_html() == '<table><tr><td colspan="2">a|b</td></tr><tr><td>x</td><td>y\nz</td></tr></table>'
    d = t.to_dict()
    assert [c["text"] for c in d["cells"]] == ["a|b", "x", "y\nz"] and "lines" not in d


def test_a_structure_alone_has_no_text():
    t = Table(np.zeros((1, 1), np.int64), [0.0, 5.0], [0.0, 5.0])
    assert "text" not in t.to_dict()["cells"][0] and "lines" not in t.to_dict()
    assert t.to_markdown() == "|  |\n|---|"
    assert t.to_html() == "<table><tr><td></td></tr></table>"
    assert t.to_html({(0, 0): "given"}) == "<table><tr><td>given</td></tr></table>"


# ---- reading ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def whole():
    if not os.environ.get("LYNXTSR_WEIGHTS"):
        pytest.skip("LYNXTSR_WEIGHTS is not set")
    r = WholeTableReader(device="cpu")
    yield r
    r.close()


@needs_weights
def test_the_example_table_with_its_text(whole):
    t = whole.read(PICTURE)
    assert t.otsl == TableReader(device="cpu").read(PICTURE).otsl          # the structure is LynxTSR's own
    assert t.text[(0, 0)] == "Part" and t.text[(0, 1)] == "2025" and t.text[(0, 3)] == "2026"
    assert [t.text[(2, c)] for c in range(5)] == ["Brake pad", "120", "4,200", "134", "4,690"]
    assert [t.text[(6, c)] for c in range(5)] == ["Total", "1,034", "11,530", "1,095", "12,448"]
    md = t.to_markdown().splitlines()
    assert md[0] == "| Part | 2025 | 2025 | 2026 | 2026 |" and md[2] == "| Part | Units | Cost | Units | Cost |"
    d = t.to_dict()
    assert d["cells"][0]["text"] == "Part" and len(d["lines"]) == len(t.lines) > 30


@needs_weights
def test_odd_pictures_do_not_crash(whole):
    for im in (np.full((1, 1, 3), 255, np.uint8), np.zeros((20, 2000, 3), np.uint8), np.full((2000, 20), 255, np.uint8)):
        t = whole.read(im)
        assert t.n_rows >= 1 and t.n_cols >= 1 and t.text is not None


@needs_weights
def test_the_text_reader_alone():
    words = {s for s, _, _ in TextReader(device="cpu").read(PICTURE)}
    assert {"Brake pad", "4,200", "Total", "12,448"} <= words


@needs_weights
def test_command_line_on_a_folder(tmp_path, capsys):
    pics = tmp_path / "pics"
    pics.mkdir()
    for name in ("a.png", "b.PNG"):
        shutil.copy(PICTURE, pics / name)
    (pics / "notes.txt").write_text("not a picture")
    out = tmp_path / "out"
    assert main([str(pics), "--device", "cpu", "--format", "markdown", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a.md", "b.md"]
    assert "| Brake pad | 120 |" in (out / "a.md").read_text(encoding="utf-8")
    assert main([str(PICTURE), "--device", "cpu", "--structure", "--format", "markdown"]) == 0
    assert "Brake" not in capsys.readouterr().out
    assert main([str(tmp_path / "empty_folder_that_is_missing.png"), "--device", "cpu"]) == 1


def test_a_wrong_text_file_is_refused(tmp_path):
    for name in ("ocr_det_fp32.onnx", "ocr_tiny_body_fp32.onnx", "ocr_tiny_head_fp32.onnx", "ocr_small_body_fp32.onnx",
                 "ocr_small_head_fp32.onnx", "ocr_tiny_letters.txt", "ocr_small_letters.txt"):
        (tmp_path / name).write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="SHA-256"):
        TextReader(weights=tmp_path, device="cpu")
