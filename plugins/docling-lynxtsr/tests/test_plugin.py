"""docling-lynxtsr inside Docling: a whole page through Docling's own pipeline, with LynxTSR in the table slot.

Docling's layout model finds the table on the page, LynxTSR reads its rows, columns and merged cells, and the PDF's own words fill
the cells. The page is Docling's own test page with a table, tests/data/pdf/sources/2305.03393v1-pg9.pdf in Docling's repository
(page 9 of the OTSL paper); CI fetches it at a pinned commit and names it in DOCLING_TEST_PDF. LYNXTSR_WEIGHTS names the folder
with LynxTSR's model files.
"""
import os

import pytest

PDF = os.environ.get("DOCLING_TEST_PDF", "")
pytestmark = pytest.mark.skipif(not (PDF and os.environ.get("LYNXTSR_WEIGHTS")),
                                reason="DOCLING_TEST_PDF or LYNXTSR_WEIGHTS is not set")


def converter(weights):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    from docling_lynxtsr import LynxTSROptions

    options = PdfPipelineOptions()
    options.do_ocr = False                               # a born-digital page: Docling places the PDF's own words
    options.allow_external_plugins = True                # Docling asks for this before it loads a plugin
    options.table_structure_options = LynxTSROptions(device="cpu", weights=str(weights))
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


@pytest.fixture(scope="module")
def table():
    tables = converter(os.environ["LYNXTSR_WEIGHTS"]).convert(PDF).document.tables
    assert len(tables) == 1, f"{len(tables)} tables found on the page"
    return tables[0]


def test_the_table_on_a_whole_page(table):
    # Table 1 of the page: a header of two rows ("TEDs" over simple / complex / all, the other header cells spanning both rows),
    # then four model sizes in two rows each, OTSL above HTML, the layer counts spanning both: 10 rows, 8 columns, 14 merged cells
    rows = [[c.text for c in row] for row in table.data.grid]
    assert (table.data.num_rows, table.data.num_cols) == (10, 8)
    merged = sorted((c.start_row_offset_idx, c.start_col_offset_idx, c.row_span, c.col_span)
                    for c in table.data.table_cells if c.row_span > 1 or c.col_span > 1)
    header = [(0, 0, 2, 1), (0, 1, 2, 1), (0, 2, 2, 1), (0, 3, 1, 3), (0, 6, 2, 1), (0, 7, 2, 1)]
    assert merged == sorted(header + [(r, c, 2, 1) for r in (2, 4, 6, 8) for c in (0, 1)])
    assert rows[0] == ["# enc-layers", "# dec-layers", "Language", "TEDs", "TEDs", "TEDs", "mAP (0.75)", "Inference time (secs)"]
    assert rows[1][3:6] == ["simple", "complex", "all"]
    assert [r[2] for r in rows[2:]] == ["OTSL", "HTML"] * 4
    assert [r[:2] for r in rows[2::2]] == [["6", "6"], ["4", "4"], ["2", "4"], ["4", "2"]]
    assert rows[2][3:] == ["0.965", "0.934", "0.955", "0.88", "2.73"] and rows[9][3:] == ["0.944", "0.903", "0.931", "0.824", "2"]


def test_the_table_step_is_lynxtsr(tmp_path):
    # the control: LynxTSR's files replaced by wrong ones, and the same conversion must fail on LynxTSR's own file check
    for f in ("eyes_splitter.onnx", "head.onnx"):
        (tmp_path / f).write_bytes(b"not a model")
    with pytest.raises(Exception, match="SHA-256"):
        converter(tmp_path).convert(PDF)
