"""LynxTSR in Docling's table-structure slot.

The steps are Docling's own table stage with LynxTSR where TableFormer is called: the same table boxes (the layout's clusters
labelled table or document index), the same page image at 144 dpi, the same crop rule and the same text tokens (the page's words
and the OCR lines Docling kept). Each token goes to the cell that holds its centre.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Optional

import numpy as np
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page, Table, TableStructurePrediction
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import BaseTableStructureOptions
from docling.models.base_table_model import BaseTableStructureModel
from docling.utils.profiling import TimeRecorder
from docling.utils.text_normalization import normalize_extracted_text
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, TableCell
from docling_core.types.doc.page import TextCellUnit
from pydantic import Field

from lynxtsr import TableReader

try:
    from docling.models.stages.table_structure.table_structure_model import _words_and_ocr_cells
except ImportError:  # another Docling version: the page's words alone

    def _words_and_ocr_cells(word_cells, cluster_cells):
        return list(word_cells)


_log = logging.getLogger(__name__)
_OTSL = {0: "fcel", 1: "lcel", 2: "ucel", 3: "xcel"}
_SCALE = 2.0  # page images at 144 dpi, as Docling's own table stage


class LynxTSROptions(BaseTableStructureOptions):
    """Options of the LynxTSR table model."""

    kind: ClassVar[str] = "lynxtsr"
    weights: Annotated[
        Optional[str], Field(description="Folder with the ONNX files; by default they are fetched from Hugging Face.")
    ] = None
    device: Annotated[Literal["auto", "cpu", "cuda"], Field(description="'auto' follows Docling's accelerator.")] = "auto"
    build: Annotated[
        Literal["fp32", "fp16", "auto"], Field(description="'fp16' is the optimised build, GPU only.")
    ] = "fp32"
    threads: Annotated[int, Field(description="ONNX Runtime threads on a CPU; 0 follows Docling's num_threads.")] = 0


class LynxTSRModel(BaseTableStructureModel):
    """LynxTSR in place of TableFormer."""

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: LynxTSROptions,
        accelerator_options: AcceleratorOptions,
        enable_remote_services: Literal[False] = False,
    ):
        self.enabled = enabled
        self.options = options
        if not self.enabled:
            return
        device = options.device
        if device == "auto":
            from docling.utils.accelerator_utils import decide_device

            device = "cuda" if decide_device(accelerator_options.device).startswith("cuda") else "cpu"
        threads = options.threads or accelerator_options.num_threads
        self.reader = TableReader(options.weights, device, options.build, threads)
        _log.info("LynxTSR: %s build on %s", self.reader.build, self.reader.device)

    @classmethod
    def get_options_type(cls) -> type[LynxTSROptions]:
        return LynxTSROptions

    def predict_tables(self, conv_res: ConversionResult, pages: Sequence[Page]) -> Sequence[TableStructurePrediction]:
        predictions: list[TableStructurePrediction] = []
        for page in pages:
            assert page._backend is not None
            if not page._backend.is_valid():
                existing = page.predictions.tablestructure or TableStructurePrediction()
                page.predictions.tablestructure = existing
                predictions.append(existing)
                continue
            with TimeRecorder(conv_res, "table_structure"):
                predictions.append(self._predict_page(page))
        return predictions

    def _predict_page(self, page: Page) -> TableStructurePrediction:
        assert page.predictions.layout is not None
        assert page.size is not None
        prediction = TableStructurePrediction()
        page.predictions.tablestructure = prediction
        labels = (DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX)
        clusters = [c for c in page.predictions.layout.clusters if c.label in labels]
        if not clusters:
            return prediction
        image = np.asarray(page.get_image(scale=_SCALE).convert("RGB"))[:, :, ::-1]  # BGR
        for cluster in clusters:
            box = cluster.bbox
            x0, y0 = max(int(round(box.l) * _SCALE), 0), max(int(round(box.t) * _SCALE), 0)
            x1, y1 = min(int(round(box.r) * _SCALE), image.shape[1]), min(int(round(box.b) * _SCALE), image.shape[0])
            n_rows, n_cols, cells, otsl = 0, 0, [], []
            if x1 - x0 > 1 and y1 - y0 > 1:
                t = self.reader.read(np.ascontiguousarray(image[y0:y1, x0:x1]))
                n_rows, n_cols = t.n_rows, t.n_cols
                cells = self._cells(t, x0, y0, self._tokens(page, cluster), page.size.height)
                otsl = [k for row in t.grid for k in [*(_OTSL[int(v)] for v in row), "nl"]]
            prediction.table_map[cluster.id] = Table(
                otsl_seq=otsl,
                table_cells=cells,
                num_rows=n_rows,
                num_cols=n_cols,
                id=cluster.id,
                page_no=page.page_no,
                cluster=cluster,
                label=cluster.label,
            )
        return prediction

    @staticmethod
    def _tokens(page: Page, cluster) -> list:
        tokens = cluster.cells
        if page.parsed_page is not None:
            words = page.parsed_page.get_cells_in_bbox(cell_unit=TextCellUnit.WORD, bbox=cluster.bbox)
            tokens = _words_and_ocr_cells(words, cluster.cells) or cluster.cells
        return [c for c in tokens if c.text.strip()]

    @staticmethod
    def _cells(t, x0: int, y0: int, tokens: list, page_height: float) -> list[TableCell]:
        """The table's cells in page coordinates (top-left origin, points), with their words."""
        words = []
        for c in tokens:
            b = c.rect.to_bounding_box()
            if b.coord_origin != CoordOrigin.TOPLEFT:
                b = b.to_top_left_origin(page_height=page_height)
            words.append((c.text, (b.l * _SCALE - x0, b.t * _SCALE - y0, b.r * _SCALE - x0, b.b * _SCALE - y0)))
        text = t.assign(words)
        out = []
        for k in t.cells:
            left, top, right, bottom = k.box
            out.append(
                TableCell(
                    bbox=BoundingBox(
                        l=(x0 + left) / _SCALE,
                        t=(y0 + top) / _SCALE,
                        r=(x0 + right) / _SCALE,
                        b=(y0 + bottom) / _SCALE,
                        coord_origin=CoordOrigin.TOPLEFT,
                    ),
                    row_span=k.row_span,
                    col_span=k.col_span,
                    start_row_offset_idx=k.row,
                    end_row_offset_idx=k.row + k.row_span,
                    start_col_offset_idx=k.col,
                    end_col_offset_idx=k.col + k.col_span,
                    text=normalize_extracted_text(text.get((k.row, k.col), "")),
                    column_header=False,
                    row_header=False,
                    row_section=False,
                )
            )
        return out
