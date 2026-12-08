"""LynxTSR: whole tables from pictures - rows, columns, merged cells and their text - on the machine you already have.

    from lynxtsr import WholeTableReader
    table = WholeTableReader().read("table.png")
    table.to_markdown()

WholeTableReader runs both parts: LynxTSR (the structure, TableReader, the paper's model) and LynxOCR (the text, TextReader,
PP-OCRv6 by PaddlePaddle).
"""
from .ocr import TextReader
from .reader import TableReader, load_image
from .table import Cell, Table
from .whole import WholeTableReader

__all__ = ["Cell", "Table", "TableReader", "TextReader", "WholeTableReader", "load_image"]
__version__ = "0.2.0"
