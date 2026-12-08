"""LynxOCR: the text of a table picture, PP-OCRv6 (PaddlePaddle) on fixed shapes. It uses LynxTSR's grid; LynxTSR never uses it."""
from .engine import TextReader

__all__ = ["TextReader"]
