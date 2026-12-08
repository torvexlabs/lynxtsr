"""Docling's plugin hook: the `docling` entry point names this module, and Docling calls table_structure_engines()."""


def table_structure_engines():
    from docling_lynxtsr.model import LynxTSRModel

    return {"table_structure_engines": [LynxTSRModel]}
