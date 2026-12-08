# docling-lynxtsr

[LynxTSR](https://github.com/torvexlabs/lynxtsr) as the table model of [Docling](https://github.com/docling-project/docling). The
layout, the OCR and the text are Docling's; only the table model changes.

```
pip install "docling-lynxtsr[cpu]"     # or [gpu]
```

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_lynxtsr import LynxTSROptions

options = PdfPipelineOptions()
options.allow_external_plugins = True            # Docling asks for this before it loads a plugin
options.table_structure_options = LynxTSROptions()

converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
print(converter.convert("report.pdf").document.export_to_markdown())
```

`LynxTSROptions(device="auto", build="fp32", threads=0, weights=None)`: `device="auto"` follows Docling's accelerator; `build="fp16"`
is the optimised build for a GPU; `weights` is a folder with the ONNX files, for a machine without a network.

Docling does the work around the table: it finds the tables on the page, reads the page in order and runs the OCR. The plugin
changes one part, the model that reads each table's grid; everything else in Docling stays the same. Docling with its own table
model, TableFormer, and with LynxTSR:

| Measurement | Docling + TableFormer | Docling + LynxTSR |
|---|---|---|
| Docling's 330 OmniDocBench tables, grid right (TEDS-S) | 91.68 | **97.07** |
| DP-Bench, 200 PDF pages, grid right (TEDS-S) | 93.88 | **94.46** |
| DP-Bench, grid and text right (TEDS) | 92.48 | **93.71** |
| DP-Bench, tables found (F1) | **0.98** | 0.96 |
| DP-Bench, the page's text outside the tables (NID) | 92.99 | 92.99 |
| Table step, laptop GPU | 0.39 s | **0.07 s** |
| Table step, laptop CPU | 1.63 s | **0.17 s** |

The 330 are the tables Docling's own evaluation tool reports on, read as cut-out pictures by both. DP-Bench is scored by its own
evaluation script, with Docling 2.156 and the FP32 files;
[`benchmark/dpbench.py`](https://github.com/torvexlabs/lynxtsr/blob/main/plugins/docling-lynxtsr/benchmark/dpbench.py) runs it.
The 330 tables and the table step, on DP-Bench's pages one at a time, were measured with Docling 2.150; the table step renders the page
and places its words, and is timed by Docling itself. Thanks to the Docling team for the plugin system that makes the swap one line.

Every push that touches the plugin, and every Monday, CI installs the newest Docling and reads a whole page with the plugin: Docling's
own test page with a table.

Apache License 2.0.
