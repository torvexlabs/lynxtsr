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

Against Docling's own table model, TableFormer:

| | TableFormer | LynxTSR |
|---|---|---|
| DP-Bench, full pages through Docling, TEDS-S / TEDS | 93.88 / 92.48 | **94.46 / 93.71** |
| Docling's table step, GPU / CPU, ms per table | 387 / 1,630 | **67 / 174** |
| DP-Bench, table F1 | **0.92** | 0.90 |

Measured with Docling 2.150 and the FP32 files. The table step renders the page and places its words; it is timed by Docling itself.

Apache License 2.0.
