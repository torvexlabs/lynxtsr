<p align="center">
  <img src="https://raw.githubusercontent.com/torvexlabs/lynxtsr/main/examples/logo.png" width="120" alt="LynxTSR logo">
</p>

<h1 align="center">LynxTSR</h1>

<p align="center">
  <a href="https://pypi.org/project/lynxtsr/"><img src="https://img.shields.io/pypi/v/lynxtsr.svg" alt="PyPI"></a>
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python"></a>
  <a href="https://github.com/torvexlabs/lynxtsr/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.24990994"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24990994.svg" alt="DOI"></a>
  <a href="https://github.com/torvexlabs/lynxtsr/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/torvexlabs/lynxtsr/ci.yml?branch=main&label=tests" alt="Tests"></a>
  <a href="https://github.com/torvexlabs/lynxtsr/actions/workflows/score-gate.yml"><img src="https://img.shields.io/github/actions/workflow/status/torvexlabs/lynxtsr/score-gate.yml?branch=main&label=TEDS-S%20gate%20%E2%89%A5%2095" alt="TEDS-S gate"></a>
  <a href="https://github.com/torvexlabs/lynxtsr/actions/workflows/docling.yml"><img src="https://img.shields.io/github/actions/workflow/status/torvexlabs/lynxtsr/docling.yml?branch=main&label=Docling%20plugin" alt="Docling plugin"></a>
  <a href="https://huggingface.co/Torvexlabs/lynxtsr"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-Torvexlabs%2Flynxtsr-yellow.svg" alt="Model"></a>
  <a href="https://torvexlabs-lynxtsr.static.hf.space/"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-in%20your%20browser-yellow.svg" alt="Demo"></a>
  <a href="https://colab.research.google.com/github/torvexlabs/lynxtsr/blob/main/reproduce/reproduce.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

**LynxTSR turns a picture of a table into a real table: its rows, its columns, its merged cells and the text in every cell.** An
11.88M-parameter table structure recognition model finds the cells in one pass, and LynxOCR, in the same package, reads the text.
The result comes out as HTML, Markdown, JSON, CSV or Excel.

![The cells LynxTSR found and the text LynxOCR read, on three tables](https://raw.githubusercontent.com/torvexlabs/lynxtsr/main/examples/parsed.webp)

<sub>What `lynxtsr` read, drawn over a journal table (CC BY), a phone photo and an Urdu page (MUSTARD, MIT):
[sources](https://github.com/torvexlabs/lynxtsr/blob/main/examples/NOTICE.md).</sub>

- **Used in other projects.** [docTR](https://github.com/mindee/doctr) (Mindee),
  [RapidDoc](https://github.com/RapidAI/RapidDoc) (its default table model),
  [camelot](https://github.com/camelot-dev/camelot) (since 2.3) and [MinerU](https://github.com/opendatalab/MinerU) (since 4.5).
- **Holds up across benchmarks.** TEDS-S 94.05 on average over four public benchmarks and 90.39 on its worst; at their worst,
  the seven other open models we ran score 76.49 to 85.01.
- **Small and fast.** 11.88M parameters; 21.7 ms per table on a laptop GPU and 111 ms on its CPU, the fastest of the eight models.
  The FP16 build, the default on a GPU, takes 15.0 ms, or about 12 ms each in batches of 8.
- **Runs on your machine.** No server and nothing uploaded: a laptop's CPU or GPU, or a browser tab.
- **Trained on one laptop.** About 27 hours on an 8 GB RTX 3070 Ti, then exported and timed on the same machine.
- **Whole tables with LynxOCR.** 91.71 TEDS and 95.19 TEDS-S on OmniDocBench's 665 tables, 44 ms per table on a laptop GPU.
- **Works inside Docling.** A plugin puts LynxTSR in Docling's table step: Docling + LynxTSR scores 97.07 TEDS-S on Docling's
  330 OmniDocBench tables (Docling + TableFormer: 91.68).

## Install

```
pip install "lynxtsr[cpu]"      # a CPU
pip install "lynxtsr[gpu]"      # an NVIDIA GPU
```

With `[gpu]`, pip also installs NVIDIA's CUDA and cuDNN libraries for ONNX Runtime (1.6 GB), so no separate CUDA install is needed.
The NVIDIA driver must support the CUDA version of the onnxruntime-gpu that pip picks: CUDA 13 for the newest (Python 3.11 and up),
CUDA 12 on Python 3.10.

The model files (LynxTSR 48 MB and LynxOCR 36 MB for the FP32 build) come from [Hugging Face](https://huggingface.co/Torvexlabs/lynxtsr)
on first use and are checked by SHA-256. To stay offline, put the files in a folder and set `LYNXTSR_WEIGHTS` to it.

## Quick start

```python
from lynxtsr import WholeTableReader

reader = WholeTableReader()             # the GPU if there is one, the CPU otherwise
table = reader.read("table.png")        # a path, a PIL image or an OpenCV array: one upright table

table.to_markdown()                     # | Part | 2025 | 2025 | ...
table.to_html()                         # <table> ... rowspan, colspan, the text
table.to_dict()                         # cells with spans, boxes and text; the lines read, with their scores
table.to_csv()                          # Part,2025,2025,...
table.to_dataframe(header=2)            # a pandas DataFrame, its top 2 rows as the header: pip install "lynxtsr[pandas]"
table.to_excel("table.xlsx")            # an Excel file, merged cells kept: pip install "lynxtsr[excel]"
table.text[(2, 0)]                      # one cell's text: 'Brake pad'
```

From the command line, on pictures or folders of pictures:

```
lynxtsr table.png --format markdown
lynxtsr scans/ --format json --out answers/
lynxtsr scans/ --format xlsx --out sheets/
```

Markdown, CSV and DataFrames have no merged cells: a merged cell's text is written in every place it covers. HTML, JSON and Excel
keep the spans. Every cell keeps its text exactly as read; in Excel it is written as text, never as a formula.

### The structure alone

`TableReader` is LynxTSR without the text, for PDFs that already carry their words (`--structure` on the command line). Bring the
words from a PDF's text layer or from any OCR, with their boxes in pixels of the same picture, and it puts each one in its cell:

```python
from lynxtsr import TableReader

table = TableReader().read("table.png")
words = [("Total", (12, 340, 58, 356)), ("1,204", (310, 340, 352, 356))]
table.to_html(table.assign(words))
```

## Does LynxTSR read the text too?

Yes. `pip install "lynxtsr[cpu]"` includes LynxOCR, and `WholeTableReader` returns the finished table. Together they score 91.71 TEDS
on OmniDocBench's 665 tables, at 44 ms per table on a laptop GPU ([all the numbers](#whole-tables-lynxtsr--lynxocr)). If you already
have an OCR, or a PDF that carries its words, use [the structure alone](#the-structure-alone).

## The structure

TEDS-S (structure only, merged cells counted) of eight open models on four public benchmarks, one scorer for all:

| model | params | FinTabNet.c | OmniDocBench | PubTabNet val | MUSTARD | mean | worst |
|---|---|---|---|---|---|---|---|
| TATR v1.1-Fin | 28.8M | **98.37** | 79.20 | 88.76 | 76.49 | 85.71 | 76.49 |
| TATR v1.1-All | 28.8M | 98.31 | 86.03 | 93.30 | 85.01 | 90.66 | 85.01 |
| SLANet+ | 1.9M | 88.38 | 88.57 | 96.65 | 83.52 | 89.28 | 83.52 |
| SLANeXt | 91.2M | 86.39 | 88.17 | 96.78 | 84.90 | 89.06 | 84.90 |
| TableFormer | 52.6M | 97.97 | 88.96 | 92.87 | 83.23 | 90.76 | 83.23 |
| UniTable | 124.1M | 82.95 | 89.65 | **97.43** | 89.43 | 89.86 | 82.95 |
| SPRINT | 100.1M | 97.33 | 83.64 | 94.55 | 81.43 | 89.24 | 81.43 |
| **LynxTSR** | **11.88M** | 97.42 | **95.15** | 93.21 | **90.39** | **94.05** | **90.39** |

Each model runs from its official weights with its own published preprocessing. LynxTSR's row is the paper's; the released files
score within 0.1 of it on every benchmark. MUSTARD holds eleven Indian languages whose scripts LynxTSR never saw.

Speed on one laptop (RTX 3070 Ti Laptop, 8 GB; Ryzen 9 6900HS), median time per table over the 665 OmniDocBench tables:

| model | params | GPU, ms (batch 1) | GPU, tables/s (batch 32) | CPU, ms (batch 1) |
|---|---|---|---|---|
| TATR v1.1-Fin | 28.8M | 28.8 | 36.2† | 192.7 |
| TATR v1.1-All | 28.8M | 28.1 | 36.2† | 197.7 |
| SLANet+ | 1.9M | 79.3 | 50.4 | 257.6 |
| SLANeXt | 91.2M | 109.8 | 13.4 | 3,496.6† |
| TableFormer | 52.6M | 298.2 | – | 1,192.5† |
| UniTable | 124.1M | 334.1 | 1.5† | 2,508.0† |
| SPRINT (as published)† | 100.1M | 1,635.5 | 1.4 | 15,657.2 |
| **LynxTSR** | **11.88M** | **21.7** | **67.5** | **111.0** |

† Measured on fewer tables or at a smaller batch, as the paper's protocol sets out. On a Xiaomi Redmi 13C 5G, a budget phone,
LynxTSR reads a table in 1.1 s.

The table times the FP32 files. The FP16 build, which the package picks by itself on a GPU, scores the same (mean 94.05 against
94.04) and is faster: 15.0 ms per table at batch 1 and 82.1 tables a second in batches of 8, against 21.6 ms and 63.8 for FP32 in
the same sitting. At batch 1 it needs 290 MB of GPU memory, against 468 MB.

LynxTSR reads a table in one pass: a splitter predicts every row and column line at once, and a merger joins the cells that span.
Nothing is generated token by token, so its time grows little with the size of the table.

## Whole tables: LynxTSR + LynxOCR

TEDS (structure and text) and TEDS-S (structure only) on OmniDocBench's 665 table pictures, from the picture file to the table,
OmniDocBench's own normalising, one scorer for all:

| | TEDS | TEDS-S | time per table, laptop GPU |
|---|---|---|---|
| **LynxTSR + LynxOCR** | **91.71** | **95.19** | **44 ms (median)** |
| Granite Docling V2 500M, table prompt | 86.04 | 89.46 | 7.6 s (median) |
| Docling + TableFormer V1 + RapidOCR | 81.02 | 86.53 | 949 ms (median) |
| Docling + TableFormer V2 (preview) + RapidOCR | 69.91 | 79.56 | 844 ms (median) |

Docling ran unedited in its table-only mode, with `TableCropsLayoutModel.requires_layout_postprocessing = True` so each table
keeps its text. Granite read the crops with its table prompt; 7 pictures did not fit the 8 GB card and count as empty.

Times run from the picture file to the finished table, one picture at a time. On the laptop's CPU (FP32) the whole read takes
570 ms per table (median, from the decoded picture) and scores 91.65 TEDS and 95.17 TEDS-S.

## In Docling

```
pip install "docling-lynxtsr[cpu]"
```
```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_lynxtsr import LynxTSROptions

options = PdfPipelineOptions()
options.allow_external_plugins = True
options.table_structure_options = LynxTSROptions()
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
converter.convert("report.pdf").document.export_to_markdown()
```

[Docling](https://github.com/docling-project/docling) does the work around the table: it finds the tables on the page, reads the
page in order and runs the OCR. The plugin changes one part, the model that reads each table's grid; everything else in Docling
stays the same. Docling with its own table model, TableFormer, and with LynxTSR:

| Measurement | Docling + TableFormer | Docling + LynxTSR |
|---|---|---|
| Docling's 330 OmniDocBench tables, grid right (TEDS-S) | 91.68 | **97.07** |
| DP-Bench, 200 PDF pages, grid right (TEDS-S) | 93.88 | **94.46** |
| DP-Bench, grid and text right (TEDS) | 92.48 | **93.71** |
| DP-Bench, tables found (F1) | **0.98** | 0.96 |
| DP-Bench, the page's text outside the tables (NID) | 92.99 | 92.99 |
| Table step, laptop GPU | 0.39 s | **0.07 s** |
| Table step, laptop CPU | 1.63 s | **0.17 s** |

The 330 are the tables Docling's own evaluation tool reports on; DP-Bench is scored by its own evaluation script. Thanks to the
Docling team for the plugin system that makes the swap one line. More in
[the plugin's README](https://github.com/torvexlabs/lynxtsr/tree/main/plugins/docling-lynxtsr).

## Limits

- **A column line can be misplaced while the column count is right**, putting words in the neighbouring cell: 1.0% of PubTabNet
  and 0.6% of FinTabNet.c tables. TEDS-S does not see this; TEDS does.
- **One upright table per picture.** Turn a sideways table first.
- **The text** is read by PP-OCRv6's recognisers and has their reach: scripts they were not trained on are not read.
- **Photographs** are harder: on MUSTARD's 214 photographed tables the structure scores 93.00, where a vision-language model 80
  times its size scores 96.93.
- **Very large tables**: the merger places up to 64 rows and 40 columns; beyond 2,560 cells the grid is returned unmerged
  (`table.merged` is False).
- **Urdu** is the weakest of the languages tested for the structure (74.36).

## Reproduce the scores

[`reproduce/`](https://github.com/torvexlabs/lynxtsr/tree/main/reproduce) downloads the four benchmarks from their public homes,
checks every picture by SHA-256, runs the released files on a GPU, scores them, and shows one table beside the paper's numbers.
About 15 to 20 minutes on a Colab T4:
[open it in Colab](https://colab.research.google.com/github/torvexlabs/lynxtsr/blob/main/reproduce/reproduce.ipynb).
[`dpbench.py`](https://github.com/torvexlabs/lynxtsr/blob/main/plugins/docling-lynxtsr/benchmark/dpbench.py) runs DP-Bench through
Docling, with and without the plugin, and scores both with DP-Bench's own evaluation script.

## LynxTEDS

We built [LynxTEDS](https://github.com/torvexlabs/lynxteds) while trying GRPO on LynxTSR's splitter: its reward scores 16 tries of
every table with TEDS-S, and with IBM's code that scoring was the slow part. LynxTEDS gives IBM's scores exactly, 78x faster
for TEDS-S and 724x faster for TEDS (`pip install lynxteds`). `reproduce/` scores with it.

## Acknowledgements

LynxTSR is built and measured with open work from others:

- **Benchmarks:** [FinTabNet.c](https://huggingface.co/datasets/bsmock/FinTabNet.c) (Microsoft, from IBM's FinTabNet),
  [OmniDocBench](https://github.com/opendatalab/OmniDocBench) (OpenDataLab), [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet)
  (IBM), [MUSTARD](https://huggingface.co/datasets/badrivishalk/MUSTARD) (IIT Bombay) and
  [DP-Bench](https://huggingface.co/datasets/upstage/dp-bench) (Upstage).
- **[Docling](https://github.com/docling-project/docling):** its plugin system, and
  [docling-eval](https://github.com/docling-project/docling-eval), the evaluation tool behind the 330 tables.
- **[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR):** SLANet+, the start of LynxTSR's backbone and neck, and the PP-OCRv6
  recognisers in LynxOCR.
- **Scoring:** IBM's TEDS code from PubTabNet, and OmniDocBench's normalising.
- **Running it:** [ONNX Runtime](https://github.com/microsoft/onnxruntime), and [Pyodide](https://github.com/pyodide/pyodide) for
  the browser demo.
- **The compared models:** thanks to the authors of [TATR](https://github.com/microsoft/table-transformer), SLANet+ and SLANeXt
  (PaddleOCR), [TableFormer](https://github.com/docling-project/docling-ibm-models), [UniTable](https://github.com/poloclub/unitable),
  [SPRINT](https://github.com/IITB-LEAP-OCR/SPRINT) and [Granite Docling](https://huggingface.co/ibm-granite) for releasing their
  weights.

## Citation

*LynxTSR: An 11.9M-Parameter Table Structure Recognizer That Holds Up Away From Its Training Data*, B. Sibisrinivas,
2026.

```bibtex
@misc{sibisrinivas2026lynxtsr,
  title  = {LynxTSR: An 11.9M-Parameter Table Structure Recognizer That Holds Up Away From Its Training Data},
  author = {Sibisrinivas, B.},
  year   = {2026}
}
```

## Licence and credits

The code and the weights are released under the [Apache License 2.0](https://github.com/torvexlabs/lynxtsr/blob/main/LICENSE).
LynxTSR's backbone and neck are derived from SLANet+ (PaddleOCR, Baidu, Apache License 2.0). LynxOCR's networks are PaddlePaddle's
PP-OCRv6 (Apache License 2.0), unchanged weights in rebuilt graphs; see [NOTICE](https://github.com/torvexlabs/lynxtsr/blob/main/NOTICE).
The pictures in `examples/` carry their own licences:
[examples/NOTICE.md](https://github.com/torvexlabs/lynxtsr/blob/main/examples/NOTICE.md).
