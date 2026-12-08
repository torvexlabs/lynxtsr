# LynxTSR

**LynxTSR turns pictures of tables into whole tables: rows, columns, merged cells and the text in every cell, on the computer you
already have.** Nothing is sent anywhere: it runs on a laptop's CPU or a laptop's GPU, as HTML, Markdown, JSON, CSV or Excel.

Clinics, banks, law offices and workshops keep their numbers in tables inside PDFs and scans. Many of those pages cannot leave the
building, so a cloud AI service is not an option, and large local models are slow. LynxTSR is two small parts that work as one:

- **LynxTSR**, the structure: an 11.88M-parameter model that reads the rows, columns and merged cells in one pass (the paper's model);
- **LynxOCR**, the text: PaddlePaddle's PP-OCRv6 text detector and recognisers, run on fixed shapes and guided by LynxTSR's grid.

![a table and the structure LynxTSR reads](https://raw.githubusercontent.com/torvexlabs/lynxtsr/main/examples/structure.png)

## Install

```
pip install "lynxtsr[cpu]"      # a CPU
pip install "lynxtsr[gpu]"      # an NVIDIA GPU
```

With `[gpu]`, pip also installs NVIDIA's CUDA and cuDNN libraries for ONNX Runtime (1.6 GB), so no separate CUDA install is needed.
The NVIDIA driver must support the CUDA version of the onnxruntime-gpu that pip picks: CUDA 13 for the newest (Python 3.11 and up),
CUDA 12 on Python 3.10.

The model files (LynxTSR 48 MB and LynxOCR 36 MB for the FP32 build) come from [Hugging Face](https://huggingface.co/torvexlabs/lynxtsr)
on first use and are checked by SHA-256. To stay offline, put the files in a folder and set `LYNXTSR_WEIGHTS` to it.

## Use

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

### In Docling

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

Docling's layout model, OCR and words stay; only the table model changes. Against TableFormer, the table model Docling ships:

| | TableFormer | LynxTSR |
|---|---|---|
| Docling's own 330 OmniDocBench tables, TEDS-S | 91.68 | **97.07** |
| DP-Bench, 200 whole PDFs through Docling, TEDS-S / TEDS | 93.88 / 92.48 | **94.46 / 93.71** |
| DP-Bench, table F1 | **0.92** | 0.90 |
| Docling's table step, laptop GPU / CPU, ms per table | 387 / 1,630 | **67 / 174** |

The 330 are the tables Docling's own evaluation tool reports on, read as cut-out pictures by both models. DP-Bench is scored by its
own evaluation script, with Docling 2.150 as shipped against the same with the plugin.

## How well it reads whole tables

TEDS (structure and text) and TEDS-S (structure only) on OmniDocBench's 665 table pictures, from the picture file to the table,
OmniDocBench's own normalising, one scorer for all:

| | TEDS | TEDS-S | time per table, laptop GPU |
|---|---|---|---|
| **LynxTSR + LynxOCR** | **91.71** | **95.19** | **44 ms (median)** |
| Granite Docling V2 500M, table prompt | 86.04 | 89.46 | 7.6 s (median) |
| Docling + TableFormer V1 + RapidOCR | 81.02 | 86.53 | 949 ms (median) |
| Docling + TableFormer V2 (preview) + RapidOCR | 69.91 | 79.56 | 844 ms (median) |

Docling ran from a clean copy in its own table-only mode, with one flag set at run time
(`TableCropsLayoutModel.requires_layout_postprocessing = True`), without which that mode returns no table or no text. Granite read
the crops with its table prompt (`<doclang> [<table>]`); 7 of the pictures did not fit the 8 GB card and count as empty.

Times run from the picture file to the finished table, one picture at a time. On a laptop CPU (FP32) the whole read takes 570 ms
per table (median, from the decoded picture) and scores 91.65 TEDS and 95.17 TEDS-S.

## How well it reads the structure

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

LynxTSR's row is the paper's. The released reader has one column rule more than the paper's and scores 97.52 / 95.15 / 93.29 / 90.46
(FP16) and 97.51 / 95.13 / 93.28 / 90.46 (FP32).

Other models lead on the benchmark they were trained for, by 0.5 to 4.2 points. Across the four, each of the other seven loses 12 to
22 points from its best to its worst benchmark, and LynxTSR loses 7. PubTabNet val and MUSTARD were not used in training: MUSTARD
holds eleven Indian languages whose scripts LynxTSR never saw.

## How fast it is

Measured on one laptop (RTX 3070 Ti Laptop, Ryzen 9 6900HS) and one phone, the time per table:

| | time |
|---|---|
| whole table (structure + text), laptop GPU | 44 ms |
| whole table (structure + text), laptop CPU | 570 ms |
| structure alone, laptop GPU, one table at a time | 21.7 ms |
| structure alone, laptop GPU, batches of 8, the optimised build | 82 tables per second |
| structure alone, laptop CPU | 111 ms |
| structure alone, Xiaomi Redmi 13C 5G, a phone that launched at about 150 US dollars | 1.1 s |

The structure alone is the fastest of the eight models above on both the GPU and the CPU. Through Docling on a laptop CPU, the whole
table step, with the PDF's words placed, takes 174 ms per table against 1,630 ms with Docling's own table model (DP-Bench: TEDS 93.71
against 92.48, table F1 0.90 against 0.92).

## Limits

- **A column line can be misplaced while the number of columns is right**; the words then land in the neighbouring cell. With the
  datasets' own words, it happens on 1.0% of PubTabNet tables (69 of 6,750) and 0.6% of FinTabNet.c tables (57 of 8,980) with the
  right column count. TEDS-S does not see this; TEDS, which also compares the text, does (94.46 against 93.71 on DP-Bench through
  Docling).
- **One upright table per picture.** Turn a sideways table first.
- **The text** is read by PP-OCRv6's recognisers and has their reach: scripts they were not trained on are not read.
- **Photographs** are harder: on MUSTARD's 214 photographed tables the structure scores 93.00, where a vision-language model 80
  times its size scores 96.93.
- **Very large tables**: the merger places up to 64 rows and 40 columns; beyond 2,560 cells the grid is returned unmerged
  (`table.merged` is False).
- **Urdu** is the weakest of the languages tested for the structure (74.36).

## LynxTEDS

[LynxTEDS](https://github.com/torvexlabs/lynxteds) is TEDS and TEDS-S for anyone who scores table recognition: the same scores as
IBM's official code, to the last bit, 78 to 724 times faster. It installs on its own (`pip install lynxteds`); LynxTSR does not need it.

## Reproduce the scores

[`reproduce/`](reproduce) downloads the four benchmarks from their public homes, checks every picture by SHA-256, runs the released
files on a GPU, scores them, and shows one table beside the paper's numbers. About 40 minutes on a Colab T4.

## The paper

*LynxTSR: An 11.9M-Parameter Split-and-Merge Table Structure Recognizer That Holds Up Away From Its Training Data*, B. Sibisrinivas,
2026.

```bibtex
@misc{sibisrinivas2026lynxtsr,
  title  = {LynxTSR: An 11.9M-Parameter Split-and-Merge Table Structure Recognizer That Holds Up Away From Its Training Data},
  author = {Sibisrinivas, B.},
  year   = {2026}
}
```

## Licence and credits

The code and the weights are released under the [Apache License 2.0](LICENSE). LynxTSR's backbone and neck are derived from SLANet+
(PaddleOCR, Baidu, Apache License 2.0). LynxOCR's networks are PaddlePaddle's PP-OCRv6 (Apache License 2.0), unchanged weights in
rebuilt graphs; see [NOTICE](NOTICE).
