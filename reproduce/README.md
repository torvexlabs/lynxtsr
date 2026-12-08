# Reproduce the paper's scores

Open `reproduce.ipynb` in Google Colab with a GPU (Runtime > Change runtime type > T4 GPU), or on Kaggle with a GPU, and run every
cell. It downloads the four benchmarks from their public homes at pinned revisions, checks every picture by SHA-256, runs the
released files, scores them and shows TEDS-S beside the authors' own run of the same files, with the paper's numbers next to it. About 40 minutes and 4 GB of downloads on a Colab T4.

| benchmark | tables | source |
|---|---|---|
| FinTabNet.c test | 9,289 | `bsmock/FinTabNet.c` |
| OmniDocBench tables | 665 | `opendatalab/OmniDocBench` |
| PubTabNet val | 9,115 | `apoidea/pubtabnet-html` |
| MUSTARD | 1,429 | `badrivishalk/MUSTARD` |

Without the notebook, from this folder:

```
pip install "..[gpu]" pyarrow lxml lynxteds apted distance beautifulsoup4 pylatexenc psutil matplotlib paddlex==3.7.2
git clone https://github.com/opendatalab/OmniDocBench.git && git -C OmniDocBench checkout f133a71e9e91c3621c7ce8994200a7b394a06eb3
python -c "from lynxtsr_repro.run_all import run; run(build='fp16')"
```

Every score should agree with the authors' run of these files to within 0.05 points, the limit the report uses. The released reader has
one column rule more than the paper's, so the paper's numbers differ a little: 97.42 / 95.15 / 93.21 / 90.39 in the paper, 97.52 / 95.15 /
93.29 / 90.46 for the FP16 build. Speed and memory are your machine's.

The scorer has three steps: PaddleX's OTSL-to-HTML converter, OmniDocBench's table normalisation, and TEDS with the structure only.
The last step runs [LynxTEDS](https://github.com/torvexlabs/lynxteds), our compiled TEDS: the same scores as PubTabNet's reference
implementation, IBM's code, to the last bit. `run(..., scorer="ibm")` runs IBM's code itself, the scorer of the paper's own runs.
