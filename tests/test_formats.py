"""CSV, DataFrame and Excel, and the type marker."""
import csv
import io
import os
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from lynxtsr import Table
from lynxtsr.cli import main
from lynxtsr.glue import LEFT, START, UP

PICTURE = Path(__file__).resolve().parents[1] / "examples" / "table.png"
needs_weights = pytest.mark.skipif(not os.environ.get("LYNXTSR_WEIGHTS"), reason="LYNXTSR_WEIGHTS is not set")

# Region | Quarter | Sales; "North" spans two rows, "Total" two columns; a comma, a formula, quotes and Chinese in the text
S, L, U = START, LEFT, UP
GRID = np.array([[S, S, S], [S, S, S], [U, S, S], [S, L, S]])
TEXT = {(0, 0): "Region", (0, 1): "Quarter", (0, 2): "Sales", (1, 0): "North", (1, 1): "Q1", (1, 2): "1,200",
        (2, 1): "Q2", (2, 2): "=1+1", (3, 0): "Total 合计", (3, 2): 'say "hi"'}
FILLED = [["Region", "Quarter", "Sales"], ["North", "Q1", "1,200"], ["North", "Q2", "=1+1"], ["Total 合计", "Total 合计", 'say "hi"']]


def example() -> Table:
    t = Table(GRID, [0.0, 10.0, 20.0, 30.0, 40.0], [0.0, 50.0, 100.0, 150.0])
    t.text = dict(TEXT)
    return t


# ---- no model needed -------------------------------------------------------------------------------------------------------------
def test_the_package_carries_its_type_marker():
    assert resources.files("lynxtsr").joinpath("py.typed").is_file()


def test_csv_repeats_a_merged_cell_and_quotes_what_needs_it():
    t = example()
    assert t.to_csv() == 'Region,Quarter,Sales\nNorth,Q1,"1,200"\nNorth,Q2,=1+1\nTotal 合计,Total 合计,"say ""hi"""\n'
    assert list(csv.reader(io.StringIO(t.to_csv()))) == FILLED
    assert t.to_csv({(0, 0): "given"}).startswith("given,,\n")
    assert Table(np.zeros((1, 2), np.int64), [0.0, 5.0], [0.0, 5.0, 10.0]).to_csv() == ",\n"


def test_dataframe_takes_the_first_row_as_its_header():
    t = example()
    df = t.to_dataframe()
    assert df.columns.tolist() == FILLED[0] and df.values.tolist() == FILLED[1:]
    assert t.to_dataframe(header=False).values.tolist() == FILLED
    two = t.to_dataframe(header=2)
    assert two.columns.tolist() == list(zip(FILLED[0], FILLED[1])) and two.values.tolist() == FILLED[2:]


def test_excel_keeps_merged_cells_and_writes_text_never_a_formula(tmp_path):
    from openpyxl import load_workbook

    example().to_excel(tmp_path / "t.xlsx")
    ws = load_workbook(tmp_path / "t.xlsx").active
    assert sorted(str(r) for r in ws.merged_cells.ranges) == ["A2:A3", "A4:B4"]
    assert ws["A2"].value == "North" and ws["A4"].value == "Total 合计" and ws["C4"].value == 'say "hi"'
    assert ws["C3"].value == "=1+1" and ws["C3"].data_type == "s"
    assert ws["A3"].border.bottom.style == "thin" and ws["B4"].border.right.style == "thin"
    buf = io.BytesIO()
    example().to_excel(buf)
    assert load_workbook(io.BytesIO(buf.getvalue())).active["A1"].value == "Region"


def test_xlsx_on_the_command_line_needs_a_folder(capsys):
    with pytest.raises(SystemExit) as e:
        main([str(PICTURE), "--format", "xlsx"])
    assert e.value.code == 2 and "--out" in capsys.readouterr().err


# ---- reading ---------------------------------------------------------------------------------------------------------------------
@needs_weights
def test_csv_and_xlsx_on_the_command_line(tmp_path, capsys):
    from openpyxl import load_workbook

    assert main([str(PICTURE), "--device", "cpu", "--format", "csv"]) == 0
    assert "Brake pad,120" in capsys.readouterr().out
    assert main([str(PICTURE), "--device", "cpu", "--format", "xlsx", "--out", str(tmp_path)]) == 0
    ws = load_workbook(tmp_path / "table.xlsx").active
    assert "Brake pad" in [c.value for row in ws.iter_rows() for c in row]
    assert ws.merged_cells.ranges
