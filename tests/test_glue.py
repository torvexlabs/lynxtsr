"""The glue and the grid, without the weights."""
import numpy as np
import pytest

from lynxtsr import Table, glue


def test_row_cuts_take_the_peak_of_each_run():
    s = np.array([-1, 1, 3, 2, -1, -1, 5, -1], float)
    assert glue.row_cuts(s) == [2, 6]
    assert glue.row_cuts(-np.ones(5)) == []


def test_canvas_keeps_the_shape_and_fills_black():
    dst = np.full((488, 488, 3), 7, np.uint8)
    down, across = glue.canvas_into(np.full((100, 200, 3), 255, np.uint8), dst)
    assert (down, across) == (123, 244)
    assert dst[:244].min() == 255 and dst[244:].max() == 0


def test_column_cuts_never_put_two_in_one_gap():
    # two text columns with one white gap between them; the scores have two peaks inside that gap
    canvas = np.full((488, 488, 3), 255, np.uint8)
    canvas[40:440, 20:90] = 0
    canvas[40:440, 200:270] = 0
    s = -np.ones(244)
    s[60], s[85] = 4, 3
    assert glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488))) == [60]
    canvas[40:440, 130:160] = 0  # a third text column inside that gap: both cuts stay
    assert glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488))) == [60, 85]


def _labels_and_numbers():
    """labels, then numbers in two columns; the scores put both cuts between the two number columns, around a mark in one row"""
    canvas = np.full((488, 488, 3), 255, np.uint8)
    for y in range(40, 440, 40):
        canvas[y:y + 14, 10:110] = 0
        canvas[y:y + 14, 300:340] = 0
        canvas[y:y + 14, 420:460] = 0
    canvas[40:54, 370:376] = 0
    s = -np.ones(244)
    s[177], s[202], s[100] = 4, 3, -0.2
    return canvas, s


def test_a_cut_moves_from_an_almost_empty_strip_into_an_empty_gap():
    canvas, s = _labels_and_numbers()
    assert glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488))) == [100, 177]
    for y in range(40, 440, 40):  # a real narrow column between them: nothing moves
        canvas[y:y + 14, 366:392] = 0
    assert glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488))) == [177, 202]


def test_a_cut_on_a_line_drawn_on_the_page_never_moves():
    canvas, s = _labels_and_numbers()
    for q in (177, 202):  # both cuts are drawn lines: nothing moves
        canvas[20:470, 2 * q] = 0
    assert glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488))) == [177, 202]
    canvas, s = _labels_and_numbers()
    canvas[:, 2 * 202:] = (245, 235, 225)  # a background colour that starts at the cut counts as a drawn edge too
    assert 202 in glue.column_cuts(s, 244, 3, glue.text_map(canvas, (488, 488)))


def test_the_drawn_line_detector():
    white = np.full((300, 300, 3), 255, np.uint8)
    assert not glue._drawn_at(white, 150)
    ruled = white.copy()
    ruled[:, 151] = 0
    assert glue._drawn_at(ruled, 150)
    short = white.copy()
    short[:100, 150] = 0  # on a third of the rows only
    assert not glue._drawn_at(short, 150)
    edge = white.copy()
    edge[:, 150:] = (225, 235, 245)
    assert glue._drawn_at(edge, 150)


def test_legalize_repairs_the_first_row_and_column():
    g = glue.legalize(np.array([[1, 2], [3, 0]]))
    assert g[0, 0] == glue.START and g[0, 1] == glue.START
    assert g[1, 0] in (glue.START, glue.UP)


def test_collapse_drops_rows_no_cell_starts_in():
    g, rows, cols = glue.collapse(np.array([[0, 0], [2, 2], [0, 0]]))
    assert g.shape == (2, 2) and rows == [0, 2] and cols == [0, 1]


def spans():
    g = np.array([[0, 1, 0], [0, 0, 2], [2, 0, 0]])
    return Table(g, [0, 10, 20, 30], [0, 50, 100, 150])


def test_cells_and_html():
    t = spans()
    assert (t.n_rows, t.n_cols) == (3, 3)
    assert t.otsl == "<fcel><lcel><fcel><nl><fcel><fcel><ucel><nl><ucel><fcel><fcel><nl>"
    k = {(c.row, c.col): (c.row_span, c.col_span) for c in t.cells}
    assert k == {(0, 0): (1, 2), (0, 2): (2, 1), (1, 0): (2, 1), (1, 1): (1, 1), (2, 1): (1, 1), (2, 2): (1, 1)}
    assert t.cells[0].box == (0, 0, 100, 10)
    assert t.to_html().startswith('<table><tr><td colspan="2"></td><td rowspan="2"></td></tr>')


def test_cells_never_overlap():
    g = np.array([[0, 1, 0], [2, 0, 0], [0, 3, 1]])
    t = Table(g, [0, 1, 2, 3], [0, 1, 2, 3])
    n = np.zeros(g.shape, int)
    for c in t.cells:
        n[c.row:c.row + c.row_span, c.col:c.col + c.col_span] += 1
    assert (n == 1).all()


def test_words_go_to_the_cell_that_holds_their_centre_in_reading_order():
    t = spans()
    words = [("world", (60, 1, 90, 5)), ("hello", (5, 1, 40, 5)), ("below", (5, 6, 40, 9)), ("<x>", (110, 12, 140, 18))]
    text = t.assign(words)
    assert text == {(0, 0): "hello world below", (0, 2): "<x>"}
    assert "&lt;x&gt;" in t.to_html(text)


@pytest.mark.parametrize("bad", [np.zeros((4, 4), np.float32), np.zeros((4, 4, 2), np.uint8)])
def test_a_wrong_array_is_refused(bad):
    from lynxtsr import load_image

    with pytest.raises(ValueError):
        load_image(bad)
