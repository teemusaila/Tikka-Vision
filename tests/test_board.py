import math

import pytest

from tikka_vision import board


@pytest.mark.parametrize("x,y,name", [
    (0, 0, "Bull"), (0, 10, "25"), (0, 50, "S20"), (0, 103, "T20"), (0, 166, "D20"), (0, 171, "Miss"),
    (50, 0, "S6"), (0, -103, "T3"), (-166, 0, "D11"), (0, -50, "S3"),
])
def test_segments(x, y, name):
    assert board.segment_at(x, y).name == name


def test_every_segment_centre_scores_its_number():
    for number in board.ORDER:
        x, y = board.point_at(130, board.segment_center(number))
        assert board.segment_at(x, y) == board.Segment(number, 1)


def test_ring_edges():
    assert board.segment_at(*board.point_at(board.R_TREBLE_OUT - 0.01, 0)).multiplier == 3
    assert board.segment_at(*board.point_at(board.R_TREBLE_OUT + 0.01, 0)).multiplier == 1
    assert board.segment_at(*board.point_at(board.R_DOUBLE_IN + 0.01, 0)).multiplier == 2
    assert board.segment_at(*board.point_at(board.R_DOUBLE_OUT + 0.01, 0)) == board.MISS


def test_reference_points_sit_on_wires():
    pts = board.reference_points()
    assert len(pts) == 8
    for name, (x, y) in pts:
        r, ang = board.polar(x, y)
        assert math.isclose(ang % 18.0, 9.0, abs_tol=1e-6), name
        assert r in (board.R_DOUBLE_OUT, board.R_TREBLE_OUT)
