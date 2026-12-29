"""Dartboard geometry and scoring.

Board coordinates are millimetres in the board plane: origin at the bull, x to the right, y up
(20 at the top), as seen by the thrower.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Segment numbers clockwise from the top.
ORDER = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)

R_BULL = 6.35
R_OUTER_BULL = 15.9
R_TREBLE_IN = 99.0
R_TREBLE_OUT = 107.0
R_DOUBLE_IN = 162.0
R_DOUBLE_OUT = 170.0


@dataclass(frozen=True)
class Segment:
    number: int       # 1-20, 25 for the bull, 0 for a miss
    multiplier: int   # 1, 2, 3; 0 for a miss

    @property
    def name(self) -> str:
        if not self.multiplier or not self.number:
            return "Miss"
        if self.number == 25:
            return "Bull" if self.multiplier == 2 else "25"
        return "SDT"[self.multiplier - 1] + str(self.number)

    @property
    def score(self) -> int:
        return self.number * self.multiplier


MISS = Segment(0, 0)


def polar(x: float, y: float) -> tuple[float, float]:
    """(radius in mm, angle in degrees clockwise from the top)."""
    return math.hypot(x, y), math.degrees(math.atan2(x, y)) % 360.0


def point_at(radius: float, angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return radius * math.sin(a), radius * math.cos(a)


def segment_at(x: float, y: float) -> Segment:
    """The segment a dart landing at board coordinates (x, y) scores."""
    r, ang = polar(x, y)
    if r <= R_BULL:
        return Segment(25, 2)
    if r <= R_OUTER_BULL:
        return Segment(25, 1)
    if r > R_DOUBLE_OUT:
        return MISS
    number = ORDER[int(((ang + 9.0) % 360.0) // 18.0)]
    if R_TREBLE_IN < r <= R_TREBLE_OUT:
        return Segment(number, 3)
    if r > R_DOUBLE_IN:
        return Segment(number, 2)
    return Segment(number, 1)


def segment_center(number: int) -> float:
    """Angle in degrees, clockwise from the top, of the middle of a segment."""
    return ORDER.index(number) * 18.0


# Where the wires cross the outer edge of the double ring: the four classic calibration marks sit
# between 20|1, 6|10, 3|19 and 11|14. Treble-ring crossings at the same angles add redundancy.
_BOUNDARY_ANGLES = (9.0, 99.0, 189.0, 279.0)


def reference_points(rings: tuple[float, ...] = (R_DOUBLE_OUT, R_TREBLE_OUT)) -> list[tuple[str, tuple[float, float]]]:
    """Named points on the board with known coordinates, used to calibrate a camera."""
    pts = []
    for r in rings:
        ring = "outer double wire" if r >= R_DOUBLE_OUT - 1 else "outer treble wire" if r >= R_TREBLE_OUT - 1 else f"r={r:g}"
        for ang in _BOUNDARY_ANGLES:
            i = int(ang // 18.0)
            a, b = ORDER[i], ORDER[(i + 1) % 20]
            pts.append((f"{a}|{b} {ring}", point_at(r, ang)))
    return pts
