"""Finding the board's red and green rings in a picture, and the settings of automatic calibration."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import board


@dataclass
class AutoParams:
    sat_min: int = 80                 # HSV saturation of the red and green rings
    val_min: int = 50
    min_ring_area: int = 1500         # smallest ring (pixels) worth fitting
    max_band_half_width: float = 16.0 # a ring's colour band is at most this thick (half-width in pixels at 1280 wide); thicker shapes are not rings
    ring_r1: float = 0.5 * (board.R_DOUBLE_IN + board.R_DOUBLE_OUT)   # the middles of the red/green bands
    ring_r2: float = 0.5 * (board.R_TREBLE_IN + board.R_TREBLE_OUT)
    min_match: float = 0.80           # share of ring samples whose colour must agree with the pattern
    max_rms_mm: float = 4.0           # ring fit residual above which the result is rejected
    pattern_radii: tuple = (164.5, 166.0, 167.5)
    max_bull_mm: float = 7.0          # the bull (not used to calibrate) must land this close to the middle, else the result is refused
    number_band: tuple = (182.0, 226.0)     # radii (mm) that hold the printed numbers on the board's outer ring
    number_col_ink: float = 0.12            # share of a column's band that must be ink for the column to count
    number_gap_deg: float = 3.0             # digits of one number lie at most this far apart
    number_min_match: float = 0.45          # correlation the best turn must reach when reading the numbers
    number_margin: float = 0.15             # and how far it must beat the next best


def ring_mask(bgr: np.ndarray, p: AutoParams) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    coloured = (s >= p.sat_min) & (v >= p.val_min)
    red = ((h <= 10) | (h >= 168)) & coloured
    green = (h >= 38) & (h <= 90) & coloured
    m = ((red | green).astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def _ellipse_distance(pts: np.ndarray, e) -> np.ndarray:
    """Approximate distance in pixels from points to an ellipse (cv2 tuple)."""
    (cx, cy), (d1, d2), ang = e
    a, b = 0.5 * d1, 0.5 * d2
    th = math.radians(ang)
    c, s = math.cos(th), math.sin(th)
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    u, v = x * c + y * s, -x * s + y * c
    return np.abs(np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1.0) * 0.5 * (a + b)


def _ransac_ellipse(pts: np.ndarray, rng, size, tol: float = 6.0, iters: int = 700):
    """The ellipse most points lie on, robust to the points of other shapes (the other ring, the bull, darts)."""
    best, best_n = None, 0
    n = len(pts)
    for _ in range(iters):
        sample = pts[rng.choice(n, 6, replace=False)]
        try:
            e = cv2.fitEllipse(sample.astype(np.float32))
        except cv2.error:
            continue
        d1, d2 = e[1]
        if min(d1, d2) < 0.06 * size[0] or max(d1, d2) > 2.5 * size[0] or min(d1, d2) / max(d1, d2) < 0.12:
            continue
        k = int(np.count_nonzero(_ellipse_distance(pts, e) < tol))
        if k > best_n:
            best, best_n = e, k
    if best is None:
        return None, np.zeros(n, bool)
    for _ in range(3):                                   # refit on all inliers, twice
        inl = _ellipse_distance(pts, best) < tol * 1.5
        if inl.sum() < 20:
            break
        try:
            best = cv2.fitEllipse(pts[inl].astype(np.float32))
        except cv2.error:
            break
    return best, _ellipse_distance(pts, best) < tol * 1.5


def find_rings(bgr: np.ndarray, p: AutoParams):
    """The fitted middle-of-the-band ellipses of the double ring and the treble ring (cv2 ellipse tuples).

    Works from the red and green pixels alone, so gaps (darts in the way, worn paint) do not matter as
    long as enough of each ring is seen. The radii used for these are the middles of the bands.
    """
    h, w = bgr.shape[:2]
    mask = ring_mask(bgr, p)
    # The rings are thin bands. Coloured regions that are thick (a brick wall or red curtain behind the board, a dart's
    # flight, the bull) cannot be part of one: cut those regions out, and only them, so that they cannot pull the
    # ellipse fit away while a ring that touches one stays usable.
    limit = int(round(max(3.0, p.max_band_half_width * w / 1280.0)))
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * limit + 1, 2 * limit + 1)))
    thick = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(thick))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 40]
    if not keep:
        raise ValueError("could not see the double and treble rings (is the board lit, empty and in view?)")
    ys, xs = np.nonzero(np.isin(labels, keep))
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) < 300:
        raise ValueError("could not see the double and treble rings (is the board lit, empty and in view?)")
    rng = np.random.default_rng(0)
    if len(pts) > 3000:
        pts = pts[rng.choice(len(pts), 3000, replace=False)]
    e1, inl1 = _ransac_ellipse(pts, rng, (w, h))
    if e1 is None:
        raise ValueError("could not find the double ring")
    rest = pts[_ellipse_distance(pts, e1) > 12.0]
    if len(rest) < 80:
        raise ValueError("could not find the treble ring")
    e2, _ = _ransac_ellipse(rest, rng, (w, h))
    if e2 is None:
        raise ValueError("could not find the treble ring")
    if max(e2[1]) > max(e1[1]):                          # the bigger one is the double ring
        e1, e2 = e2, e1
    c1, c2 = np.array(e1[0]), np.array(e2[0])
    if np.linalg.norm(c1 - c2) > 0.25 * max(e1[1]) or not 0.3 < max(e2[1]) / max(e1[1]) < 0.9:
        raise ValueError("the two biggest coloured shapes are not concentric rings")
    return e1, e2


def ellipse_points(e, n: int = 120) -> np.ndarray:
    (cx, cy), (d1, d2), ang = e
    a = math.radians(ang)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = 0.5 * d1 * np.cos(t), 0.5 * d2 * np.sin(t)
    return np.stack([cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)], axis=1)


def bull_offset(bgr: np.ndarray, H_img2board: np.ndarray, p: AutoParams) -> float | None:
    """How far from the middle of the board (mm) the calibration puts the bull, or None if no bull is seen.

    The bull takes no part in the calibration (that uses the two rings), so this is an independent check of it:
    the red/green blob at the centre must land on (0, 0).
    """
    mask = ring_mask(bgr, p)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, n):
        a, w, h = stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if a < 60 or a < 0.45 * w * h:                        # a compact blob, not a piece of a ring
            continue
        v = H_img2board @ np.array([cents[i][0], cents[i][1], 1.0])
        r = math.hypot(v[0] / v[2], v[1] / v[2])
        if r <= 25.0 and (best is None or r < best):
            best = r
    return best
