"""Reading the numbers printed round the board, to find which way the board is turned."""
from __future__ import annotations

import cv2
import numpy as np

from . import board
from .rings import AutoParams


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


_DIGIT_WIDTH = {"1": 0.55}                                   # a printed 1 is narrower than other digits


def _expected_width(number: int) -> float:
    return sum(_DIGIT_WIDTH.get(c, 1.0) for c in str(number))


# Fonts differ: in some a printed 1 is as wide as any digit, in others it is much narrower. A label's width is
# therefore compared with both models (digits counted equally, and 1 narrow) and the better fit counts.
_EXPECTED_MODELS = (np.array([_expected_width(n) for n in board.ORDER]),
                    np.array([float(len(str(n))) for n in board.ORDER]))


def number_widths(bgr: np.ndarray, H_img2board: np.ndarray, p: AutoParams | None = None):
    """Width in degrees of the printed number found at each of the 20 sectors of the board's outer ring.

    Returns (widths, seen): widths[i] is the angular width of the ink around the middle of sector i (clockwise from
    the top, in the calibration's own frame) and seen[i] says a label was found there at all. Numbers hidden by a
    dart, or too squeezed to read from a grazing camera, are simply not seen and do not vote.
    """
    p = p or AutoParams()
    step = 0.5
    thetas = np.arange(0.0, 360.0, step)
    radii = np.arange(p.number_band[0], p.number_band[1], 0.5)
    T, R = np.meshgrid(thetas, radii)
    x, y = R * np.sin(np.radians(T)), R * np.cos(np.radians(T))
    inv = np.linalg.inv(H_img2board)
    v = inv @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    mx, my = (v[0] / v[2]).reshape(x.shape).astype(np.float32), (v[1] / v[2]).reshape(x.shape).astype(np.float32)
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2HSV)
    strip = cv2.remap(hsv, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    gray, sat = strip[..., 2], strip[..., 1]
    ok = (mx > 2) & (my > 2) & (mx < bgr.shape[1] - 3) & (my < bgr.shape[0] - 3)       # inside the picture
    if ok.mean() < 0.5:
        return np.zeros(20), np.zeros(20, bool)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], None
    ink = gray > thr
    if ink.mean() > 0.5:                                      # dark numbers on a light ring: ink is the minority class
        ink = ~ink
    ink &= (sat < 110) & ok                                   # flights and other saturated colours are not numerals
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    cols = ink.mean(axis=0) > p.number_col_ink                # columns that hold ink
    widths, seen = np.zeros(20), np.zeros(20, bool)
    mass = ink.mean(axis=0)
    gap = int(round(p.number_gap_deg / step))                 # the digits of one number are at most this far apart
    for i in range(20):
        lo, hi = 18.0 * i - 7.0, 18.0 * i + 7.0               # the window of this sector's label (neighbouring labels are further away)
        idx = [int(round(a / step)) % len(cols) for a in np.arange(lo, hi, step)]
        on = [k for k, ci in enumerate(idx) if cols[ci]]
        if not on:
            continue
        runs, start, prev = [], on[0], on[0]
        for k in on[1:]:
            if k - prev > gap:
                runs.append((start, prev))
                start = k
            prev = k
        runs.append((start, prev))
        best = max(runs, key=lambda r: sum(mass[idx[k]] for k in range(r[0], r[1] + 1)))
        w = (best[1] - best[0] + 1) * step
        centre = lo + 0.5 * (best[0] + best[1] + 1) * step
        if 0.8 <= w <= 11.0 and abs(centre - 18.0 * i) <= 5.0:
            widths[i], seen[i] = w, True
    return widths, seen


def number_votes(widths: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """For each of the 10 possible turns of the whole ring (a multiple of 36 degrees), how well the printed numbers
    fit the board's order: correlation of the measured widths with the expected widths. NaN where too little was seen."""
    out = np.full(10, np.nan)
    idx = np.nonzero(seen)[0]
    if len(idx) < 6:
        return out
    m = widths[idx]
    for g in range(10):                                       # a turn by 36g degrees moves label i to sector i + 2g
        best = None
        for model in _EXPECTED_MODELS:
            e = model[(idx + 2 * g) % 20]
            if m.std() < 1e-6 or e.std() < 1e-6:
                continue
            r = float(np.corrcoef(m, e)[0, 1])
            best = r if best is None or r > best else best
        if best is not None:
            out[g] = best
    return out


def read_orientation(frames: dict, cals: dict, p: AutoParams | None = None):
    """Which turn (0..9 steps of 36 degrees) of a set of ring-aligned calibrations matches the printed numbers.

    Votes of all cameras are added. Returns (g, confidence info) or (None, info) when the numbers cannot be read well
    enough: then a dart at the 20 (orient) is the way.
    """
    p = p or AutoParams()
    total, used, seen_count = np.zeros(10), 0, 0
    for cid, cal in cals.items():
        w, s = number_widths(frames[cid], cal.H, p)
        v = number_votes(w, s)
        if np.isnan(v).all():
            continue
        total += np.nan_to_num(v, nan=0.0) * s.sum()
        used += s.sum()
        seen_count += int(s.sum())
    info = {"labels_read": seen_count}
    if used == 0:
        return None, info
    total /= used
    order = np.argsort(total)[::-1]
    best, second = float(total[order[0]]), float(total[order[1]])
    info.update(best=best, margin=best - second)
    if best >= p.number_min_match and best - second >= p.number_margin:
        return int(order[0]), info
    return None, info
