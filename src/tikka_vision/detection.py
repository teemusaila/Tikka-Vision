"""Finding a newly thrown dart in one camera's image.

The tracker keeps a reference image of the board as it was before the latest dart. The difference
between that and the current image is the new dart (and nothing else once the thrower's hand is
out of the way). The dart is a thin elongated blob: its two ends are the candidates for the tip, and
the tip is the end that touches the board face, which is where the calibration homography is valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import CameraCalibration


@dataclass
class DetectionParams:
    blur: int = 5                    # Gaussian kernel (odd) applied before differencing
    diff_threshold: float = 28.0     # grey levels that count as a change
    min_area: int = 150              # smallest dart blob (pixels)
    max_area_fraction: float = 0.06  # bigger changes than this are a hand or a lighting change, not a dart
    motion_threshold: float = 14.0   # frame-to-frame change that counts as movement
    motion_fraction: float = 0.0015  # share of the (quarter-size) image that must change to count as movement
    hand_fraction: float = 0.04      # this much movement is a hand (or arm) at the board, not a dart landing or falling (real: 10 to 17 %, darts up to 1 %)
    hand_frames: int = 12            # ... and so is movement that goes on for this many frames (real: 22 to 32, darts 1 to 3)
    confirm_frames: int = 18         # a dart is reported once it has stayed in the board this long (18 at 30 fps: 0.6 s)
    stable_frames: int = 4           # calm frames in a row before the board is examined (4 at 30 fps: 0.13 s, the flight has stopped shaking)
    rebase_frames: int = 12          # calm frames of an all-over change (lights switched) before it is taken as the new normal
    clear_area: int = 8              # changed pixels (quarter size) left, vs the empty board, that still count as empty
    max_radius_mm: float = 340.0     # a dart in the surround round the board is a miss and counts as a throw; farther out is ignored
    tip_inset_px: float = 6.0        # the thresholded blob reaches past the true tip (blur and closing); pull the tip in by this much
    use_axes: bool = True            # locate the tip where the cameras' dart-axis lines cross (else: the blob ends they saw)
    join_px: int = 23                # blobs closer than this (pixels) are one dart
    pushed_growth: float = 0.2       # a new dart covers more of the empty board: at least this share of what changed
    settle_frames: int = 10          # a throw is measured again after this many frames, when the dart has stopped shaking
    barrel_px: int = 17              # anything wider than this is a flight, not the barrel
    thin_min_px: int = 120           # the dart's thin part (barrel, shaft, point): at least so many pixels ...
    thin_min_len: float = 45.0       # ... over at least this length, else the whole blob is used
    thin_gap_px: float = 60.0        # the longest stretch of it that may not show
    point_level: float = 5.0         # grey levels by which the steel point must stand out along the dart's line
    point_gap_px: int = 14           # the longest stretch of the point that may not show
    point_inset_px: float = 2.0      # the blur makes it look this much longer than it is
    settle_looks: int = 5            # the place is the middle one of this many measurements
    small_threshold_scale: float = 0.6   # the quarter-size change test is more lenient: thin darts lose contrast when shrunk
    small_min_area: int = 5          # changed pixels at quarter size that make the full-size look worthwhile


class Prepared:
    """One camera frame ready for comparison.

    `small` (a quarter of the size in each direction) is made for every frame and is all that is looked at
    while nothing is happening; the blurred full-size picture is made only when a dart has to be located. A
    JpegFrame is decoded straight to those two forms (reduced decoding for `small`), keeping the JPEG so the
    full-size picture can still be had later, when it is the reference for a new dart.
    """
    __slots__ = ("src", "small", "_blur", "_full")

    def __init__(self, frame, blur: int = 5, shrink: int = 4):
        self.src = frame
        if hasattr(frame, "small"):                       # a JpegFrame
            small = frame.small()
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            h, w = gray.shape[:2]
            small = cv2.resize(gray, (max(1, w // shrink), max(1, h // shrink)), interpolation=cv2.INTER_AREA)
        self.small = cv2.GaussianBlur(small, (3, 3), 0)
        self._blur, self._full = blur, None

    @property
    def full(self) -> np.ndarray:
        # May be asked from two threads at once (a prefetch and the dart search); both compute the same picture.
        if self._full is None:
            f = self.src
            gray = f.gray() if hasattr(f, "gray") else (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f)
            self._full = cv2.GaussianBlur(gray, (self._blur, self._blur), 0)
        return self._full


def prepare(frame: np.ndarray, p: DetectionParams) -> Prepared:
    return Prepared(frame, p.blur)


def _offset(ref: np.ndarray, cur: np.ndarray) -> int:
    """Overall brightness shift between two pictures (median of a sparse sample)."""
    return int(np.median(cur[::4, ::4].astype(np.int16) - ref[::4, ::4]))


def match_colours(frame: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """`frame` with each colour channel scaled so that the picture as a whole has the colour balance of `ref`.

    From the middle of the ratios of the pixels, so that something small that is new does not count. The brightness stays:
    only the balance between the channels is taken from `ref`."""
    a, b = (cv2.resize(x, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32) for x in (frame, ref))
    use = (a.min(axis=1) > 8) & (b.min(axis=1) > 8) & (a.max(axis=1) < 235) & (b.max(axis=1) < 235)
    if use.sum() < 500:
        return frame
    gain = np.median(b[use] / a[use], axis=0)
    grey = np.float32([0.114, 0.587, 0.299])
    gain /= float(np.median((b[use] @ grey) / (a[use] @ grey)))
    if np.abs(gain / gain.mean() - 1.0).max() < 0.05:                  # the same balance: leave the picture as it is
        return frame
    return np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def changed_mask(ref: np.ndarray, cur: np.ndarray, threshold: float, close: int = 9, offset: int | None = None) -> np.ndarray:
    """Pixels that differ from the reference, ignoring an overall brightness shift (uint8 throughout)."""
    off = _offset(ref, cur) if offset is None else offset
    adjusted = cv2.add(ref, off) if off else ref
    _, m = cv2.threshold(cv2.absdiff(cur, adjusted), threshold, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))


def small_mask(ref: Prepared, cur: Prepared, p: DetectionParams) -> np.ndarray:
    """What changed, at quarter size (boolean): the cheap test run on every calm frame."""
    return changed_mask(ref.small, cur.small, p.diff_threshold * p.small_threshold_scale, close=3) > 0


def changed_area_small(ref: Prepared, cur: Prepared, p: DetectionParams) -> int:
    return int(np.count_nonzero(small_mask(ref, cur, p)))


def grow(mask: np.ndarray, px: int = 5) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((px, px), np.uint8)) > 0


def motion_amount(prev: Prepared, cur: Prepared, p: DetectionParams) -> float:
    """Share of the (quarter-size) picture that changed since the previous frame."""
    d = cv2.absdiff(cur.small, prev.small)
    return float(np.count_nonzero(d > p.motion_threshold)) / d.size


class Relit:
    """An empty-board picture carried over to another light (quarter size only: all that the empty picture is used at)."""
    __slots__ = ("small",)

    def __init__(self, small: np.ndarray):
        self.small = small


def relight(empty: Prepared, before: Prepared, after: Prepared) -> Relit:
    """What the empty board looks like in the new light, when darts are in the board and it cannot be photographed.

    `before` and `after` show the same scene (darts and all) in the old and the new light, so their smoothed ratio is
    how the light changed at each place; the old empty picture times that ratio is the empty board in the new light.
    """
    num = cv2.blur(after.small.astype(np.float32), (9, 9)) + 1.0
    den = cv2.blur(before.small.astype(np.float32), (9, 9)) + 1.0
    return Relit(np.clip(empty.small.astype(np.float32) * np.clip(num / den, 0.02, 50.0), 0, 255).astype(np.uint8))


def global_change(ref: Prepared, cur: Prepared, p: DetectionParams) -> bool:
    """The lighting changed (the lights went on or off): much of the picture has other brightness, yet it still shows
    the same thing. Checked cell by cell (8 x 6): a cell whose values changed but whose pattern still correlates with
    the reference is a lighting change; a cell a hand or a dart covers has lost its pattern. It counts when many
    cells changed and nearly all of those kept their pattern."""
    r, c = ref.small.astype(np.float32), cur.small.astype(np.float32)
    r = r - float(np.median(r))
    c = c - float(np.median(c))
    thr = p.diff_threshold * p.small_threshold_scale
    changed = lit = 0
    cells = 0
    for rr, cc in zip(np.array_split(r, 6, axis=0), np.array_split(c, 6, axis=0)):
        for ra, ca in zip(np.array_split(rr, 8, axis=1), np.array_split(cc, 8, axis=1)):
            cells += 1
            if float(np.abs(ca - ra).mean()) <= thr:
                continue
            changed += 1
            if ra.std() > 1.0 and ca.std() > 3.0 and float(np.corrcoef(ra.ravel(), ca.ravel())[0, 1]) > 0.85:
                lit += 1
    return changed >= 0.3 * cells and lit >= 0.8 * changed


def removal_fraction(ref: Prepared, empty: Prepared, cur: Prepared, p: DetectionParams) -> float:
    """Whether what changed since `ref` was a dart added (near 1) or taken away (near 0).

    Where a dart was added, the picture now differs from the empty board as well as from `ref`. Where one was
    removed, the picture there is back to the empty board.
    """
    sc = p.diff_threshold * p.small_threshold_scale
    since_ref = changed_mask(ref.small, cur.small, sc, close=3) > 0
    n = int(since_ref.sum())
    if n == 0:
        return 1.0
    vs_empty = changed_mask(empty.small, cur.small, sc, close=3) > 0
    return float((since_ref & vs_empty).sum()) / n


def is_moving(prev: Prepared, cur: Prepared, p: DetectionParams) -> bool:
    return motion_amount(prev, cur, p) > p.motion_fraction


@dataclass
class Observation:
    camera_id: str
    candidates: list[tuple[float, float]]    # board mm; the first is the lower end in the image
    area: float
    pixels: list[tuple[float, float]] = None  # where those ends are in the picture
    line: tuple = None                        # the dart's axis as a line on the board: ((x1, y1), (x2, y2)) in mm
    tips: list = field(default_factory=list)     # where the steel point seems to end, at either end of the axis: board mm, and mm per pixel there
    others: list = field(default_factory=list)   # other things in the picture that may be the dart (Observations), likeliest first


def find_dart(camera_id: str, ref: Prepared, cur: Prepared, cal: CameraCalibration,
              p: DetectionParams) -> Observation | None:
    """The newest dart seen by this camera, as candidate tip positions on the board, or None."""
    # Work on the area that changed only. The quarter-size pictures (already decoded) say where that is; the
    # full-size filtering and joining then run on that window instead of the whole picture.
    small = changed_mask(ref.small, cur.small, p.diff_threshold * p.small_threshold_scale, close=3)
    pts_small = cv2.findNonZero(small)
    if pts_small is None:
        return None
    H, W = ref.full.shape[:2]
    sy, sx = H / small.shape[0], W / small.shape[1]
    bx, by, bw, bh = cv2.boundingRect(pts_small)
    pad = p.join_px + 24
    x0c, y0c = max(0, int(bx * sx) - pad), max(0, int(by * sy) - pad)
    x1c, y1c = min(W, int((bx + bw) * sx) + pad), min(H, int((by + bh) * sy) + pad)
    mask = changed_mask(ref.full[y0c:y1c, x0c:x1c], cur.full[y0c:y1c, x0c:x1c], p.diff_threshold,
                        offset=_offset(ref.small, cur.small))
    # A dart is often two or three separate blobs (the flight, the thin shaft where it barely differs from the
    # board, the barrel with the tip). Join blobs that are close and keep the group with the most pixels.
    joined = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.join_px, p.join_px)))
    n, labels = cv2.connectedComponents(joined, connectivity=8)
    if n <= 1:
        return None
    counts = np.bincount(labels[mask > 0], minlength=n)
    counts[0] = 0
    best = int(np.argmax(counts))
    blob = (labels == best) & (mask > 0)
    area = int(blob.sum())
    if area < p.min_area or area > p.max_area_fraction * W * H:
        return None
    ys, xs = np.nonzero(blob)
    pts = np.column_stack([xs + x0c, ys + y0c]).astype(np.float32)
    # The biggest piece is often only the flight: the shaft barely differs from the board, and the barrel with the point
    # is a piece of its own. So look for the dart's long thin part over all pieces; without one, go by the biggest.
    # A new dart may also push the darts beside it, and then these have changed too. All that could be the dart is kept,
    # the most pixels first; which of them it is shows when the cameras are put together (fusion.py).
    found = [t + np.array([x0c, y0c], np.float32) for t in _thin_parts(mask, p)] + [pts]
    seen = [_observe(camera_id, f, area, cal, p) for f in found]
    off = _offset(ref.small, cur.small)
    for o in seen:
        o.tips = [_point_end(ref.full, cur.full, off, o.pixels[k], o.pixels[1 - k], cal, p) for k in (0, 1)]
    seen[0].others = seen[1:]
    return seen[0]


def _observe(camera_id: str, pts: np.ndarray, area: int, cal: CameraCalibration, p: DetectionParams) -> Observation:
    """The ends and the axis of these changed pixels (N x 2, x and y in the picture), on the board."""
    step = max(1, len(pts) // 4000)                  # a fit over every pixel of a big blob adds nothing but time
    vx, vy, x0, y0 = (float(v) for v in cv2.fitLine(pts[::step], cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    proj = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
    ends = [tuple(pts[int(np.argmin(proj))]), tuple(pts[int(np.argmax(proj))])]
    ends = [(e[0] + (o[0] - e[0]) * p.tip_inset_px / max(1e-6, float(np.hypot(o[0] - e[0], o[1] - e[1]))),
             e[1] + (o[1] - e[1]) * p.tip_inset_px / max(1e-6, float(np.hypot(o[0] - e[0], o[1] - e[1]))))
            for e, o in ((ends[0], ends[1]), (ends[1], ends[0]))]
    ends.sort(key=lambda e: -e[1])                                   # lower end in the image first
    # Both ends stay candidates. Which one touches the board is decided by the cameras agreeing (fusion.py):
    # a test against the board's outline in the image is not reliable, because from the side the dart's
    # tail also projects over the board face.
    # The dart's axis. Seen from any camera, the axis is a line in the picture, and that line carried to the board
    # plane passes through the point where the dart sticks in, whether or not the steel point itself can be seen
    # (a black point on a black segment cannot). Fitted on the slim part of the blob: the flight is wide and can be bent.
    axis = _axis(pts, (vx, vy, x0, y0))
    a1 = cal.to_board(axis[2] - 60.0 * axis[0], axis[3] - 60.0 * axis[1])
    a2 = cal.to_board(axis[2] + 60.0 * axis[0], axis[3] + 60.0 * axis[1])
    return Observation(camera_id, [cal.to_board(float(e[0]), float(e[1])) for e in ends], float(area),
                       [(float(e[0]), float(e[1])) for e in ends], (a1, a2))


def _point_end(ref: np.ndarray, cur: np.ndarray, off: int, end: tuple, other: tuple, cal: CameraCalibration, p: DetectionParams) -> tuple:
    """Where the dart really ends past `end`, as (x, y, mm per pixel) on the board.

    A black point on a black segment differs too little for the changed mask. Along the dart's own line, averaged over the
    point's width and compared with the board on both sides of it, it does show."""
    e, o = np.array(end, float), np.array(other, float)
    u = (e - o) / max(1e-6, float(np.hypot(*(e - o))))
    along = np.arange(p.tip_inset_px - 12.0, p.tip_inset_px + 61.0)      # from just inside the seen end outwards
    across = np.arange(-9.0, 9.5, 0.5)
    mx = (e[0] + along[None] * u[0] - across[:, None] * u[1]).astype(np.float32)
    my = (e[1] + along[None] * u[1] + across[:, None] * u[0]).astype(np.float32)
    d = cv2.remap(cur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    d -= cv2.remap(ref, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) + off
    line = d[np.abs(across) <= 1.5].mean(axis=0) - np.median(d[np.abs(across) >= 5.0], axis=0)
    level = np.abs(cv2.GaussianBlur(line[None], (5, 1), 0)[0])
    on = level > p.point_level
    last = 12                                                          # the seen end itself
    for i in range(len(on)):
        if on[i]:
            last = max(last, i)
        elif i - last > p.point_gap_px:
            break
    at = e + u * (along[last] - p.point_inset_px)
    x, y = cal.to_board(float(at[0]), float(at[1]))
    x1, y1 = cal.to_board(float(at[0] - u[0]), float(at[1] - u[1]))
    return x, y, float(np.hypot(x - x1, y - y1))


def _thin_parts(mask: np.ndarray, p: DetectionParams, most: int = 3) -> list[np.ndarray]:
    """The changed pixels along a dart's barrel, shaft and point (N x 2, x and y in the mask), for each dart that shows.

    What is left of the mask when everything wider than a barrel (the flights) is taken out, and of that the pixels on
    the straight line that carries most of it; then the same again with what remains."""
    k = p.barrel_px
    wide = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    wide = cv2.dilate(wide, np.ones((5, 5), np.uint8))                 # with the flight's ragged edge
    ys, xs = np.nonzero((mask > 0) & (wide == 0))
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rng = np.random.default_rng(0)                                     # the same picture always gives the same answer
    parts = []
    while len(parts) < most and len(pts) >= p.thin_min_px:
        some = pts[np.linspace(0, len(pts) - 1, min(len(pts), 500)).astype(int)]
        i, j = rng.integers(0, len(some), (2, 300))
        d = some[j] - some[i]
        n = np.hypot(d[:, 0], d[:, 1])
        ok = n > 25
        if not ok.any():
            break
        a, d = some[i][ok], d[ok] / n[ok, None]
        off = np.abs((some[None, :, 0] - a[:, None, 0]) * d[:, None, 1] - (some[None, :, 1] - a[:, None, 1]) * d[:, None, 0])
        best = int(np.argmax((off < 5.0).sum(axis=1)))
        (ax, ay), (vx, vy) = a[best], d[best]
        near = np.nonzero(np.abs((pts[:, 0] - ax) * vy - (pts[:, 1] - ay) * vx) < 7.0)[0]
        # one stretch: a dart has gaps where it does not show, but not wide ones
        along = (pts[near, 0] - ax) * vx + (pts[near, 1] - ay) * vy
        order = np.argsort(along)
        part = max(np.split(order, np.nonzero(np.diff(along[order]) > p.thin_gap_px)[0] + 1), key=len)
        if len(part) < p.thin_min_px:
            break
        if float(np.ptp(along[part])) >= p.thin_min_len:
            parts.append(pts[near[part]])
        pts = np.delete(pts, near[part], axis=0)
    return parts


def _axis(pts: np.ndarray, first: tuple) -> tuple:
    """(vx, vy, x0, y0) of the dart's axis: the first fit, redone on the pixels where the blob is narrow."""
    vx, vy, x0, y0 = first
    along = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
    across = -(pts[:, 0] - x0) * vy + (pts[:, 1] - y0) * vx
    lo, hi = float(along.min()), float(along.max())
    if hi - lo < 30:
        return first
    bins = np.clip(((along - lo) / (hi - lo) * 24).astype(int), 0, 23)
    top = np.full(24, -np.inf); bot = np.full(24, np.inf)
    np.maximum.at(top, bins, across); np.minimum.at(bot, bins, across)
    width = np.where(np.isfinite(top), top - bot, np.inf)
    slim = width <= max(6.0, 1.6 * float(np.median(width[np.isfinite(width)])))
    keep = slim[bins]
    if keep.sum() < 40:
        return first
    sel = pts[keep]
    sel = sel[:: max(1, len(sel) // 2500)]
    vx2, vy2, x2, y2 = (float(v) for v in cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    return vx2, vy2, x2, y2
