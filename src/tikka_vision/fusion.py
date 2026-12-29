"""Combining what several cameras saw into one dart position."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .detection import Observation


@dataclass
class Fused:
    x: float
    y: float
    spread: float            # largest distance between the cameras' estimates (mm); small = they agree
    cameras: list[str]
    used: list = field(default_factory=list, repr=False)     # the observations it was made of


def _best_combo(obs: list[Observation]):
    best, best_spread = None, math.inf
    for combo in itertools.product(*[o.candidates for o in obs]):
        spread = max((math.dist(a, b) for a, b in itertools.combinations(combo, 2)), default=0.0)
        if spread < best_spread - 1e-9:
            best, best_spread = combo, spread
    return best, best_spread


def fuse(observations: list[Observation], agree_mm: float = 30.0, min_cameras: int = 2, max_radius_mm: float = 200.0) -> Fused | None:
    """Pick the tip end per camera so that the cameras agree best, then average them.

    A camera whose blob has two possible tip ends contributes both; the right pair of choices is the
    one where the cameras' board coordinates land closest together. The largest group of cameras that
    agree within agree_mm wins, so one camera that saw something else (a dart hidden behind another
    dart, a smeared blob) is outvoted. With a single camera there is nothing to compare and the first
    (lower) candidate is used.
    """
    # A tip cannot be off the board: an end that maps farther out than that is the dart's tail (or a clipped
    # blob). Drop such candidates, and a camera with none left.
    kept = []
    for o in observations:
        idx = [k for k, c in enumerate(o.candidates) if math.hypot(*c) <= max_radius_mm]
        if idx:
            kept.append(Observation(o.camera_id, [o.candidates[k] for k in idx], o.area,
                                    [o.pixels[k] for k in idx] if o.pixels else None))
    observations = kept
    if not observations:
        return None
    if len(observations) == 1:
        x, y = observations[0].candidates[0]
        return Fused(x, y, 0.0, [observations[0].camera_id])
    n = len(observations)
    pick = None
    for size in range(n, max(min_cameras, 2) - 1, -1):
        found = None
        for subset in itertools.combinations(observations, size):
            combo, spread = _best_combo(list(subset))
            if spread <= agree_mm and (found is None or spread < found[2]):
                found = (subset, combo, spread)
        if found:
            pick = found
            break
    if pick is None:                      # nobody agrees: take the closest pair
        for subset in itertools.combinations(observations, 2):
            combo, spread = _best_combo(list(subset))
            if pick is None or spread < pick[2]:
                pick = (subset, combo, spread)
    subset, combo, spread = pick
    pts = np.array(combo, dtype=float)
    x, y = np.median(pts, axis=0) if len(pts) > 2 else pts.mean(axis=0)
    return Fused(float(x), float(y), float(spread), [o.camera_id for o in subset])


def _line_normal(line):
    (x1, y1), (x2, y2) = line
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy)
    return (-dy / n, dx / n), (x1, y1)


def _meet(lines) -> tuple[float, float] | None:
    """The point nearest to all the lines (least squares); None when they are parallel."""
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for line in lines:
        (nx, ny), (px, py) = _line_normal(line)
        A += np.outer([nx, ny], [nx, ny])
        b += np.array([nx, ny]) * (nx * px + ny * py)
    if abs(np.linalg.det(A)) < 1e-4:
        return None
    x, y = np.linalg.solve(A, b)
    return float(x), float(y)


def _off(line, pt) -> float:
    (nx, ny), (px, py) = _line_normal(line)
    return abs(nx * (pt[0] - px) + ny * (pt[1] - py))


POINT_WEIGHT = 0.5        # how much a seen point end says along the dart, against the axis line across it
POINT_NEAR_PX = 12.0      # a point end farther than this from where the lines cross was not the point


def _with_points(pt, sub: list[Observation], weight: float = POINT_WEIGHT):
    """The crossing of the axis lines, refined by the ends of the steel point where a camera sees them: (place, those ends)."""
    A, b, seen = np.zeros((2, 2)), np.zeros(2), []
    for o in sub:
        n, on = (np.array(v) for v in _line_normal(o.line))
        A += np.outer(n, n)
        b += n * (n @ on)
        d = np.array([n[1], -n[0]])                             # along the dart
        near = [(abs(d @ (np.array(t[:2]) - pt)) / max(t[2], 1e-6), t) for t in o.tips]
        if near and min(near)[0] <= POINT_NEAR_PX:
            t = min(near)[1]
            fade = (1.0 - (min(near)[0] / POINT_NEAR_PX) ** 2) ** 2       # no jump where a point stops counting
            w = fade * weight / max(t[2], 0.3) ** 2
            A += w * np.outer(d, d)
            b += w * d * (d @ np.array(t[:2]))
            seen.append(t[:2])
    x, y = np.linalg.solve(A, b)
    return (float(x), float(y)), seen


def fuse_axes(observations: list[Observation], max_radius_mm: float = 200.0, agree_mm: float = 6.0,
              reach_mm: float = 100.0) -> Fused | None:
    """The dart's place: where the axis lines cross (see _choose), refined by the steel points the cameras see."""
    f = _choose(observations, max_radius_mm, agree_mm, reach_mm)
    if f is None:
        return None
    # Three lines that cross in one place are as good as it gets. The less they do, the more the seen points help.
    trust = min(1.0, f.spread / 2.0) if len(f.used) > 2 else 1.0
    (x, y), seen = _with_points((f.x, f.y), f.used, POINT_WEIGHT * trust)
    f.x, f.y = x, y
    if len(f.used) == 2 and len(seen) == 2:
        # Both cameras see the point end, so they can be checked against each other. That the third one is blocked, and
        # shows something else, then says nothing against them.
        f.spread = min(f.spread, 2.0 * math.dist(*seen))
    return f


def _choose(observations: list[Observation], max_radius_mm: float, agree_mm: float, reach_mm: float) -> Fused | None:
    """Where the darts' axis lines cross on the board: the tip, even when the steel point cannot be seen.

    Each camera sees the dart's axis as a line; on the board plane the lines from different cameras all pass through
    the place where the dart sticks in. Three cameras 120 degrees apart cross at wide angles. A camera whose line
    passes far from where the others cross (a merged or cut blob) is left out. The answer must lie near the tip end
    some camera saw (within reach_mm beyond it), else it is not believed and None is returned.
    Seen from the side, the barrel projects onto the board well behind the point: when a black point cannot be seen the
    nearest end is 70 to 80 mm off on real pictures, so the reach is more than a dart's point is long.
    """
    obs = [o for o in observations if o.line is not None]
    if len(obs) < 2:
        return None
    first = _cross(obs, max_radius_mm, agree_mm, reach_mm)
    if len(obs) < 3 or not any(o.others for o in obs):
        return first
    whole = _cross([o.others[-1] if o.others else o for o in obs], max_radius_mm, agree_mm, reach_mm)
    if (first is not None and whole is not None and len(first.cameras) == len(whole.cameras) == 3
            and whole.spread < first.spread and math.dist((first.x, first.y), (whole.x, whole.y)) <= 4.0):
        first = whole                # the same place, from the whole blobs: whichever way the cameras agree better
    near = None                      # how far from the first answer another one may be; None: anywhere
    if first is not None:
        if len(first.cameras) > 2 and first.spread <= agree_mm / 2:
            return first
        at = (first.x, first.y)
        ends = [min(math.dist(at, c) for c in o.candidates) for o in obs if o.camera_id in first.cameras]
        if len(first.cameras) > 2 or max(ends) <= 20.0:      # well supported: two cameras saw the dart end just there
            near = 15.0
    # The cameras do not agree: one of them may have taken a pushed older dart, or a flight, for the new dart. Go through
    # what else each of them saw, the likeliest first, for a choice on which all agree closely.
    ranked = [[(k, q) for k, q in enumerate([o, *o.others]) if q.line is not None] for o in obs]
    for combo in sorted(itertools.product(*ranked), key=lambda c: sum(k for k, _ in c)):
        sub = [q for _, q in combo]
        pt = _meet([q.line for q in sub])
        if pt is None or math.hypot(*pt) > max_radius_mm:
            continue
        worst = max(_off(q.line, pt) for q in sub)
        ends = sorted(min(math.dist(pt, c) for c in q.candidates) for q in sub)
        if near is not None and math.dist(pt, at) > near and (len(first.cameras) > 2 or ends[1] > 20.0):
            continue                                         # two ends and a third line there outdo two ends
        if 2.0 * worst <= (agree_mm if near is None else agree_mm / 2) and ends[1] <= reach_mm and ends[-1] <= 2 * reach_mm:   # one may see little of the dart
            return Fused(pt[0], pt[1], 2.0 * worst, [q.camera_id for q in sub], sub)
    return first


def _cross(obs: list[Observation], max_radius_mm: float, agree_mm: float, reach_mm: float) -> Fused | None:
    """fuse_axes for one line per camera."""
    best = None
    subsets = [obs] + ([list(c) for c in itertools.combinations(obs, 2)] if len(obs) > 2 else [])
    for sub in subsets:
        pt = _meet([o.line for o in sub])
        if pt is None or math.hypot(*pt) > max_radius_mm:
            continue
        worst = max(_off(o.line, pt) for o in sub)
        # how well the cameras' seen ends support it: the nearest end of each camera, the closest of those
        support = min(min(math.dist(pt, c) for c in o.candidates) for o in sub)
        if support > reach_mm:
            continue
        if len(sub) > 2 and worst > agree_mm:
            continue                                   # the three do not cross in one place: try the pairs
        others = [o for o in obs if o not in sub]
        # Any two lines cross somewhere. The two that saw the same dart cross where both of them saw it end.
        both = max(min(math.dist(pt, c) for c in o.candidates) for o in sub)
        score = (0 if len(sub) > 2 else 1, both + sum(_off(o.line, pt) for o in others) if len(sub) < 3 else 0.0, support)
        if best is None or score < best[0]:
            best = (score, pt, worst, sub)
    if best is None:
        return None
    _, pt, worst, sub = best
    spread = max([2.0 * worst] + [2.0 * _off(o.line, pt) for o in obs if o not in sub]) if len(obs) > 2 else 2.0 * worst
    return Fused(pt[0], pt[1], float(spread), [o.camera_id for o in sub], list(sub))
