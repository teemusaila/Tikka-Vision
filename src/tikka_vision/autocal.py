"""Automatic calibration: find the board in a picture and work out the camera's homography.

No clicking. The red and green rings are the most reliable thing on a dartboard: the outer edges of
the double ring (radius 170 mm) and the treble ring (107 mm) are two concentric circles on the board
plane, which a camera sees as two concentric ellipses. Fitting a camera pose (focal length, rotation,
position) so that both ellipses come out as circles of the right size gives the homography.

Two things the rings cannot tell, and what resolves them:

* The rings are the same in every direction, so the turn of the board about its centre is unknown.
  The red/green pattern of the double ring repeats every 36 degrees, so the pattern fixes the turn
  except for a multiple of 36 degrees. A hint of where the camera stands (its azimuth: degrees
  clockwise from the 20, as seen from above) picks the right multiple, and so does a previous
  calibration of the same camera.
* The camera's height and focal length trade off against each other only weakly because there are
  two circles; the fit gets both, and `meta` records them.

Works on an empty board with the lights on. Tested on the simulator; real boards differ in colour
and wear, so `AutoParams` exposes the thresholds.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import board
from .calibration import CameraCalibration, apply_h
from .numbers import _wrap, number_votes, number_widths, read_orientation          # noqa: F401  (re-exported)
from .pose import (_K, _focal_from_h, azimuth_of, closed_form_h, pose_from_h, rot_cw,   # noqa: F401
                   solve_pose)
from .rings import AutoParams, _ellipse_distance, bull_offset, ellipse_points, find_rings, ring_mask   # noqa: F401


@dataclass
class AutoResult:
    ok: bool
    message: str
    cal: CameraCalibration | None = None
    azimuth: float | None = None      # where the camera stands, degrees clockwise from the 20
    elevation: float | None = None    # degrees above the board plane
    focal: float | None = None        # pixels
    rms_mm: float = 0.0
    match: float = 0.0
    candidates: list = field(default_factory=list)   # azimuth-ambiguous rotations (degrees) when no hint was given


# ---------- the turn of the board from the ring colours (modulo 36 degrees)
def _expected_sign(theta_deg: np.ndarray) -> np.ndarray:
    """+1 where the double ring is red (even sectors counted from the 20), -1 where it is green."""
    k = np.floor(((theta_deg + 9.0) % 360.0) / 18.0).astype(int)
    return np.where(k % 2 == 0, 1.0, -1.0)


def _measured_colour(bgr: np.ndarray, Hb2i: np.ndarray, radii, thetas: np.ndarray) -> np.ndarray:
    """Red-versus-green balance (+1 red, -1 green) of the double ring at each angle."""
    h, w = bgr.shape[:2]
    blur = cv2.GaussianBlur(bgr, (3, 3), 0).astype(np.float32)
    acc = np.zeros(len(thetas))
    for r in radii:
        pts = np.array([board.point_at(r, t) for t in thetas])
        v = (Hb2i @ np.column_stack([pts, np.ones(len(pts))]).T).T
        xy = v[:, :2] / v[:, 2:3]
        xi = np.clip(np.rint(xy[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(xy[:, 1]).astype(int), 0, h - 1)
        px = blur[yi, xi]
        red, green = px[:, 2], px[:, 1]
        acc += (red - green) / (red + green + 20.0)
    return acc / len(radii)


def _phase(bgr: np.ndarray, Hb2i: np.ndarray, p: AutoParams):
    """Turn (degrees, within +-18) that makes the measured colours fit the red/green pattern, and how well.

    The pattern repeats every 36 degrees, so this is the turn modulo 36. The peak of the correlation is
    refined to a fraction of a degree: at the double ring 1 degree is 3 mm.
    """
    thetas = np.arange(0.0, 360.0, 0.5)
    meas = _measured_colour(bgr, Hb2i, p.pattern_radii, thetas)
    es = np.arange(-18.0, 18.0, 0.25)
    corr = np.array([float(np.mean(meas * _expected_sign(thetas + e))) for e in es])
    k = int(np.argmax(corr))
    if 0 < k < len(es) - 1:                                  # parabola through the peak
        a, b, c = corr[k - 1], corr[k], corr[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        best_e = float(es[k] + shift * 0.25)
    else:
        best_e = float(es[k])
    match = float(np.mean(np.sign(meas) == _expected_sign(thetas + best_e)))
    return best_e, match


# ---------- the whole thing
@dataclass
class Analysis:
    """What one picture says about its camera, before the board's turn is decided."""
    ok: bool
    message: str = ""
    size: tuple = (0, 0)
    Hb2i: np.ndarray | None = None    # board -> image, in an arbitrary turn of the board
    focal: float = 0.0
    azimuth: float = 0.0              # in that arbitrary turn
    elevation: float = 0.0
    rms_mm: float = 0.0
    phase: float = 0.0                # turn (within +-18 degrees) that makes the red/green pattern fit
    match: float = 0.0


def analyze(frame: np.ndarray, params: AutoParams | None = None) -> Analysis:
    p = params or AutoParams()
    h, w = frame.shape[:2]
    try:
        e1, e2 = find_rings(frame, p)
        Hb2i, focal, C, rms = solve_pose(e1, e2, (w, h), p.ring_r1, p.ring_r2)
    except ValueError as e:
        return Analysis(False, str(e))
    az = azimuth_of(C)
    elev = math.degrees(math.atan2(C[2], math.hypot(C[0], C[1])))
    if rms > p.max_rms_mm:
        return Analysis(False, f"the rings do not fit a circle on a plane well enough ({rms:.1f} mm)")
    e0, score = _phase(frame, Hb2i, p)
    if score < p.min_match:
        return Analysis(False, f"the red/green ring pattern only matches {score:.0%}; is the board empty and well lit?")
    return Analysis(True, "ok", (w, h), Hb2i, focal, az, elev, rms, e0, score)


def finalize(camera_id: str, an: Analysis, psi: float, p: AutoParams | None = None, meta_extra: dict | None = None) -> AutoResult:
    """The calibration for the board turned clockwise by psi (degrees) from the arbitrary turn."""
    Hfinal = an.Hb2i @ np.linalg.inv(rot_cw(psi))
    H = np.linalg.inv(Hfinal)
    H = H / H[2, 2]
    az = (an.azimuth + psi) % 360.0
    meta = {"azimuth": az, "elevation": an.elevation, "focal_px": an.focal, "ring_rms_mm": an.rms_mm, "pattern_match": an.match}
    meta.update(meta_extra or {})
    cal = CameraCalibration(camera_id, an.size, H, error_mm=float(an.rms_mm), H_base=H.copy(), method="auto", meta=meta)
    return AutoResult(True, "ok", cal, az, an.elevation, an.focal, float(an.rms_mm), float(an.match))


def _fail(an: Analysis, message: str | None = None) -> AutoResult:
    return AutoResult(False, message or an.message, azimuth=an.azimuth or None, elevation=an.elevation or None,
                      focal=an.focal or None, rms_mm=an.rms_mm, match=an.match)


def _checked(res: AutoResult, frame: np.ndarray, p: AutoParams | None) -> AutoResult:
    """The independent check: with the finished calibration, the bull must be at the middle of the board."""
    if not res.ok:
        return res
    p = p or AutoParams()
    off = bull_offset(frame, res.cal.H, p)
    if off is None:
        return res
    res.cal.meta["bull_mm"] = round(off, 2)
    if off > p.max_bull_mm:
        return AutoResult(False, f"the calibration puts the bull {off:.0f} mm from the middle of the board: not trusted",
                          azimuth=res.azimuth, elevation=res.elevation, focal=res.focal, rms_mm=res.rms_mm, match=res.match)
    return res


def _psi_for_hint(an: Analysis, hint: float) -> float:
    """The turn (phase + a multiple of 36 degrees) that puts the camera's azimuth nearest the hint."""
    best = min(range(10), key=lambda k: abs(_wrap(an.azimuth + an.phase + 36.0 * k - hint)))
    return an.phase + 36.0 * best


def autocalibrate(frame: np.ndarray, camera_id: str, azimuth_hint: float | None = None,
                  prior: CameraCalibration | None = None, params: AutoParams | None = None) -> AutoResult:
    """Calibrate one camera from a picture of the empty board.

    azimuth_hint is where the camera stands, degrees clockwise from the 20 as seen from above (to within
    +-18). A previous calibration (prior) of the same camera supplies it when no hint is given.
    """
    an = analyze(frame, params)
    if not an.ok:
        return _fail(an)
    if azimuth_hint is None and prior is not None:
        azimuth_hint = prior_azimuth(prior)
    if azimuth_hint is None:
        first = finalize(camera_id, an, an.phase, params)           # the turn from the ring colours alone, modulo 36 degrees
        g, info = read_orientation({camera_id: frame}, {camera_id: first.cal}, params)
        if g is not None:
            cal = turn_calibrations({camera_id: first.cal}, 36.0 * g, "numbers")[camera_id]
            cal.meta.update(number_match=round(info["best"], 3), number_margin=round(info["margin"], 3), labels_read=info["labels_read"])
            return _checked(AutoResult(True, "ok", cal, cal.meta["azimuth"], an.elevation, an.focal, an.rms_mm, an.match), frame, params)
        return AutoResult(False, "give the camera's azimuth (degrees clockwise from the 20, as seen from above) to resolve the board's turn",
                          azimuth=an.azimuth, elevation=an.elevation, focal=an.focal, rms_mm=an.rms_mm, match=an.match,
                          candidates=[an.phase + 36.0 * k for k in range(10)])
    return _checked(finalize(camera_id, an, _psi_for_hint(an, azimuth_hint), params), frame, params)


def ring_cost(azimuths: list[float], spacing: float) -> float:
    """How far a set of camera azimuths is from an evenly spaced ring (worst pair, degrees)."""
    n = max(2, round(360.0 / spacing))
    worst = 0.0
    for i in range(len(azimuths)):
        for j in range(i + 1, len(azimuths)):
            d = (azimuths[j] - azimuths[i]) % 360.0
            worst = max(worst, min(abs(_wrap(d - m * spacing)) for m in range(1, n)))
    return worst


def autocalibrate_ring(frames: dict[str, np.ndarray], spacing: float = 120.0, hints: dict[str, float] | None = None,
                       priors: dict[str, CameraCalibration] | None = None, params: AutoParams | None = None,
                       tolerance: float = 10.0, margin: float = 12.0) -> dict[str, AutoResult]:
    """Calibrate cameras that stand evenly around the board (e.g. three, 120 degrees apart).

    Each picture fixes its camera's board turn only modulo 36 degrees. Knowing the cameras are `spacing`
    degrees apart fixes the turns relative to each other, with no hint at all. What stays open is the turn
    of the whole ring (10 possibilities): a hint or a previous calibration for any one camera closes it, and
    otherwise the results carry meta["needs_orientation"] and one dart at the 20 settles it (engine.orient).
    """
    hints, priors = dict(hints or {}), priors or {}
    analyses = {cid: analyze(f, params) for cid, f in frames.items()}
    out: dict[str, AutoResult] = {cid: _fail(a) for cid, a in analyses.items() if not a.ok}
    good = {cid: a for cid, a in analyses.items() if a.ok}
    fixed: dict[str, float] = {}                         # camera -> chosen turn
    for cid, a in good.items():
        h = hints.get(cid)
        if h is None and cid in priors:
            h = prior_azimuth(priors[cid])
        if h is not None:
            fixed[cid] = _psi_for_hint(a, h)
    free = [c for c in good if c not in fixed]
    needs_orientation = False
    if free and len(good) >= 2:
        anchor = {c: (good[c].azimuth + fixed[c]) % 360.0 for c in fixed}
        if not anchor:                                   # nothing absolute: fix the first camera's turn arbitrarily
            first = free[0]
            fixed[first] = good[first].phase
            anchor[first] = (good[first].azimuth + good[first].phase) % 360.0
            free = free[1:]
            needs_orientation = True
        scored = []
        for ks in itertools.product(range(10), repeat=len(free)):
            az = dict(anchor)
            for c, k in zip(free, ks):
                az[c] = (good[c].azimuth + good[c].phase + 36.0 * k) % 360.0
            scored.append((ring_cost(list(az.values()), spacing), ks))
        scored.sort()
        best = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 360.0
        # Turns come in steps of 36 degrees, so a ring that is not really even could be mistaken for one:
        # demand a clear winner, not just a good fit.
        if best[0] <= tolerance and runner_up - best[0] >= margin:
            for c, k in zip(free, best[1]):
                fixed[c] = good[c].phase + 36.0 * k
        else:
            why = (f"the cameras do not stand {spacing:g} degrees apart as configured (best fit is off by {best[0]:.0f} degrees)"
                   if best[0] > tolerance else "the camera positions fit more than one way; give an azimuth for one camera")
            for c in free:
                out[c] = _fail(good[c], why)
    elif free:
        for c in free:
            out[c] = AutoResult(False, "give the camera's azimuth to resolve the board's turn", azimuth=good[c].azimuth)
    for cid, psi in fixed.items():
        res = finalize(cid, good[cid], psi, params, {"needs_orientation": True} if needs_orientation else None)
        out[cid] = res
    if needs_orientation and all(r.ok for r in out.values()) and len(out) == len(frames):
        # The printed numbers say which way the whole ring is turned.
        g, info = read_orientation(frames, {c: r.cal for c, r in out.items()}, params)
        if g is not None:
            turned = turn_calibrations({c: r.cal for c, r in out.items()}, 36.0 * g, "numbers")
            for c, cal in turned.items():
                cal.meta.update(number_match=round(info["best"], 3), number_margin=round(info["margin"], 3), labels_read=info["labels_read"])
                out[c] = AutoResult(True, "ok", cal, cal.meta["azimuth"], out[c].elevation, out[c].focal, out[c].rms_mm, out[c].match)
    return {c: _checked(r, frames[c], params) for c, r in out.items()}


def turn_calibrations(cals: dict[str, CameraCalibration], psi: float, how: str = "") -> dict[str, CameraCalibration]:
    """The same calibrations with the board turned clockwise by psi degrees (the same turn for every camera)."""
    out = {}
    for cid, c in cals.items():
        H = rot_cw(psi) @ c.H
        H = H / H[2, 2]
        meta = {**c.meta, "needs_orientation": False}
        if how:
            meta["orientation"] = how
        if "azimuth" in meta:
            meta["azimuth"] = (meta["azimuth"] + psi) % 360.0
        out[cid] = CameraCalibration(c.camera_id, c.size, H, c.image_points, c.board_points, c.error_mm, c.created, c.reference, H.copy(), c.method, meta)
    return out


def orient(cals: dict[str, CameraCalibration], x: float, y: float, number: int = 20) -> tuple[dict[str, CameraCalibration], float]:
    """Turn a ring-aligned set of calibrations by a multiple of 36 degrees so a dart at board position
    (x, y), in the cameras' current frame, lands in `number`'s segment. Returns (new calibrations, off-centre
    angle in degrees after turning; more than 9 means the dart was not really in that segment)."""
    theta = board.polar(x, y)[1]
    target = board.segment_center(number)
    k = min(range(10), key=lambda k: abs(_wrap(theta + 36.0 * k - target)))
    psi = 36.0 * k
    return turn_calibrations(cals, psi, "dart"), abs(_wrap(theta + psi - target))


def prior_azimuth(cal: CameraCalibration) -> float | None:
    """Where a calibrated camera stands, from its stored homography (needs a focal length: stored or solved)."""
    if "azimuth" in cal.meta:
        return float(cal.meta["azimuth"])
    Hb2i = np.linalg.inv(cal.H)
    f = _focal_from_h(Hb2i, cal.size)
    if f is None:
        return None
    K = _K(f, cal.size)
    G = np.linalg.inv(K) @ Hb2i
    G = G / np.linalg.norm(G[:, 0])
    r1, r2 = G[:, 0], G[:, 1]
    r3 = np.cross(r1, r2)
    R = np.column_stack([r1, r2, r3])
    C = -R.T @ G[:, 2]
    if C[2] < 0:
        R = np.column_stack([-r1, -r2, r3])
        C = -R.T @ (-G[:, 2])
    return azimuth_of(C)
