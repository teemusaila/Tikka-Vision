"""Live calibration: many small measurements during play instead of one.

One automatic calibration jitters by a few tenths of a millimetre (sensor noise moves the ring edges), and cameras
creep a little over days. While the board is empty, lit and calm the engine measures one camera every few seconds;
this class collects those measurements and says when their median is worth taking over. Measurements are absolute
(each is a complete calibration of its own), so applying one never adds up errors. No clock and no cameras here.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from . import board
from .calibration import CameraCalibration

GRID = np.array([board.point_at(r, a) for r in (6.0, 60.0, 103.0, 166.0) for a in range(0, 360, 30)], np.float64)


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


class LiveCalibrator:
    def __init__(self, window: int = 24, minimum: int = 8, apply_mm: float = 0.3, jump_mm: float = 1.5, max_mm: float = 25.0):
        self.window, self.minimum = window, minimum
        self.apply_mm = apply_mm             # smaller differences are left alone: that is noise
        self.jump_mm = jump_mm               # several measurements in a row this far off: the camera was knocked
        self.max_mm = max_mm                 # never further than this from the last full calibration
        self._seen: dict[str, deque] = {}    # camera -> where the board's grid points are in the picture (pixels)
        self.status: dict[str, dict] = {}

    def clear(self) -> None:
        """A full calibration was made (or the board's turn was set): start over from it."""
        self._seen.clear(); self.status.clear()

    def add(self, active: CameraCalibration, measured: CameraCalibration) -> CameraCalibration | None:
        """Take one measurement. Returns the calibration to use from now on, or None to keep the active one."""
        cid = active.camera_id
        # H_base stays what the last full calibration found (its reference picture belongs to it), also across restarts.
        base = active.H_base if active.H_base is not None else active.H
        seen = self._seen.setdefault(cid, deque(maxlen=self.window))
        seen.append(_project(np.linalg.inv(measured.H), GRID))
        mm = lambda px: _project(active.H, px)
        gap = lambda a, b: float(np.linalg.norm(a - b, axis=1).mean())
        if len(seen) > 4:                    # knocked: the newest four agree with each other, not with the ones before
            new, old = [mm(p) for p in list(seen)[-4:]], np.median([mm(p) for p in list(seen)[:-4]], axis=0)
            mid = np.median(new, axis=0)
            if all(gap(p, mid) < 1.0 for p in new) and gap(mid, old) > self.jump_mm:
                for _ in range(len(seen) - 4):
                    seen.popleft()
        px = np.median(np.array(seen), axis=0)
        drift = gap(mm(px), GRID)
        st = self.status[cid] = {"measurements": len(seen), "drift_mm": round(drift, 2),
                                 "jitter_mm": round(float(np.mean([gap(mm(p), mm(px)) for p in seen])), 2),
                                 "corrected_mm": round(gap(_project(base, px), _project(active.H, px)), 2), "message": "ok"}
        if len(seen) < self.minimum:
            st["message"] = "collecting"
            return None
        if drift < self.apply_mm:
            return None
        moved = gap(_project(base, px), GRID)
        if moved > self.max_mm:
            st["message"] = f"the camera has moved {moved:.0f} mm since it was calibrated: calibrate it again"
            return None
        H, _ = cv2.findHomography(px, GRID, 0)
        if H is None or not math.isfinite(float(np.abs(H).sum())):
            return None
        H = H / H[2, 2]
        st.update(drift_mm=0.0, corrected_mm=round(moved, 2))
        return CameraCalibration(cid, active.size, H, active.image_points, active.board_points, measured.error_mm, active.created,
                                 active.reference, base.copy(), active.method, {**active.meta, "live_mm": round(moved, 2)})
