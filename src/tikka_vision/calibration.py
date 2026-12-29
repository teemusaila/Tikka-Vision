"""Camera calibration: a homography from each camera's image to the board plane.

A camera looks at the board from the side, so the board face is strongly foreshortened. Knowing where
a few wire crossings are in the image (reference points with known board coordinates) fixes the
homography H that maps any image pixel on the board face to board millimetres. A dart tip lies on
the board face, so its pixel maps to where it scored. Several cameras are combined in fusion.py.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import board


@dataclass
class CameraCalibration:
    camera_id: str
    size: tuple[int, int]                    # (width, height) the points were clicked at
    H: np.ndarray                            # 3x3, image pixel -> board mm
    image_points: list[tuple[float, float]] = field(default_factory=list)
    board_points: list[tuple[float, float]] = field(default_factory=list)
    error_mm: float = 0.0                    # RMS error of the reference points
    created: float = field(default_factory=time.time)
    reference: str = ""                      # file name of the empty-board image used for drift checks
    H_base: np.ndarray | None = None         # H as first calibrated; drift corrections are always relative to it
    method: str = "points"                   # "points" (clicked) or "auto" (found from the board's rings)
    meta: dict = field(default_factory=dict) # e.g. camera azimuth, focal length and fit quality from auto-calibration

    def to_board(self, px: float, py: float) -> tuple[float, float]:
        return apply_h(self.H, px, py)

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return apply_h(np.linalg.inv(self.H), x, y)

    def to_json(self) -> dict:
        return {
            "camera_id": self.camera_id, "size": list(self.size), "H": self.H.tolist(),
            "image_points": [list(p) for p in self.image_points], "board_points": [list(p) for p in self.board_points],
            "error_mm": self.error_mm, "created": self.created, "reference": self.reference,
            "H_base": None if self.H_base is None else self.H_base.tolist(),
            "method": self.method, "meta": self.meta,
        }

    @staticmethod
    def from_json(d: dict) -> "CameraCalibration":
        return CameraCalibration(
            d["camera_id"], tuple(d["size"]), np.array(d["H"], dtype=np.float64),
            [tuple(p) for p in d.get("image_points", [])], [tuple(p) for p in d.get("board_points", [])],
            float(d.get("error_mm", 0.0)), float(d.get("created", 0.0)), d.get("reference", ""),
            None if d.get("H_base") is None else np.array(d["H_base"], dtype=np.float64),
            d.get("method", "points"), d.get("meta", {}),
        )


def apply_h(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    v = H @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def fit(camera_id: str, size: tuple[int, int], image_points, board_points) -> CameraCalibration:
    """Fit the image -> board homography from at least four point pairs."""
    if len(image_points) != len(board_points) or len(image_points) < 4:
        raise ValueError("need at least four matching points")
    src = np.array(image_points, dtype=np.float64)
    dst = np.array(board_points, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)          # least squares over all points
    if H is None:
        raise ValueError("the points do not define a homography (are they collinear?)")
    err = [math.dist(apply_h(H, *s), tuple(d)) for s, d in zip(src, dst)]
    return CameraCalibration(camera_id, tuple(size), H, [tuple(p) for p in image_points],
                             [tuple(p) for p in board_points], float(np.sqrt(np.mean(np.square(err)))), H_base=H.copy())


class CalibrationStore:
    """All cameras' calibrations in one JSON file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, CameraCalibration]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text())
        return {c["camera_id"]: CameraCalibration.from_json(c) for c in data.get("cameras", [])}

    def save(self, cals: dict[str, CameraCalibration]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "cameras": [c.to_json() for c in cals.values()]}, indent=2))
        tmp.replace(self.path)

    def update(self, cal: CameraCalibration) -> None:
        cals = self.load()
        cals[cal.camera_id] = cal
        self.save(cals)


def refine_with_reference(ref_gray: np.ndarray, cur_gray: np.ndarray, cal: CameraCalibration,
                          iterations: int = 100, eps: float = 1e-5):
    """Re-align a calibration after the camera or board moved a little.

    ref_gray is the empty-board image the calibration was made on, cur_gray a fresh one. The warp
    that aligns them (ECC, homography model) is folded into the original H (H_base), so repeating the
    check on every boot never accumulates error. Returns (new calibration, shift in
    pixels at the image centre, ok). ok is False when the images could not be aligned, and then the
    old calibration is returned unchanged.
    """
    a = cv2.GaussianBlur(ref_gray, (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(cur_gray, (5, 5), 0).astype(np.float32)
    W = np.eye(3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(a, b, W, cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps), None, 5)
    except cv2.error:
        return cal, 0.0, False
    # p_cur = W p_ref  =>  a pixel of the new image maps to the board as H (W^-1 p_cur)
    Wd = W.astype(np.float64)
    base = cal.H_base if cal.H_base is not None else cal.H
    new_H = base @ np.linalg.inv(Wd)
    h, w = ref_gray.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    nx, ny = apply_h(Wd, cx, cy)
    shift = math.hypot(nx - cx, ny - cy)
    out = CameraCalibration(cal.camera_id, cal.size, new_H / new_H[2, 2], cal.image_points, cal.board_points,
                            cal.error_mm, time.time(), cal.reference, base, cal.method, dict(cal.meta))
    return out, shift, True


def calibrate_interactive(frame: np.ndarray, camera_id: str, points=None) -> CameraCalibration | None:
    """Click the reference points in a window. Needs opencv-python (not the headless build).

    Click each requested wire crossing, Backspace undoes the last click, Enter accepts once all are
    placed, Esc cancels.
    """
    points = points or board.reference_points()
    clicks: list[tuple[float, float]] = []
    title = f"Calibrate {camera_id}"
    view = frame.copy()

    def draw():
        img = view.copy()
        for i, (px, py) in enumerate(clicks):
            cv2.circle(img, (int(px), int(py)), 5, (0, 229, 255), -1)
            cv2.putText(img, str(i + 1), (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 229, 255), 2)
        msg = (f"Click {len(clicks) + 1}/{len(points)}: {points[len(clicks)][0]}" if len(clicks) < len(points)
               else "All points placed. Enter = save, Backspace = undo, Esc = cancel")
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(img, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(title, img)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(points):
            clicks.append((float(x), float(y)))
            draw()

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    draw()
    result = None
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == 27:
            break
        if key in (8, 127) and clicks:
            clicks.pop()
            draw()
        if key in (10, 13) and len(clicks) == len(points):
            h, w = frame.shape[:2]
            result = fit(camera_id, (w, h), clicks, [p for _, p in points])
            break
    cv2.destroyWindow(title)
    return result
