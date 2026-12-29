"""A synthetic dartboard and cameras, so the whole pipeline can be tested without hardware.

The board is drawn top-down once and warped into each simulated camera. Darts are 3D: the tip sits on
the board plane (z = 0) and the barrel, shaft and flight stand out towards the thrower (+z), so the
cameras see them the way a real camera at the board's edge would.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import board

TEX_SCALE = 2.0          # texture pixels per mm
TEX_HALF = 235.0         # texture covers +-235 mm: the board and the ring of numbers round it
WALL = (62, 66, 70)


def _label(img: np.ndarray, text: str, radius: float, angle: float, c: int, S: float) -> None:
    """A printed number at (radius, angle), turned so its foot points at the middle of the board."""
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.7, 3
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    patch = np.zeros((int(1.6 * max(tw, th)), int(1.6 * max(tw, th))), np.uint8)
    cv2.putText(patch, text, ((patch.shape[1] - tw) // 2, (patch.shape[0] + th) // 2), font, scale, 255, thick, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((patch.shape[1] / 2, patch.shape[0] / 2), -angle, 1.0)      # clockwise by the sector's angle
    rot = cv2.warpAffine(patch, M, patch.shape[::-1])
    x, y = board.point_at(radius, angle)
    cx, cy = int(c + x * S), int(c - y * S)
    h, w = rot.shape
    y0, x0 = cy - h // 2, cx - w // 2
    roi = img[y0:y0 + h, x0:x0 + w]
    mask = rot[..., None].astype(np.float32) / 255.0
    roi[:] = np.clip(roi * (1 - mask) + 235 * mask, 0, 255).astype(np.uint8)


def _board_texture() -> np.ndarray:
    n = int(2 * TEX_HALF * TEX_SCALE)
    c = n // 2
    img = np.full((n, n, 3), WALL, np.uint8)
    S = TEX_SCALE
    cv2.circle(img, (c, c), int(226 * S), (28, 28, 28), -1)                     # the outer ring the numbers sit on
    black, cream = (32, 32, 32), (190, 225, 240)
    red, green = (45, 45, 205), (70, 150, 50)
    for k, number in enumerate(board.ORDER):
        a0, a1 = 18.0 * k - 9.0 - 90.0, 18.0 * k + 9.0 - 90.0                  # image angles, clockwise
        single, ring = (black, red) if k % 2 == 0 else (cream, green)
        for r, col in ((board.R_DOUBLE_OUT, ring), (board.R_DOUBLE_IN, single),
                       (board.R_TREBLE_OUT, ring), (board.R_TREBLE_IN, single)):
            cv2.ellipse(img, (c, c), (int(r * S), int(r * S)), 0, a0, a1, col, -1, cv2.LINE_AA)
        _label(img, str(number), 205.0, 18.0 * k, c, S)
    cv2.circle(img, (c, c), int(board.R_OUTER_BULL * S), green, -1, cv2.LINE_AA)
    cv2.circle(img, (c, c), int(board.R_BULL * S), red, -1, cv2.LINE_AA)
    wire = (150, 155, 160)
    for r in (board.R_DOUBLE_OUT, board.R_DOUBLE_IN, board.R_TREBLE_OUT, board.R_TREBLE_IN, board.R_OUTER_BULL, board.R_BULL):
        cv2.circle(img, (c, c), int(r * S), wire, 1, cv2.LINE_AA)
    for k in range(20):
        x0, y0 = board.point_at(board.R_OUTER_BULL, 18.0 * k + 9.0)
        x1, y1 = board.point_at(board.R_DOUBLE_OUT, 18.0 * k + 9.0)
        cv2.line(img, (int(c + x0 * S), int(c - y0 * S)), (int(c + x1 * S), int(c - y1 * S)), wire, 1, cv2.LINE_AA)
    return img


_TEXTURE = None


def texture() -> np.ndarray:
    global _TEXTURE
    if _TEXTURE is None:
        _TEXTURE = _board_texture()
    return _TEXTURE


@dataclass
class SimCamera:
    camera_id: str
    position: np.ndarray            # world (mm); the board face is z = 0, the thrower is at +z
    size: tuple[int, int] = (1280, 720)
    focal: float = 800.0
    R: np.ndarray = field(init=False)
    t: np.ndarray = field(init=False)
    K: np.ndarray = field(init=False)

    def __post_init__(self):
        f = -self.position / np.linalg.norm(self.position)            # looks at the bull
        up = np.array([0.0, 0.0, 1.0])
        u = up - np.dot(up, f) * f
        u /= np.linalg.norm(u)
        yc = -u
        xc = np.cross(yc, f)
        self.R = np.stack([xc, yc, f])
        self.t = -self.R @ self.position
        w, h = self.size
        self.K = np.array([[self.focal, 0, w / 2], [0, self.focal, h / 2], [0, 0, 1.0]])

    def project(self, pts3: np.ndarray) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.R)
        out, _ = cv2.projectPoints(np.asarray(pts3, np.float64).reshape(-1, 1, 3), rvec, self.t, self.K, None)
        return out.reshape(-1, 2)

    def depth(self, p3: np.ndarray) -> float:
        return float((self.R @ p3 + self.t)[2])

    def board_to_image(self, pts_mm) -> np.ndarray:
        pts = np.array([[x, y, 0.0] for x, y in pts_mm])
        return self.project(pts)


@dataclass
class SimDart:
    tip: tuple[float, float]
    tilt: tuple[float, float]
    roll: float
    flight_color: tuple[int, int, int]


class Scene:
    def __init__(self, n_cameras: int = 3, seed: int = 0, size: tuple[int, int] = (1280, 720),
                 radius: float = 330.0, height: float = 220.0, azimuths: tuple[float, ...] | None = None):
        self.rng = np.random.default_rng(seed)
        az = azimuths or tuple(30.0 + 360.0 * i / n_cameras for i in range(n_cameras))
        self.cameras = [SimCamera(f"cam{i}", np.array([radius * math.sin(math.radians(a)), radius * math.cos(math.radians(a)), height]), size)
                        for i, a in enumerate(az)]
        self.darts: list[SimDart] = []
        self.hand = False
        self.noise = 1.5
        self.gain = 1.0
        self._base: dict[int, np.ndarray] = {}

    # ---- scene control
    def throw(self, x: float, y: float, tilt: tuple[float, float] | None = None) -> SimDart:
        tilt = tilt or tuple(self.rng.uniform(-0.25, 0.25, 2))
        colors = [(40, 40, 230), (230, 90, 30), (40, 200, 230), (60, 200, 60)]
        d = SimDart((x, y), tilt, float(self.rng.uniform(0, math.pi)), colors[int(self.rng.integers(len(colors)))])
        self.darts.append(d)
        return d

    def clear(self) -> None:
        self.darts = []

    # ---- rendering
    def _background(self, cam: SimCamera) -> np.ndarray:
        key = id(cam)
        if key not in self._base:
            tex = texture()
            n = tex.shape[0]
            corners_tex = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
            corners_mm = [(-TEX_HALF, TEX_HALF), (TEX_HALF, TEX_HALF), (TEX_HALF, -TEX_HALF), (-TEX_HALF, -TEX_HALF)]
            dst = cam.board_to_image(corners_mm).astype(np.float32)
            Hm = cv2.getPerspectiveTransform(corners_tex, dst)
            self._base[key] = cv2.warpPerspective(tex, Hm, cam.size, flags=cv2.INTER_AREA, borderValue=WALL)
        return self._base[key]

    def _draw_dart(self, img: np.ndarray, cam: SimCamera, d: SimDart) -> None:
        tip = np.array([d.tip[0], d.tip[1], 0.0])
        a = np.array([d.tilt[0], d.tilt[1], 1.0])
        a /= np.linalg.norm(a)
        e0 = np.cross(a, [0.0, 1.0, 0.0])
        e0 /= np.linalg.norm(e0)
        e1 = np.cross(a, e0)
        e = math.cos(d.roll) * e0 + math.sin(d.roll) * e1
        f = cam.focal

        def px(width_mm, p):
            return max(1, int(round(width_mm * f / cam.depth(p))))

        p_point = tip + a * 28                                 # a steel point, then the barrel
        p_barrel, p_shaft, p_f0, p_f1 = tip + a * 48, tip + a * 80, tip + a * 82, tip + a * 135
        q = cam.project(np.array([tip, p_barrel, p_shaft, p_f0, p_f1,
                                  p_f0 + e * 3, p_f1 + e * 17, p_f1 - e * 17, p_f0 - e * 3, p_point]))
        P = [tuple(int(round(v)) for v in pt) for pt in q]
        cv2.line(img, P[0], P[9], (210, 215, 220), px(2.3, tip), cv2.LINE_AA)
        cv2.line(img, P[9], P[1], (150, 155, 160), px(6.5, p_barrel), cv2.LINE_AA)
        cv2.line(img, P[1], P[2], (110, 110, 115), px(3, p_shaft), cv2.LINE_AA)
        cv2.fillConvexPoly(img, np.array(P[5:9], np.int32), d.flight_color, cv2.LINE_AA)

    def render(self, index: int) -> np.ndarray:
        cam = self.cameras[index]
        img = self._background(cam).copy()
        for d in self.darts:
            self._draw_dart(img, cam, d)
        if self.hand:
            w, h = cam.size
            for _ in range(3):
                cx, cy = self.rng.uniform(0.2 * w, 0.8 * w), self.rng.uniform(0.2 * h, 0.8 * h)
                poly = np.array([[cx + self.rng.uniform(-200, 200), cy + self.rng.uniform(-140, 140)] for _ in range(6)], np.int32)
                cv2.fillConvexPoly(img, cv2.convexHull(poly), (120, 150, 200))
        if self.gain != 1.0:
            img = np.clip(img.astype(np.float32) * self.gain, 0, 255).astype(np.uint8)
        if self.noise:
            img = np.clip(img.astype(np.float32) + self.rng.normal(0, self.noise, img.shape), 0, 255).astype(np.uint8)
        return img

    def frames(self) -> dict[str, np.ndarray]:
        return {c.camera_id: self.render(i) for i, c in enumerate(self.cameras)}


def calibrate(scene: "Scene") -> dict:
    """Exact calibrations for a scene's cameras, from the simulator's own geometry (for tests and tools)."""
    from . import calibration
    pts = board.reference_points()
    return {cam.camera_id: calibration.fit(cam.camera_id, cam.size, cam.board_to_image([p for _, p in pts]).tolist(), [p for _, p in pts])
            for cam in scene.cameras}
