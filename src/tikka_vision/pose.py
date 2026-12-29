"""Camera pose from the pictures of two concentric circles (the double and the treble ring)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import board
from .rings import ellipse_points


def _K(f: float, size) -> np.ndarray:
    return np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])


def _h_board_to_image(theta: np.ndarray, size) -> np.ndarray:
    f = theta[0]
    R, _ = cv2.Rodrigues(theta[1:4].reshape(3, 1))
    return _K(f, size) @ np.column_stack([R[:, 0], R[:, 1], theta[4:7]])


def _residuals(theta, size, pts1, pts2, r1, r2):
    try:
        Hinv = np.linalg.inv(_h_board_to_image(theta, size))
    except np.linalg.LinAlgError:
        return np.full(len(pts1) + len(pts2), 1e6)
    out = []
    for pts, r in ((pts1, r1), (pts2, r2)):
        v = (Hinv @ np.column_stack([pts, np.ones(len(pts))]).T).T
        xy = v[:, :2] / v[:, 2:3]
        out.append(np.hypot(xy[:, 0], xy[:, 1]) - r)
    return np.concatenate(out)


def _lm(theta0, size, pts1, pts2, r1, r2, iters: int = 80):
    th = theta0.astype(float).copy()
    lam = 1e-2
    r = _residuals(th, size, pts1, pts2, r1, r2)
    cost = float(r @ r)
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for k in range(7):
            step = 1e-4 * (abs(th[k]) + 1.0) * (50.0 if k == 0 else 1.0)
            d = th.copy()
            d[k] += step
            J[:, k] = (_residuals(d, size, pts1, pts2, r1, r2) - r) / step
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            try:
                delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            cand = th + delta
            rc = _residuals(cand, size, pts1, pts2, r1, r2)
            cc = float(rc @ rc)
            if cc < cost:
                th, r, cost, lam, improved = cand, rc, cc, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or float(np.abs(delta).max()) < 1e-7:
            break
    return th, math.sqrt(cost / len(r))


def _conic(e, s: float, cx0: float, cy0: float) -> np.ndarray:
    """Matrix of an ellipse in normalised pixel coordinates q = (p - centre) / s."""
    (cx, cy), (d1, d2), ang = e
    th = math.radians(ang)
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    M = Rm @ np.diag([1.0 / (0.5 * d1 / s) ** 2, 1.0 / (0.5 * d2 / s) ** 2]) @ Rm.T
    c = np.array([(cx - cx0) / s, (cy - cy0) / s])
    Q = np.zeros((3, 3))
    Q[:2, :2] = M
    Q[:2, 2] = Q[2, :2] = -M @ c
    Q[2, 2] = c @ M @ c - 1.0
    return Q


def closed_form_h(e1, e2, size, r1: float, r2: float):
    """Candidate homographies (board mm -> image) from two concentric circles' ellipses.

    Q1^-1 Q2 = H diag(1, 1, (r2/r1)^2) H^-1 up to scale, so its odd eigenvector is the image of the board
    centre; the polar of the centre is the horizon; the horizon meets the ellipse in the two imaged
    circular points, whose real and imaginary parts are the images of the board's x and y directions.
    What is left is the turn of the board about its centre (free) and a mirror choice (two candidates).
    """
    s = size[0] / 2.0
    cx0, cy0 = size[0] / 2.0, size[1] / 2.0
    Q1, Q2 = _conic(e1, s, cx0, cy0), _conic(e2, s, cx0, cy0)
    Q1 /= np.linalg.norm(Q1)
    Q2 /= np.linalg.norm(Q2)
    w, V = np.linalg.eig(np.linalg.inv(Q1) @ Q2)
    w = np.real_if_close(w)
    if np.iscomplexobj(w):
        raise ValueError("the rings are not concentric ellipses")
    gaps = [min(abs(w[k] - w[m]) for m in range(3) if m != k) for k in range(3)]
    c = np.real(V[:, int(np.argmax(gaps))])
    l = Q1 @ c                                           # horizon of the board plane
    _, _, Vt = np.linalg.svd(l.reshape(1, 3))
    u, v = Vt[1], Vt[2]                                  # two points on the horizon
    A, B, C = u @ Q1 @ u, u @ Q1 @ v, v @ Q1 @ v
    disc = A * C - B * B
    if disc <= 0 or abs(C) < 1e-12:
        raise ValueError("the horizon does not cut the ring: the camera is almost square on to the board")
    tr = (-B + 1j * math.sqrt(disc)) / C
    I = u + tr * v                                       # imaged circular point
    a, b = np.real(I), np.imag(I)
    H0 = np.column_stack([a, b, c])
    D = H0.T @ Q1 @ H0
    alpha, beta = 0.5 * (D[0, 0] + D[1, 1]), -D[2, 2]
    if alpha * beta <= 0:
        raise ValueError("inconsistent ring geometry")
    nu = math.sqrt(alpha / beta)                         # unit board circle radius
    N_inv = np.array([[s, 0, cx0], [0, s, cy0], [0, 0, 1.0]])
    out = []
    for mirror in (1.0, -1.0):
        Hu = np.column_stack([a, mirror * b, c * nu])    # unit-radius board -> normalised image
        H = N_inv @ Hu @ np.diag([1.0 / r1, 1.0 / r1, 1.0])
        out.append(H / np.linalg.norm(H))
    return out


def pose_from_h(Hb2i: np.ndarray, size):
    """(focal px, rotation, translation, camera centre) of a board->image homography, or None."""
    f = _focal_from_h(Hb2i, size)
    if f is None:
        return None
    G = np.linalg.inv(_K(f, size)) @ Hb2i
    sc = 2.0 / (np.linalg.norm(G[:, 0]) + np.linalg.norm(G[:, 1]))
    G = G * sc
    if G[2, 2] < 0:
        G = -G
    r1, r2 = G[:, 0], G[:, 1]
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None
    t = G[:, 2]
    return f, R, t, -R.T @ t


def solve_pose(e1, e2, size, r1: float = board.R_DOUBLE_OUT, r2: float = board.R_TREBLE_OUT):
    """Camera pose from the two ring ellipses. Returns (H board->image, focal, camera centre, rms mm).

    The turn of the board about its centre is arbitrary here (a circle looks the same turned) and is
    fixed afterwards.
    """
    pts1, pts2 = ellipse_points(e1), ellipse_points(e2)
    best = None
    for H0 in closed_form_h(e1, e2, size, r1, r2):
        pose = pose_from_h(H0, size)
        if pose is None or pose[3][2] <= 0:                  # the camera must be on the thrower's side
            continue
        f, R, t, _ = pose
        rvec, _ = cv2.Rodrigues(R)
        th, rms = _lm(np.concatenate([[f], rvec.ravel(), t]), size, pts1, pts2, r1, r2)
        Rr, _ = cv2.Rodrigues(th[1:4].reshape(3, 1))
        C = -Rr.T @ th[4:7]
        if C[2] <= 0 or not (0.25 * size[0] < th[0] < 8 * size[0]):
            continue
        if best is None or rms < best[3]:
            best = (_h_board_to_image(th, size), float(th[0]), C, rms)
    if best is None:
        raise ValueError("no consistent camera pose for these rings")
    return best


def azimuth_of(C: np.ndarray) -> float:
    """Degrees clockwise from the top (the 20), as seen from above, of where the camera stands."""
    return math.degrees(math.atan2(C[0], C[1])) % 360.0


def rot_cw(psi_deg: float) -> np.ndarray:
    """3x3 turning board coordinates clockwise by psi (a point at the top moves towards +x)."""
    s, c = math.sin(math.radians(psi_deg)), math.cos(math.radians(psi_deg))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def _focal_from_h(Hb2i: np.ndarray, size) -> float | None:
    """Focal length (pixels) for which the first two columns of K^-1 H are orthonormal."""
    best = None
    for f in np.geomspace(0.3 * size[0], 8 * size[0], 400):
        G = np.linalg.inv(_K(f, size)) @ Hb2i
        g1, g2 = G[:, 0], G[:, 1]
        cost = abs(g1 @ g2) / (np.linalg.norm(g1) * np.linalg.norm(g2)) + abs(np.linalg.norm(g1) - np.linalg.norm(g2)) / max(np.linalg.norm(g1), 1e-9)
        if best is None or cost < best[0]:
            best = (cost, f)
    return float(best[1]) if best and best[0] < 0.05 else None
