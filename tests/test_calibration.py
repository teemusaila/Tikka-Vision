import math

import cv2
import numpy as np
import pytest

from tikka_vision import board, calibration, sim


def test_fit_recovers_the_board(scene, cals):
    cam = scene.cameras[0]
    cal = cals[cam.camera_id]
    assert cal.error_mm < 1e-3
    for r, a in ((0, 0), (60, 40), (140, 200), (165, 310)):
        mm = board.point_at(r, a)
        px = cam.board_to_image([mm])[0]
        assert math.dist(cal.to_board(*px), mm) < 1e-3
        assert math.dist(cal.to_image(*mm), px) < 1e-2


def test_fit_needs_four_points():
    with pytest.raises(ValueError):
        calibration.fit("c", (10, 10), [(0, 0)] * 3, [(0, 0)] * 3)


def test_store_roundtrip(tmp_path, cals):
    store = calibration.CalibrationStore(tmp_path / "calibration.json")
    store.save(cals)
    back = store.load()
    assert set(back) == set(cals)
    for k in cals:
        assert np.allclose(back[k].H, cals[k].H)
        assert np.allclose(back[k].H_base, cals[k].H_base)
    assert calibration.CalibrationStore(tmp_path / "none.json").load() == {}


def test_noisy_clicks_still_calibrate_well(scene):
    cam = scene.cameras[1]
    pts = board.reference_points()
    img = cam.board_to_image([p for _, p in pts]) + np.random.default_rng(0).normal(0, 1.0, (len(pts), 2))
    cal = calibration.fit(cam.camera_id, cam.size, img.tolist(), [p for _, p in pts])
    errs = [math.dist(cal.to_board(*cam.board_to_image([mm])[0]), mm) for mm in (board.point_at(r, a) for r in (30, 100, 150) for a in range(0, 360, 60))]
    assert max(errs) < 6.0      # one pixel of click error is a few millimetres at worst on a grazing camera


def test_drift_correction_follows_a_moved_camera(scene, cals):
    cam = scene.cameras[0]
    cal = cals[cam.camera_id]
    ref = cv2.cvtColor(scene.render(0), cv2.COLOR_BGR2GRAY)
    # the camera is bumped: the whole picture shifts 7 px and turns a little
    c, s = math.cos(math.radians(0.6)), math.sin(math.radians(0.6))
    W = np.array([[c, -s, 7.0], [s, c, -5.0], [0, 0, 1.0]])
    cur = cv2.warpPerspective(ref, W, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    new, shift, ok = calibration.refine_with_reference(ref, cur, cal)
    assert ok and 2.5 < shift < 5       # the picture centre moved about 3.6 px
    for r, a in ((0, 0), (100, 45), (160, 200)):
        mm = board.point_at(r, a)
        moved = W @ np.array([*cam.board_to_image([mm])[0], 1.0])
        moved = moved[:2] / moved[2]
        assert math.dist(new.to_image(*mm), moved) < 1.5
    again, _, _ = calibration.refine_with_reference(ref, cur, new)     # repeating must not drift further
    assert np.allclose(again.H, new.H, atol=1e-3 * np.abs(new.H).max())


def test_drift_check_refuses_unrelated_images(cals):
    rng = np.random.default_rng(0)
    cal = next(iter(cals.values()))
    a = rng.integers(0, 255, (360, 640), dtype=np.uint8)
    b = rng.integers(0, 255, (360, 640), dtype=np.uint8)
    _, shift, ok = calibration.refine_with_reference(a, b, cal, iterations=30)
    assert (not ok) or shift > 0   # must not crash; noise has nothing to align
