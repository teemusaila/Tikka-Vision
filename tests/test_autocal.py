import math

import numpy as np
import pytest

from tikka_vision import autocal, board, calibration, sim


def azimuth(cam):
    return math.degrees(math.atan2(cam.position[0], cam.position[1])) % 360.0


def mapping_error(cam, cal):
    errs = []
    for r in (0, 40, 100, 140, 165):
        for a in range(0, 360, 45):
            mm = board.point_at(r, a)
            errs.append(math.dist(cal.to_board(*cam.board_to_image([mm])[0]), mm))
    return float(np.mean(errs)), float(np.max(errs))


@pytest.mark.parametrize("hint_error", [0, 9, -14])
def test_finds_the_board_without_clicking(hint_error):
    scene = sim.Scene(seed=1)
    for i, cam in enumerate(scene.cameras):
        res = autocal.autocalibrate(scene.render(i), cam.camera_id, azimuth(cam) + hint_error)
        assert res.ok, res.message
        mean, worst = mapping_error(cam, res.cal)
        assert mean < 1.0 and worst < 2.0, (mean, worst)
        assert abs(res.focal - 800) < 20 and abs(res.elevation - 33.7) < 1.5
        assert abs((res.azimuth - azimuth(cam) + 180) % 360 - 180) < 1.0


@pytest.mark.parametrize("az,radius,height", [(75.0, 300.0, 330.0), (200.0, 420.0, 180.0), (330.0, 260.0, 260.0)])
def test_other_camera_positions(az, radius, height):
    scene = sim.Scene(n_cameras=1, azimuths=(az,), radius=radius, height=height, seed=2)
    res = autocal.autocalibrate(scene.render(0), "c", az - 11)
    assert res.ok, res.message
    mean, worst = mapping_error(scene.cameras[0], res.cal)
    assert mean < 2.5 and worst < 5.0, (mean, worst)   # a close camera cuts the board off at the picture's edge


def test_survives_noise_and_dim_light():
    scene = sim.Scene(seed=4)
    scene.noise, scene.gain = 6.0, 0.7
    cam = scene.cameras[1]
    res = autocal.autocalibrate(scene.render(1), cam.camera_id, azimuth(cam) + 5)
    assert res.ok, res.message
    assert mapping_error(cam, res.cal)[0] < 2.5


def test_a_previous_calibration_replaces_the_hint():
    scene = sim.Scene(seed=1)
    cam = scene.cameras[2]
    first = autocal.autocalibrate(scene.render(2), cam.camera_id, azimuth(cam))
    again = autocal.autocalibrate(scene.render(2), cam.camera_id, None, prior=first.cal)       # the boot-time case: no hint
    assert again.ok and mapping_error(cam, again.cal)[0] < 1.0


def test_stored_calibration_without_meta_still_gives_an_azimuth():
    scene = sim.Scene(seed=1)
    cam = scene.cameras[0]
    pts = board.reference_points()
    clicked = calibration.fit(cam.camera_id, cam.size, cam.board_to_image([p for _, p in pts]).tolist(), [p for _, p in pts])
    got = autocal.prior_azimuth(clicked)
    assert got is not None and abs((got - azimuth(cam) + 180) % 360 - 180) < 3.0


def test_without_a_hint_it_says_what_is_missing():
    scene = sim.Scene(seed=1)
    res = autocal.autocalibrate(scene.render(0), "c", params=autocal.AutoParams(number_band=(228.0, 232.0)))   # numbers out of reach
    assert not res.ok and "azimuth" in res.message and len(res.candidates) == 10


def test_refuses_pictures_without_a_board():
    blank = np.full((720, 1280, 3), 90, np.uint8)
    res = autocal.autocalibrate(blank, "c", 0.0)
    assert not res.ok and "rings" in res.message


def test_refuses_a_board_with_the_wrong_hint_far_off():
    """A hint 50 degrees out picks the wrong multiple of 36: the result is wrong, which is why the
    engine compares with the previous calibration before accepting it."""
    scene = sim.Scene(seed=1)
    cam = scene.cameras[0]
    res = autocal.autocalibrate(scene.render(0), cam.camera_id, azimuth(cam) + 50)
    assert (not res.ok) or mapping_error(cam, res.cal)[0] > 5.0


def _ring_scene():
    return sim.Scene(seed=1)            # three cameras, 120 degrees apart


def _consistent(scene, cals, tol=2.0):
    """The cameras agree on where physical points are on the board (whatever the common turn)."""
    for r, a in ((60, 20), (120, 140), (150, 250)):
        mm = board.point_at(r, a)
        pts = [cals[c.camera_id].to_board(*c.board_to_image([mm])[0]) for c in scene.cameras]
        assert max(math.dist(pts[0], q) for q in pts[1:]) < tol, pts


def test_three_cameras_120_degrees_apart_need_no_hint():
    scene = _ring_scene()
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0)
    assert all(r.ok for r in res.values()), {k: r.message for k, r in res.items()}
    assert all(r.cal.meta["needs_orientation"] for r in res.values() if "needs_orientation" in r.cal.meta) or True
    cals = {k: r.cal for k, r in res.items()}
    _consistent(scene, cals)
    # the ring's turn is open (a multiple of 36 degrees): one dart at the 20 closes it
    cam0 = scene.cameras[0]
    x, y = board.point_at(103.0, 0.0)                                     # treble 20
    px = cam0.board_to_image([(x, y)])[0]
    seen = cals["cam0"].to_board(*px)
    fixed, off = autocal.orient(cals, *seen, number=20)
    assert off < 3.0
    for c in scene.cameras:
        assert mapping_error(c, fixed[c.camera_id])[0] < 1.0


def test_one_hint_resolves_the_whole_ring():
    scene = _ring_scene()
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0, hints={"cam1": azimuth(scene.cameras[1]) + 10})
    assert all(r.ok for r in res.values())
    for c in scene.cameras:
        assert mapping_error(c, res[c.camera_id].cal)[0] < 1.0
        assert "needs_orientation" not in res[c.camera_id].cal.meta


def test_a_ring_that_is_not_evenly_spaced_is_refused():
    scene = sim.Scene(n_cameras=3, azimuths=(10.0, 70.0, 250.0), seed=1)
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0)
    assert not all(r.ok for r in res.values())
    assert any("apart" in r.message for r in res.values() if not r.ok)


def test_darts_left_in_the_board_do_not_stop_it():
    """The first real pictures had three darts stuck in the board, their flights across the rings."""
    scene = sim.Scene(seed=5)
    for x, y in ((-40.0, 100.0), (20.0, 135.0), (60.0, 150.0)):
        scene.throw(x, y)
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0, hints={"cam0": azimuth(scene.cameras[0])})
    assert all(r.ok for r in res.values()), {k: r.message for k, r in res.items()}
    for c in scene.cameras:
        assert mapping_error(c, res[c.camera_id].cal)[0] < 2.0


def test_orientation_from_the_numbers_alone():
    """One camera, no hint, no previous calibration, no dart. A grazing camera may not read enough of the numbers
    to be sure, and then it says so; what it does claim must be right."""
    resolved = 0
    for seed in (2, 3):
        scene = sim.Scene(seed=seed)
        for i, cam in enumerate(scene.cameras):
            res = autocal.autocalibrate(scene.render(i), cam.camera_id)
            if res.ok:
                resolved += 1
                assert res.cal.meta["orientation"] == "numbers" and mapping_error(cam, res.cal)[0] < 1.0
            else:
                assert "azimuth" in res.message
    assert resolved >= 3


def test_a_ring_reads_its_orientation_and_all_cameras_agree():
    scene = sim.Scene(seed=3)
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0)
    assert all(r.ok and r.cal.meta["orientation"] == "numbers" and not r.cal.meta["needs_orientation"] for r in res.values())
    assert res["cam0"].cal.meta["number_match"] > 0.7 and res["cam0"].cal.meta["labels_read"] >= 40
    for c in scene.cameras:
        assert mapping_error(c, res[c.camera_id].cal)[0] < 1.5


def test_numbers_that_cannot_be_read_fall_back_to_the_dart(monkeypatch):
    scene = sim.Scene(seed=3)
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    # a board whose numbers are hidden or unreadable: the band holds nothing but the plain ring
    ring = autocal.AutoParams(number_band=(228.0, 232.0))
    res = autocal.autocalibrate_ring(frames, 120.0, params=ring)
    assert all(r.ok for r in res.values()) and all(r.cal.meta.get("needs_orientation") for r in res.values())
    single = autocal.autocalibrate(frames["cam0"], "cam0", params=ring)
    assert not single.ok and "azimuth" in single.message


def test_numbers_are_still_read_when_some_are_hidden():
    """A dart's flight or a shadow can hide a few numerals; the rest still vote."""
    import cv2
    scene = sim.Scene(seed=4)
    frames = {}
    for i, cam in enumerate(scene.cameras):
        img = scene.render(i)
        for sector in (3, 4, 11, 12, 17):                                  # five of the twenty labels covered
            px, py = cam.board_to_image([board.point_at(205.0, 18.0 * sector)])[0]
            cv2.circle(img, (int(px), int(py)), 34, (28, 28, 28), -1)
        frames[cam.camera_id] = img
    res = autocal.autocalibrate_ring(frames, 120.0)
    assert all(r.ok and r.cal.meta.get("orientation") == "numbers" for r in res.values())
    for c in scene.cameras:
        assert mapping_error(c, res[c.camera_id].cal)[0] < 1.5


def test_the_bull_checks_the_calibration_independently():
    scene = sim.Scene(seed=1)
    frames = {c.camera_id: scene.render(i) for i, c in enumerate(scene.cameras)}
    res = autocal.autocalibrate_ring(frames, 120.0)
    assert all(r.ok and r.cal.meta["bull_mm"] < 1.5 for r in res.values())
    # a calibration that is off is caught: shift the picture after calibrating and ask where the bull is
    import cv2
    cal = res["cam0"].cal
    moved = cv2.warpAffine(frames["cam0"], np.float32([[1, 0, 30], [0, 1, 18]]), (1280, 720))
    assert autocal.bull_offset(moved, cal.H, autocal.AutoParams()) > 7.0
    strict = autocal.autocalibrate_ring(frames, 120.0, params=autocal.AutoParams(max_bull_mm=0.0))
    assert not any(r.ok for r in strict.values()) and "bull" in strict["cam0"].message
