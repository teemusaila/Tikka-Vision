import time

import numpy as np
import pytest

from tikka_vision import board, camera, sim
from tikka_vision.calibration import CalibrationStore, CameraCalibration
from tikka_vision.engine import Engine, _mean_difference_mm
from tikka_vision.livecal import LiveCalibrator


def shifted(cal, dx, dy=0.0):
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ cal.H
    return CameraCalibration(cal.camera_id, cal.size, H / H[2, 2], method="auto", meta=dict(cal.meta))


def test_noise_is_left_alone_and_drift_is_followed(cals):
    cal = next(iter(cals.values()))
    rng = np.random.default_rng(1)
    live = LiveCalibrator()
    assert all(live.add(cal, shifted(cal, *rng.normal(0, 0.3, 2))) is None for _ in range(24))
    live.clear()
    truth, active = shifted(cal, 2.0), cal
    for _ in range(24):
        active = live.add(active, shifted(truth, *rng.normal(0, 0.3, 2))) or active
    assert _mean_difference_mm(truth, active) < 0.35


def test_a_knocked_camera_is_picked_up_quickly_and_a_big_move_is_refused(cals):
    cal = next(iter(cals.values()))
    live = LiveCalibrator()
    for _ in range(24):
        live.add(cal, cal)
    active = cal
    for _ in range(8):
        active = live.add(active, shifted(cal, 6.0)) or active
    assert _mean_difference_mm(shifted(cal, 6.0), active) < 0.1
    assert np.allclose(active.H_base, cal.H_base)             # the reference picture still belongs to it
    live.clear()
    assert all(live.add(cal, shifted(cal, 40.0)) is None for _ in range(12))
    assert "calibrate it again" in live.status[cal.camera_id]["message"]


@pytest.fixture
def engine(scene, tmp_path):
    az = {c.camera_id: float(np.degrees(np.arctan2(c.position[0], c.position[1])) % 360.0) for c in scene.cameras}
    e = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, {}, azimuths=az,
               store=CalibrationStore(tmp_path / "cal.json"), references_dir=tmp_path / "refs", live_calibration=True)
    e.light_settle = 0.0
    assert e.autocalibrate()["ok"]
    e.start()
    for _ in range(14):
        e._live_next = float("inf")
        e.tick()
    yield e
    e.close()


def test_engine_corrects_a_drifted_camera_and_saves_when_stopped(engine):
    cid = next(iter(engine.calibrations))
    good = engine.calibrations[cid]
    bad = shifted(good, 3.0)
    bad.reference = good.reference
    engine.calibrations[cid] = engine.tracker.cals[cid] = bad
    engine._live_saved = time.monotonic()
    for _ in range(engine.live.minimum):
        assert engine._live_step(cid) is None
    assert _mean_difference_mm(good, engine.calibrations[cid]) < 0.6
    assert engine.tracker.cals[cid] is engine.calibrations[cid]
    engine.stop()
    assert _mean_difference_mm(engine.store.load()[cid], engine.calibrations[cid]) < 0.01


def test_many_small_corrections_cannot_wander_past_the_limit(cals):
    cal = active = next(iter(cals.values()))
    live = LiveCalibrator()
    for step in range(1, 9):
        live.clear()                                           # as after a restart of the service
        for _ in range(8):
            active = live.add(active, shifted(cal, 5.0 * step)) or active
    assert _mean_difference_mm(cal, active) < 26.0


def test_engine_does_not_measure_in_the_dark_or_with_darts(engine, scene):
    cid = next(iter(engine.calibrations))
    f = engine.sources[cid].read()
    assert engine._lit(engine.calibrations[cid], f)
    assert not engine._lit(engine.calibrations[cid], (f * 0.4).astype(np.uint8))
    scene.throw(*board.point_at(103, 0))
    for _ in range(14):
        engine.tick()
    assert engine.tracker.throws and not engine._live_ready()
    assert "moved" in engine._live_step(cid)


def test_live_measuring_waits_for_the_light_to_settle(engine):
    engine.light_settle, engine._live_next = 60.0, 0.0
    engine._light_since = time.monotonic()
    engine.tick()
    assert engine._live_thread is None
    engine._light_since -= 61.0
    engine.tick()
    assert engine._live_thread is not None
