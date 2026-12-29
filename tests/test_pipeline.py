import math

import numpy as np

from tikka_vision import board
from tikka_vision.detection import DetectionParams
from tikka_vision.fusion import Fused, fuse, fuse_axes
from tikka_vision.detection import Observation
from tikka_vision.tracker import BoardTracker


def feed(tracker, scene, n, hand=False):
    scene.hand = hand
    events = []
    for _ in range(n):
        events += tracker.process(scene.frames())
    scene.hand = False
    return events


def play(tracker, scene, targets, takeout=True):
    results = []
    for x, y in targets:
        feed(tracker, scene, 4, hand=True)
        scene.throw(x, y)
        ev = feed(tracker, scene, 8)
        results.append((ev, tracker.throws[-1] if tracker.throws else None))
    if takeout:
        feed(tracker, scene, 4, hand=True)
        scene.clear()
        results.append((feed(tracker, scene, 8), None))
    return results


def test_throws_are_scored_and_takeout_resets(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)                       # reference
    assert tracker.status == "Throw" and not tracker.throws
    rng = np.random.default_rng(11)
    good, errs, total = 0, [], 0
    for _ in range(2):
        targets = [board.point_at(float(rng.uniform(0, 160)), float(rng.uniform(0, 360))) for _ in range(3)]
        res = play(tracker, scene, targets)
        assert "Takeout started" in res[2][0]
        assert res[3][0] == ["Takeout finished"] and tracker.state == "throw" and not tracker.throws
        for (x, y), (_, rec) in zip(targets, res[:3]):
            total += 1
            if rec is not None:
                errs.append(math.dist((rec.x, rec.y), (x, y)))
                good += rec.segment == board.segment_at(x, y)
    assert total == 6 and len(errs) == 6
    assert good >= 5, f"only {good}/6 segments right"
    assert float(np.median(errs)) < 3.0, errs


def test_nothing_happens_while_stopped_or_while_a_hand_is_in_view(scene, cals):
    tracker = BoardTracker(cals)
    feed(tracker, scene, 10)
    scene.throw(30, 30)
    feed(tracker, scene, 10)
    assert tracker.state == "stopped" and not tracker.throws
    tracker.start()
    feed(tracker, scene, 8)
    scene.clear()
    feed(tracker, scene, 12, hand=True)           # a hand waving about is not a dart
    assert not tracker.throws


def test_lighting_change_is_not_a_dart(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    scene.gain = 1.15                             # someone switched a light on
    feed(tracker, scene, 12)
    assert not tracker.throws


def test_reset_forgets_throws(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    play(tracker, scene, [(40, 40)], takeout=False)
    assert len(tracker.throws) == 1
    tracker.reset()
    assert tracker.state == "throw" and not tracker.throws


def test_fusion_picks_the_ends_the_cameras_agree_on():
    a = Observation("a", [(10.0, 100.0), (80.0, 40.0)], 500)   # tip is the first
    b = Observation("b", [(70.0, 10.0), (11.0, 101.0)], 500)   # tip is the second
    f = fuse([a, b])
    assert math.dist((f.x, f.y), (10.5, 100.5)) < 1 and f.spread < 2


def test_fusion_outvotes_a_camera_that_saw_something_else():
    obs = [Observation("a", [(10.0, 100.0)], 1), Observation("b", [(11.0, 99.0)], 1), Observation("c", [(-90.0, 30.0)], 1)]
    f = fuse(obs)
    assert f.cameras == ["a", "b"] and math.dist((f.x, f.y), (10.5, 99.5)) < 1


def test_a_new_dart_behind_an_old_one_is_placed_by_the_other_two_cameras():
    """Two real throws: cam1 sees only the flight of the new dart, and in the others its black point is invisible."""
    first = [Observation("cam0", [(-347, -8), (-16, 13)], 5809, None, ((-5, 10), (-177, 1))),
             Observation("cam1", [(342, 334), (248, 276)], 1867, None, ((468, 459), (198, 275))),
             Observation("cam2", [(387, -450), (135, -98)], 4087, None, ((291, -320), (119, -75)))]
    second = [Observation("cam0", [(-318, 140), (-52, 88)], 4365, None, ((-238, 118), (-39, 83))),
              Observation("cam1", [(335, 497), (190, 305)], 1742, None, ((413, 657), (149, 247))),
              Observation("cam2", [(357, -280), (156, -64)], 4670, None, ((141, -52), (340, -261)))]
    # In the second one the flight's direction happens to pass near enough to be counted in: 10 mm off, still the right bed.
    for obs, name, at, off in ((first, "S13", (57, 13), 3.0), (second, "S1", (23, 72), 12.0)):
        f = fuse_axes(obs, max_radius_mm=340.0)
        assert f is not None and math.dist((f.x, f.y), at) < off
        assert board.segment_at(f.x, f.y).name == name


def _seen(cam, *things):
    """An observation from (ends, line) pairs: what the camera took for the dart, then what else it may be."""
    first, *rest = [Observation(cam, ends, 1000, None, line) for ends, line in things]
    first.others = rest
    return first


def test_a_pushed_older_dart_does_not_mislead_the_cameras():
    """Real throw, D3: the older dart was pushed, and cam1 and cam2 saw that one move more than the new one appear."""
    obs = [_seen("cam0", ([(-219, -276), (-30, -167)], ((-52.0, -180.9), (-216.5, -280.4)))),
           _seen("cam1", ([(157, -191), (-10, -212)], ((79.2, -197.9), (1.5, -210.0))),
                 ([(161, -93), (-21, -164)], ((67.8, -120.6), (-15.5, -161.4)))),
           _seen("cam2", ([(158, -750), (-4, -220)], ((93.8, -530.6), (-11.5, -199.5))),
                 ([(149, -790), (-5, -220)], ((88.9, -513.3), (-14.4, -191.3))))]
    f = fuse_axes(obs, max_radius_mm=340.0)
    assert board.segment_at(f.x, f.y).name == "D3" and len(f.cameras) == 3 and f.spread < 3


def test_lines_that_happen_to_cross_do_not_outdo_two_cameras_that_saw_the_point():
    """Real throw, S12: cam0 saw next to nothing of the dart; three wrong lines cross in the 20."""
    obs = [_seen("cam0", ([(-357, 167), (-119, 135)], ((-140.9, 136.8), (-416.7, 165.7)))),
           _seen("cam1", ([(59, 329), (-59, 124)], ((65.4, 343.0), (-52.2, 133.8))),
                 ([(249, 570), (54, 185)], ((271.1, 581.0), (73.5, 224.5)))),
           _seen("cam2", ([(270, -200), (-54, 108)], ((-19.2, 71.0), (76.1, -21.4))),
                 ([(273, -195), (49, 73)], ((82.2, 32.4), (210.1, -121.2))))]
    f = fuse_axes(obs, max_radius_mm=340.0)
    assert board.segment_at(f.x, f.y).name == "S12"


def test_seen_points_refine_the_place_and_settle_a_blocked_third_camera():
    level = Observation("a", [(-60, 11), (0, 11)], 1, None, ((-60, 11), (0, 11)), [(3.0, 11.0, 1.0)])
    upright = Observation("b", [(2, -60), (2, 5)], 1, None, ((2, -60), (2, 5)), [(2.0, 9.0, 1.0)])
    f = fuse_axes([level, upright])
    assert 2.0 < f.x < 3.0 and 9.0 < f.y < 11.0                     # between the lines and the points
    blocked = Observation("c", [(80, 80), (90, 120)], 1, None, ((80, 80), (90, 120)))
    f = fuse_axes([level, upright, blocked])
    assert f.cameras == ["a", "b"] and f.spread < 6
    level.tips = upright.tips = []                                   # nobody sees the point: the third one counts again
    assert fuse_axes([level, upright, blocked]).spread > 20


def test_a_camera_that_drops_out_does_not_stop_the_game(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)

    def feed_without(cam, n, hand=False):
        scene.hand = hand
        for _ in range(n):
            frames = scene.frames()
            frames.pop(cam)
            tracker.process(frames)
        scene.hand = False

    feed_without("cam1", 4, hand=True)
    scene.throw(30.0, 100.0)
    feed_without("cam1", 8)
    assert len(tracker.throws) == 1 and "cam1" not in tracker.throws[0].cameras
    # it comes back after the darts are pulled and is used again from then on
    feed_without("cam1", 4, hand=True)
    scene.clear()
    feed(tracker, scene, 10)
    assert not tracker.throws
    feed(tracker, scene, 4, hand=True)
    scene.throw(-50.0, 60.0)
    feed(tracker, scene, 8)
    assert len(tracker.throws) == 1 and "cam1" in tracker.throws[0].cameras


def test_hardware_report_reads_this_machine():
    from tikka_vision import hw
    text = hw.report(measure=False)
    assert "CPU" in text and "GPU" in text and "OpenCV" in text and "Use" in text
    assert 1 <= hw.default_workers(4) <= 3 and hw.default_workers(1) == 1 and hw.default_workers(8) == 3


def test_parallel_workers_and_jpeg_frames_give_the_same_throws(scene, cals):
    """The faster paths (worker threads, reduced JPEG decoding) must score exactly what the plain path scores."""
    from tikka_vision import camera
    targets = [(40.0, 110.0), (-70.0, -30.0), (10.0, -150.0)]

    def run(workers, jpeg):
        s = type(scene)(seed=3)
        tracker = BoardTracker(cals, workers=workers)
        tracker.start()
        srcs = [camera.SimSource(s, i, as_jpeg=jpeg) for i in range(3)]

        def feed(n, hand=False):
            s.hand = hand
            for _ in range(n):
                tracker.process({src.camera_id: src.read() for src in srcs})
            s.hand = False

        feed(8)
        for x, y in targets:
            feed(4, hand=True)
            s.throw(x, y)
            feed(8)
        tracker.close()
        return [(r.segment.name) for r in tracker.throws], tracker

    base, _ = run(1, False)
    assert run(3, False)[0] == base
    jp, tr = run(3, True)
    assert jp == base
    assert len(tr.evidence) == 3 and tr.evidence[0].frames


def test_pulling_darts_one_by_one_keeps_every_throw_until_the_board_is_empty(scene, cals):
    """The scoreboard scores the turn from the darts listed when the board empties: none may drop off the list early."""
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    for x, y in ((40.0, 100.0), (-60.0, 50.0)):
        feed(tracker, scene, 4, hand=True)
        scene.throw(x, y)
        feed(tracker, scene, 8)
    names = [board.segment_at(40, 100).name, board.segment_at(-60, 50).name]
    assert [t.segment.name for t in tracker.throws] == names
    feed(tracker, scene, 4, hand=True)
    scene.darts.pop(0)                                       # a hand pulls the first one, the second stays for now
    events = feed(tracker, scene, 8)
    assert events == ["Takeout started"] and tracker.state == "takeout"
    assert [t.segment.name for t in tracker.throws] == names          # both still listed
    feed(tracker, scene, 4, hand=True)
    scene.clear()
    assert feed(tracker, scene, 8) == ["Takeout finished"] and not tracker.throws and tracker.state == "throw"


def start_with(cals, scene, *targets):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    for x, y in targets:
        feed(tracker, scene, 1, hand=True)
        scene.throw(x, y)
        feed(tracker, scene, 40)
    return tracker


def test_a_dart_that_falls_out_scores_nothing_but_was_thrown(scene, cals):
    tracker = start_with(cals, scene, (40.0, 100.0), (-70.0, -40.0))
    second = tracker.throws[1].segment
    scene.darts.pop(0)                                       # no hand: it drops out
    assert feed(tracker, scene, 10) == ["Dart fell out"] and tracker.state == "throw"
    assert [t.dropped for t in tracker.reported] == [True, False]
    assert [t.segment for t in tracker.reported] == [board.MISS, second]
    scene.throw(90.0, -80.0)                                 # the turn goes on: the third dart
    assert feed(tracker, scene, 8) == ["Throw detected", "Takeout started"] and len(tracker.throws) == 3


def test_the_only_dart_falling_out_does_not_end_the_turn(scene, cals):
    tracker = start_with(cals, scene, (40.0, 100.0))
    scene.clear()
    assert feed(tracker, scene, 60) == ["Dart fell out"]
    assert tracker.state == "throw" and [t.dropped for t in tracker.reported] == [True]
    scene.throw(0.0, 60.0)
    assert feed(tracker, scene, 40) == ["Throw detected"] and len(tracker.reported) == 2
    feed(tracker, scene, 14, hand=True)
    scene.clear()
    assert feed(tracker, scene, 8) == ["Takeout finished"] and not tracker.throws


def test_the_third_dart_can_fall_out_too(scene, cals):
    tracker = start_with(cals, scene, (40.0, 100.0), (-70.0, -40.0), (90.0, -80.0))
    assert tracker.state == "takeout"
    scene.darts.pop()
    assert feed(tracker, scene, 40) == ["Dart fell out"]
    assert [t.dropped for t in tracker.reported] == [False, False, True]
    feed(tracker, scene, 14, hand=True)
    scene.clear()
    assert feed(tracker, scene, 8) == ["Takeout finished"]


def test_a_dart_is_reported_only_after_it_has_stayed(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    scene.throw(40.0, 100.0)
    assert feed(tracker, scene, 10) == ["Throw detected"] and not tracker.reported
    scene.clear()                                            # it drops before it was ever reported: never a score
    feed(tracker, scene, 10)
    assert [t.segment for t in tracker.reported] == [board.MISS]
    scene.throw(40.0, 100.0)
    feed(tracker, scene, 30)
    assert tracker.reported[1].segment == board.segment_at(40, 100)


def test_lights_going_off_with_darts_in_the_board_does_not_stall_the_turn(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    for x, y in ((40.0, 100.0), (-60.0, 50.0)):
        feed(tracker, scene, 4, hand=True)
        scene.throw(x, y)
        feed(tracker, scene, 8)
    scene.gain = 0.45                                        # the LEDs go off while the darts are still in
    events = feed(tracker, scene, 30)
    assert events == ["Lighting changed"] and len(tracker.throws) == 2
    feed(tracker, scene, 4, hand=True)                       # a third dart in the dim light is still found
    scene.throw(90.0, -80.0)
    assert "Throw detected" in feed(tracker, scene, 8) and len(tracker.throws) == 3
    feed(tracker, scene, 4, hand=True)
    scene.clear()
    assert feed(tracker, scene, 8) == ["Takeout finished"] and not tracker.throws
    scene.gain = 1.0                                         # and the next turn works when they come back on
    feed(tracker, scene, 30)
    feed(tracker, scene, 4, hand=True)
    scene.throw(0.0, 103.0)
    feed(tracker, scene, 8)
    assert len(tracker.throws) == 1


def test_lights_switched_on_after_the_board_started(scene, cals):
    """The board starts in the dark and the LEDs come on a moment later (they do, on the Pi): the reference taken in
    the dark must be replaced, not left to make every later picture look changed."""
    tracker = BoardTracker(cals)
    scene.gain = 0.12
    tracker.start()
    feed(tracker, scene, 8)                       # the reference is taken in the dark
    scene.gain = 1.0                              # the lights come on
    feed(tracker, scene, 30)                      # nothing is going on: it must settle on the lit board by itself
    assert not tracker.throws
    feed(tracker, scene, 4, hand=True)
    scene.throw(0.0, 103.0)
    feed(tracker, scene, 8)
    assert [t.segment.name for t in tracker.throws] == ["T20"] or [t.segment.name for t in tracker.throws] == [board.segment_at(0, 103).name]


def test_a_hand_resting_in_view_is_not_taken_for_a_new_lighting(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    scene.throw(30.0, 90.0)
    feed(tracker, scene, 8)
    assert len(tracker.throws) == 1
    # a hand rests over part of the picture for a long while, then goes: the dart is still there, no false throws
    import cv2
    def frames_with_hand():
        f = scene.frames()
        for img in f.values():
            cv2.rectangle(img, (300, 250), (700, 600), (120, 150, 200), -1)
        return f
    for _ in range(40):
        tracker.process(frames_with_hand())
    feed(tracker, scene, 12)
    assert len(tracker.throws) == 1


def test_reference_taken_in_real_darkness_is_replaced(scene, cals):
    """On the Pi the board starts a second before the LEDs: the first pictures are black with sensor noise, nothing like
    a dimmed copy of the lit board. (Found in the first real game: no dart was scored until a reset.)"""
    tracker = BoardTracker(cals)
    tracker.start()
    rng = np.random.default_rng(0)

    def dark_frames():
        return {c.camera_id: rng.integers(0, 9, (720, 1280, 3), dtype=np.uint8) for c in scene.cameras}

    for _ in range(8):
        tracker.process(dark_frames())                       # the reference is taken in the dark
    events = feed(tracker, scene, 30)                        # the LEDs come on
    assert "Lighting changed" in events and not tracker.throws
    feed(tracker, scene, 4, hand=True)
    scene.throw(0.0, 103.0)
    assert feed(tracker, scene, 8) == ["Throw detected"]


def test_a_dart_in_the_surround_is_a_miss_and_counts_as_a_throw(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    feed(tracker, scene, 4, hand=True)
    scene.throw(0.0, 200.0)                                  # above the double 20, in the number ring
    assert feed(tracker, scene, 8) == ["Throw detected"]
    assert tracker.throws[0].segment == board.MISS


def test_the_tip_is_found_when_the_point_cannot_be_seen(scene, cals):
    """Real darts have a thin black point that vanishes against a black segment: a camera then sees the dart end at
    the barrel, 25 mm short. The crossing of the cameras' axis lines does not need the point."""
    import cv2
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    x, y = 60.0, 95.0
    scene.throw(x, y, tilt=(0.05, -0.08))
    empty = type(scene)(seed=3)

    def frames_hidden_point():
        out = {}
        for i, cam in enumerate(scene.cameras):
            img, bare = scene.render(i), empty.render(i)
            tip = cam.board_to_image([(x, y)])[0]
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.circle(m, (int(tip[0]), int(tip[1])), 26, 255, -1)        # the first 20-odd mm of the dart look like board
            img[m > 0] = bare[m > 0]
            out[cam.camera_id] = img
        return out

    for _ in range(8):
        tracker.process(frames_hidden_point())
    assert len(tracker.throws) == 1
    t = tracker.throws[0]
    assert math.dist((t.x, t.y), (x, y)) < 4.0, (t.x, t.y)


def test_an_older_dart_that_sags_is_not_a_new_throw(scene, cals):
    tracker = start_with(cals, scene, (40.0, 100.0))
    d = scene.darts[0]
    d.tilt = (d.tilt[0] + 0.05, d.tilt[1] + 0.05)            # its flight moves, its point does not
    assert feed(tracker, scene, 40) == [] and len(tracker.throws) == 1
    scene.throw(-70.0, -40.0)                                # and the next dart is still found
    feed(tracker, scene, 40)
    assert [t.segment for t in tracker.throws] == [board.segment_at(40, 100), board.segment_at(-70, -40)]


def test_a_dart_still_shaking_is_measured_again_before_it_is_reported(scene, cals):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    d = scene.throw(40.0, 100.0)
    feed(tracker, scene, 6)
    rec = tracker.throws[0]
    rec.x, rec.y = 0.0, 0.0                                  # as if the first look had been wrong
    d.tilt = (d.tilt[0] + 0.02, d.tilt[1])
    feed(tracker, scene, 25)
    assert tracker.reported == [rec] and math.dist((rec.x, rec.y), (40, 100)) < 4 and rec.before is None


def test_the_middle_of_several_looks_counts(scene, cals, monkeypatch):
    tracker = BoardTracker(cals)
    tracker.start()
    feed(tracker, scene, 8)
    scene.throw(40.0, 100.0)
    feed(tracker, scene, 6)
    real, n = tracker._locate, []

    def jumpy(*a):
        f = real(*a)
        n.append(1)
        if len(n) in (2, 5):
            f.x += 15.0                                              # two of the looks jump
        return f
    monkeypatch.setattr(tracker, "_locate", jumpy)
    feed(tracker, scene, 25)
    rec = tracker.throws[0]
    assert len(n) == tracker.p.settle_looks and math.dist((rec.x, rec.y), (40, 100)) < 4 and rec.before is None
