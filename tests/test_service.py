import math
import json
import urllib.error
import urllib.request

import pytest

import numpy as np

from tikka_vision import camera
from tikka_vision.engine import Engine
from tikka_vision.service import serve_in_thread


def call(base, path, method="GET", headers=None):
    req = urllib.request.Request(base + path, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def jcall(base, path, method="GET"):
    code, _, body = call(base, path, method)
    return code, json.loads(body)


@pytest.fixture
def api(scene, cals):
    azimuths = {"cam0": 30.0, "cam1": 150.0, "cam2": 270.0}
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, cals, azimuths=azimuths)
    engine.tracker.p.confirm_frames = 0
    server, _, base = serve_in_thread(engine)
    yield base, engine, scene
    server.shutdown()


def test_state_has_the_autodarts_shape(api):
    base, *_ = api
    code, s = jcall(base, "/api/state")
    assert code == 200 and s["connected"] is True and s["running"] is False and s["status"] == "Stopped"
    assert s["numThrows"] == 0 and s["throws"] == []


def test_start_throw_reset_stop(api):
    base, engine, scene = api
    assert jcall(base, "/api/start", "PUT")[1] == {"ok": True}
    for _ in range(8):
        engine.tick()
    scene.hand = True
    for _ in range(4):
        engine.tick()
    scene.hand = False
    scene.throw(0.0, 103.0)                        # a treble 20
    for _ in range(8):
        engine.tick()
    _, s = jcall(base, "/api/state")
    assert s["running"] and s["numThrows"] == 1
    t = s["throws"][0]
    assert t["segment"]["number"] == 20 and t["segment"]["multiplier"] == 3 and t["bouncer"] is False
    assert abs(t["coords"]["y"] - 103.0 / 170.0) < 0.05 and abs(t["coords"]["x"]) < 0.05
    jcall(base, "/api/reset", "POST")
    assert jcall(base, "/api/state")[1]["numThrows"] == 0
    jcall(base, "/api/stop", "PUT")
    assert jcall(base, "/api/state")[1]["status"] == "Stopped"


def test_cameras_calibration_and_image(api):
    base, *_ = api
    cams = jcall(base, "/api/cams/state")[1]
    assert set(cams) == {"cam0", "cam1", "cam2"} and all(c["calibrated"] for c in cams.values())
    assert set(jcall(base, "/api/config/calibration")[1]) == set(cams)
    code, headers, body = call(base, "/api/img/cams/cam0")
    assert code == 200 and headers["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
    assert call(base, "/api/img/cams/nope")[0] == 404
    assert call(base, "/api/nothing")[0] == 404


def test_cors_allows_a_scoreboard_on_another_port(api):
    base, *_ = api
    code, headers, _ = call(base, "/api/start", "OPTIONS", {"Origin": "http://127.0.0.1:8080", "Access-Control-Request-Method": "PUT"})
    assert code == 204 and headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8080" and "PUT" in headers["Access-Control-Allow-Methods"]


def test_autocalibrate_over_http_replaces_a_slightly_wrong_calibration(api, scene):
    base, engine, _ = api
    code, res = jcall(base, "/api/config/calibration/auto", "POST")
    assert code == 200 and res["ok"], res
    assert all(c["ok"] and c["change_mm"] < 3 and c["rms_mm"] < 1 for c in res["cameras"].values()), res
    assert all(c.method == "auto" for c in engine.calibrations.values())
    # an unknown camera is reported, not crashed on
    code, res = jcall(base, "/api/config/calibration/auto?camera=nope", "POST")
    assert code == 422 and res["cameras"]["nope"]["ok"] is False


def test_ring_autocalibrate_then_orient_over_http(scene, cals):
    azimuths = {}
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, {}, azimuths=azimuths, ring_spacing=120.0)
    engine.tracker.p.confirm_frames = 0
    from tikka_vision.autocal import AutoParams
    engine.auto_params = AutoParams(number_min_match=9.0)       # pretend the numbers cannot be read: the dart route
    server, _, base = serve_in_thread(engine)
    try:
        code, res = jcall(base, "/api/config/calibration/auto", "POST")
        assert code == 200 and res["ok"] and "needs_orientation" in res, res
        assert jcall(base, "/api/state")[1]["needsOrientation"] is True
        # one dart at the treble 20; the cameras see it in the ring's arbitrary turn
        jcall(base, "/api/start", "PUT")
        for _ in range(8):
            engine.tick()
        scene.hand = True
        for _ in range(4):
            engine.tick()
        scene.hand = False
        scene.throw(0.0, 103.0)
        for _ in range(8):
            engine.tick()
        assert engine.tracker.throws, "the dart was not seen"
        code, res = jcall(base, "/api/config/calibration/orient?number=20", "POST")
        assert code == 200 and res["ok"], res
        assert jcall(base, "/api/state")[1]["needsOrientation"] is False
        # after orienting, a dart in the 20 is scored as 20
        jcall(base, "/api/start", "PUT")
        for _ in range(8):
            engine.tick()
        scene.clear()
        for _ in range(10):
            engine.tick()
        scene.hand = True
        for _ in range(4):
            engine.tick()
        scene.hand = False
        scene.throw(0.0, 103.0)
        for _ in range(8):
            engine.tick()
        t = jcall(base, "/api/state")[1]["throws"][0]
        assert t["segment"]["number"] == 20 and t["segment"]["multiplier"] == 3
    finally:
        server.shutdown()


# ---- security: a web page the user visits must not be able to drive or read the service
def raw(base, path, method="GET", headers=None):
    return call(base, path, method, headers)


def test_cross_site_pages_cannot_change_state(api):
    base, engine, _ = api
    port = base.rsplit(":", 1)[1]
    for hdr in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
        for path, method in (("/api/start", "PUT"), ("/api/reset", "POST"), ("/api/config/calibration/auto", "POST"),
                             ("/api/config/calibration/orient", "POST")):
            code, _, _ = raw(base, path, method, hdr)
            assert code == 403, (hdr, path)
    assert engine.tracker.state == "stopped"
    # the scoreboard is a page on the same host (another port): allowed
    code, headers, _ = raw(base, "/api/start", "PUT", {"Origin": f"http://127.0.0.1:8080", "Sec-Fetch-Site": "same-site"})
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8080"


def test_other_sites_cannot_read_answers_or_camera_pictures(api):
    base, *_ = api
    for path in ("/api/state", "/api/img/cams/cam0", "/api/cams/state"):
        _, headers, _ = raw(base, path, "GET", {"Origin": "https://evil.example"})
        assert "Access-Control-Allow-Origin" not in headers, path


def test_a_rebound_host_name_is_refused(api):
    base, *_ = api
    code, _, _ = raw(base, "/api/state", "GET", {"Host": "evil.example"})
    assert code == 421
    for ok in ("192.168.1.50:3181", "localhost:3181", "my-pi.local:3181", "[::1]:3181"):
        assert raw(base, "/api/version", "GET", {"Host": ok})[0] == 200, ok


def test_bad_input_gets_a_clean_error(api):
    base, *_ = api
    assert jcall(base, "/api/config/calibration/orient?number=abc", "POST")[0] == 400
    assert jcall(base, "/api/config/calibration/orient?number=99", "POST")[0] == 400
    code, body = jcall(base, "/api/img/cams/..%2f..%2fetc", "GET")
    assert code == 404 and "error" in body
    # a stray exception never reaches the client as text
    code, _, body = raw(base, "/api/state", "GET")
    assert code == 200


def test_a_burst_of_clients_is_served_or_politely_refused(api):
    import threading
    base, *_ = api
    codes = []

    def hit():
        codes.append(raw(base, "/api/state")[0])

    ts = [threading.Thread(target=hit) for _ in range(80)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert set(codes) <= {200, 503} and codes.count(200) > 40


def test_metrics_show_how_the_service_is_doing(api):
    base, engine, scene = api
    jcall(base, "/api/start", "PUT")
    for _ in range(30):
        engine.tick()
    code, m = jcall(base, "/api/metrics")
    assert code == 200
    f = m["frames"]
    assert f["target_fps"] == 20 and f["frame_ms"]["p50"] > 0 and f["frame_ms"]["p99"] >= f["frame_ms"]["p50"] and f["budget_ms"] == 50.0
    assert f["load_pct"] > 0 and f["errors"] == 0          # how big depends on the machine: the simulator renders inside the tick
    assert m["process"]["rss_mb"] > 5 and m["process"]["threads"] >= 1
    assert set(m["cameras"]) == {"cam0", "cam1", "cam2"} and all(c["ok"] for c in m["cameras"].values())
    assert m["throws"] == {"detected": 0, "uncertain": 0, "evidence_kept": 0}
    # a dart shows up in the counts
    scene.hand = True
    for _ in range(4):
        engine.tick()
    scene.hand = False
    scene.throw(0.0, 103.0)
    for _ in range(8):
        engine.tick()
    assert jcall(base, "/api/metrics")[1]["throws"]["detected"] == 1


def test_prometheus_text_and_the_monitor_command(api, capsys):
    base, engine, _ = api
    for _ in range(5):
        engine.tick()
    code, headers, body = call(base, "/metrics")
    text = body.decode()
    assert code == 200 and "tikka_vision_frames_per_second" in text and 'tikka_vision_frame_ms{quantile="p99"}' in text
    assert all(len(l.split()) == 2 for l in text.strip().splitlines())
    from tikka_vision import cli
    cli.main(["--config", "none.toml", "monitor", "--once", "--port", base.rsplit(":", 1)[1]])
    out = capsys.readouterr().out
    assert "fps" in out and "cam0:" in out


# ---- the console and live settings
def test_console_screens_show_the_running_service(api, capsys):
    from tikka_vision import console
    base, engine, scene = api
    engine.config_info = {"config_file": "/x/config.toml", "port": 3181, "host": "0.0.0.0", "ring_spacing": 120.0, "cpu_affinity": [],
                          "cameras": [{"id": c, "device": f"usb:{i}", "azimuth": None, "size": "1280x720"} for i, c in enumerate(("cam0", "cam1", "cam2"))]}
    idle = "\n".join(t for t, _ in console.monitor_lines(console.Client(base).fetch()))
    assert "board stopped" in idle and "None" not in idle and "up 0h 0m" in idle
    jcall(base, "/api/start", "PUT")
    for _ in range(12):
        engine.tick()
    data = console.Client(base).fetch()
    mon = "\n".join(t for t, _ in console.monitor_lines(data))
    assert "PERFORMANCE" in mon and "load" in mon and "cam0" in mon and "THROWS" in mon
    assert "Throw" in "\n".join(t for t, _ in console.board_lines(data))
    cal = "\n".join(t for t, _ in console.calibration_lines(data))
    assert "cam1" in cal and "NOT CALIBRATED" not in cal
    lines, names = console.settings_lines(data, sel=1)
    assert "diff_threshold" in names and any(t.startswith(" >") for t, _ in lines)
    assert "board started" in "\n".join(t for t, _ in console.log_lines(data))
    console.print_once(console.Client(base))
    out = capsys.readouterr().out
    assert all(f"=== {n} ===" in out for n in console.SCREENS)


def test_a_setting_can_be_changed_while_running_and_is_saved(api, tmp_path):
    from tikka_vision import console, config
    base, engine, _ = api
    path = tmp_path / "config.toml"
    path.write_text('loop_fps = 20\n\n[server]\nport = 3181\n\n[detection]\ndiff_threshold = 28  # grey levels\n')
    engine.persist = lambda n, v: config.save_value(path, n, v, None if n == "loop_fps" else "detection")
    code, res = jcall(base, "/api/config/detection?name=diff_threshold&value=35", "PUT")
    assert code == 200 and res["value"] == 35.0 and engine.tracker.p.diff_threshold == 35.0
    assert "diff_threshold = 35.0" in path.read_text() and "[server]" in path.read_text()
    assert jcall(base, "/api/config/detection?name=min_area&value=120", "PUT")[1]["value"] == 120
    assert "min_area = 120" in path.read_text() and path.read_text().count("[detection]") == 1
    assert jcall(base, "/api/config/detection?name=loop_fps&value=15", "PUT")[0] == 200 and engine.fps == 15.0
    assert path.read_text().splitlines()[0] == "loop_fps = 15.0"
    for bad in ("name=diff_threshold&value=999", "name=diff_threshold&value=abc", "name=calibration_file&value=x", "name=join_px&value=-3"):
        assert jcall(base, "/api/config/detection?" + bad, "PUT")[0] == 400, bad
    assert jcall(base, "/api/config/detection?name=join_px&value=20", "PUT")[1]["value"] == 21       # an odd size
    # and a web page on another site cannot do it
    assert call(base, "/api/config/detection?name=min_area&value=30", "PUT", {"Origin": "https://evil.example"})[0] == 403
    assert console.step_value({"type": "int", "min": 1, "max": 10}, 3, 1) == 4
    assert console.step_value({"type": "float", "min": 0.0, "max": 1.0}, 0.5, 1) > 0.5


def test_config_file_edits_keep_the_rest(tmp_path):
    from tikka_vision import config
    p = tmp_path / "c.toml"
    p.write_text("# my pi\nring_spacing = 120\n\n[[cameras]]\nid = \"cam0\"\ndevice = \"usb:1-1\"\n")
    config.save_value(p, "loop_fps", 15.0)
    config.save_value(p, "min_area", 90, "detection")
    text = p.read_text()
    assert text.startswith("# my pi\nring_spacing = 120\nloop_fps = 15.0\n\n[[cameras]]") and text.rstrip().endswith("[detection]\nmin_area = 90")
    assert config.Config.load(p).detection.min_area == 90 and config.Config.load(p).loop_fps == 15.0


def test_the_printed_numbers_settle_the_orientation_without_a_dart(scene):
    """No hint, no dart: the ring of cameras reads the numbers on the board and scores a dart at once."""
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, {}, ring_spacing=120.0)
    engine.tracker.p.confirm_frames = 0
    server, _, base = serve_in_thread(engine)
    try:
        code, res = jcall(base, "/api/config/calibration/auto", "POST")
        assert code == 200 and res["ok"] and "needs_orientation" not in res, res
        assert all(c.get("orientation") == "numbers" for c in res["cameras"].values()), res
        assert jcall(base, "/api/state")[1]["needsOrientation"] is False
        jcall(base, "/api/start", "PUT")
        for _ in range(8):
            engine.tick()
        for target, name in (((0.0, 103.0), "T20"), ((31.83, 97.97), "T1"), ((-103.0, 0.0), "T11")):
            scene.hand = True
            for _ in range(4):
                engine.tick()
            scene.hand = False
            scene.throw(*target)
            for _ in range(8):
                engine.tick()
            assert jcall(base, "/api/state")[1]["throws"][-1]["segment"]["name"] == name
    finally:
        server.shutdown()


def test_record_then_replay_gives_the_same_throws(scene, cals, tmp_path):
    from tikka_vision.replay import replay
    engine = Engine({c.camera_id: camera.SimSource(scene, i, as_jpeg=True) for i, c in enumerate(scene.cameras)}, cals,
                    references_dir=tmp_path / "refs")
    server, _, base = serve_in_thread(engine)
    try:
        code, res = jcall(base, "/api/record?seconds=60", "POST")
        assert code == 200 and res["ok"]
        jcall(base, "/api/start", "PUT")
        def ticks(n, hand=False):
            scene.hand = hand
            for _ in range(n):
                engine.tick()
            scene.hand = False
        ticks(8)
        for x, y in ((0.0, 103.0), (-60.0, 50.0)):
            ticks(4, hand=True)
            scene.throw(x, y)
            ticks(8)
        live = [t.segment.name for t in engine.tracker.throws]
        ticks(4, hand=True)
        scene.clear()
        ticks(8)
        assert len(live) == 2
        out = replay(res["directory"], cals)
        assert out["turns"] == [live] and out["frames"] >= 30
        assert [e for _, e, _ in out["events"]] == ["Throw detected", "Throw detected", "Takeout finished"]
        m = jcall(base, "/api/metrics")[1]
        assert all(c["decode"] == "reduced" for c in m["cameras"].values())
    finally:
        server.shutdown()


def test_calibration_is_refused_while_darts_are_in_the_board(scene, cals, tmp_path):
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, {}, ring_spacing=120.0,
                    references_dir=tmp_path / "refs")
    assert engine.autocalibrate()["ok"]                       # empty board: calibrated, reference pictures saved
    before = {k: c.H.copy() for k, c in engine.calibrations.items()}
    scene.throw(30.0, 90.0)
    scene.throw(-80.0, -20.0)
    res = engine.autocalibrate()                              # e.g. at boot, with darts left in from last night
    assert not res["ok"] and "on the board" in res["message"]
    assert all((engine.calibrations[k].H == before[k]).all() for k in before)
    scene.clear()
    scene.gain = 0.8                                          # another light is no reason to refuse
    assert engine.autocalibrate()["ok"]


def test_a_stuck_white_balance_does_not_stop_calibration(scene, cals, tmp_path, monkeypatch):
    """Seen after a start in the dark: one camera gave twice the blue and two thirds of the red, and the empty board was
    taken for one with darts in it."""
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, {}, ring_spacing=120.0,
                    references_dir=tmp_path / "refs")
    assert engine.autocalibrate()["ok"]
    before = {k: c for k, c in engine.calibrations.items()}
    src, real = engine.sources["cam0"], engine.sources["cam0"].read
    monkeypatch.setattr(src, "read", lambda: np.clip(real() * np.array([2.1, 1.35, 0.68]), 0, 255).astype(np.uint8))
    res = engine.autocalibrate()
    assert res["ok"], res
    x, y = before["cam0"].to_image(60.0, 90.0)
    assert math.dist(engine.calibrations["cam0"].to_board(x, y), (60.0, 90.0)) < 1.0
    scene.throw(30.0, 90.0)                                   # and darts are still seen
    assert "on the board" in engine.autocalibrate()["message"]


def test_a_dropped_dart_reaches_the_scoreboard_as_a_miss(scene, cals):
    engine = Engine({c.camera_id: camera.SimSource(scene, i) for i, c in enumerate(scene.cameras)}, cals)
    engine.start()
    ticks = lambda n: [engine.tick() for _ in range(n)]
    ticks(8)
    scene.throw(0.0, 103.0)
    ticks(8)
    assert engine.tracker.throws and engine.snapshot()["throws"] == []          # found, not reported yet
    ticks(25)
    t = engine.snapshot()["throws"][0]
    assert t["segment"]["name"] == "T20" and t["bouncer"] is False
    scene.clear()
    ticks(8)
    s = engine.snapshot()
    assert s["numThrows"] == 1 and s["throws"][0]["bouncer"] is True and s["throws"][0]["segment"]["multiplier"] == 0
    assert s["status"] == "Throw"
