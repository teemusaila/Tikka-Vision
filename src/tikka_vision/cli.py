"""Command line: tikka-vision run | calibrate | autocalibrate | recalibrate | snapshot | cameras | simulate."""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import board, calibration as cal_mod, camera as cam_mod
from .config import Config
from .engine import Engine


def _config(args) -> Config:
    path = Path(args.config)
    if not path.exists():
        sys.exit(f"{path} not found. Copy config.example.toml to config.toml and edit it.")
    return Config.load(path)


def _open_sources(cfg: Config) -> dict:
    out = {}
    for c in cfg.cameras:
        if c.device.startswith("sim:"):
            sys.exit("sim: cameras are only for 'tikka-vision simulate'")
        if Path(c.device).suffix.lower() in (".mp4", ".avi", ".mkv", ".mov", ".png", ".jpg", ".jpeg"):
            out[c.id] = cam_mod.FileCamera(c.id, c.device)
        else:
            out[c.id] = cam_mod.UsbCamera(c.id, c.device, c.width, c.height, c.fps, c.exposure, decode_fps=cfg.loop_fps)
    return out


def _grab(source, frames: int = 5, timeout: float = 5.0) -> np.ndarray:
    """A clean still: the median of a few frames."""
    got, t0 = [], time.time()
    while len(got) < frames and time.time() - t0 < timeout:
        f = source.read()
        if f is not None:
            got.append(f)
        time.sleep(0.1)
    if not got:
        raise RuntimeError(f"{source.camera_id}: no frames")
    return np.median(np.stack(got), axis=0).astype(np.uint8)


# ---- commands
def cmd_run(args) -> None:
    from .service import serve
    cfg = _config(args)
    store = cal_mod.CalibrationStore(cfg.calibration_file)
    cals = store.load()
    missing = [c.id for c in cfg.cameras if c.id not in cals]
    if missing:      # still serve: POST /api/config/calibration/auto calibrates through the running service
        print(f"not calibrated yet: {', '.join(missing)}. POST /api/config/calibration/auto with the board empty and lit, or: tikka-vision autocalibrate")
    from . import hw
    if cfg.cpu_affinity and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(cfg.cpu_affinity))
        except OSError as e:
            print("could not pin to cores", cfg.cpu_affinity, e)
    workers = cfg.workers or hw.default_workers()
    engine = Engine(_open_sources(cfg), cals, cfg.detection, cfg.loop_fps, store, {c.id: c.azimuth for c in cfg.cameras if c.azimuth is not None},
                    cfg.references_dir, cfg.ring_spacing, workers, cfg.live_calibration)
    engine.config_info = {"config_file": str(Path(args.config).resolve()), "port": args.port or cfg.port, "host": args.host or cfg.host,
                          "cameras": [{"id": c.id, "device": c.device, "azimuth": c.azimuth, "size": f"{c.width}x{c.height}", "fps": c.fps} for c in cfg.cameras],
                          "ring_spacing": cfg.ring_spacing, "cpu_affinity": cfg.cpu_affinity, "calibration_file": cfg.calibration_file,
                          "allowed_hosts": cfg.allowed_hosts}
    from .config import save_value
    engine.persist = lambda name, value: save_value(args.config, name, value, None if name == "loop_fps" else "detection")
    print(f"Tikka Vision: {len(cfg.cameras)} cameras, {workers} workers, {cfg.loop_fps:g} frame sets/s", flush=True)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))      # how a service is stopped: close the cameras and save first
    serve(engine, args.host or cfg.host, args.port or cfg.port, allowed_hosts=tuple(cfg.allowed_hosts))


def cmd_monitor(args) -> None:
    """A line every few seconds from a running service: frame rate, time per frame against the time there is, CPU, memory, cameras, heat."""
    import json, time, urllib.request
    port = args.port or (_config(args).port if Path(args.config).exists() else 3181)
    url = f"http://127.0.0.1:{port}/api/metrics"
    print("fps  frame ms p50/p99 (budget)  load  cpu%  rss MB  cameras (fps, age)            temp  MHz   power  throws")
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                m = json.loads(r.read())
        except OSError as e:
            print(f"no answer from {url}: {e}")
            if args.once:
                sys.exit(1)
            time.sleep(args.interval)
            continue
        f, p, s = m["frames"], m["process"], m["system"]
        cams = " ".join(f"{cid}:{c.get('delivered_fps', '-')}/{c['frame_age_s'] if c['frame_age_s'] is not None else '-'}{'' if c['ok'] else '!'}" for cid, c in m["cameras"].items())
        power = "LOW!" if s.get("undervoltage") else "ok" if "undervoltage" in s else "-"
        print(f"{f['achieved_fps']:>4} {f['frame_ms']['p50'] or 0:>6}/{f['frame_ms']['p99'] or 0:<6} ({f['budget_ms']:g})  {f['load_pct']:>4}%  {p['cpu_pct_of_one_core']:>4}  {p['rss_mb']:>6}  {cams:<28} "
              f"{s.get('temp_c', '-'):>5} {s.get('cpu_mhz', '-'):>5}  {power:<5}  {m['throws']['detected']} ({m['throws']['uncertain']} unsure)", flush=True)
        if args.once:
            return
        time.sleep(args.interval)


def cmd_record(args) -> None:
    """Ask the running service to save every picture it examines for a while (then throw darts)."""
    import json, urllib.request
    port = args.port or _config(args).port
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/record?seconds={args.seconds}", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        res = json.loads(e.read())
    print(f"recording {res['seconds']:.0f} s to {res['directory']}  (start the board and throw; then: tikka-vision replay {res['directory']})" if res.get("ok") else res.get("message"))
    sys.exit(0 if res.get("ok") else 1)


def cmd_replay(args) -> None:
    """Run a recording through the tracker with the current calibration and settings, and print what it finds."""
    from .replay import replay
    cfg = _config(args)
    cals = cal_mod.CalibrationStore(args.calibration or cfg.calibration_file).load()
    res = replay(args.directory, cals, cfg.detection)
    for n, ev, names in res["events"]:
        print(f"frame {n:>5}  {ev:<18} {' '.join(names)}")
    print(f"{res['frames']} frame sets, {len(res['turns'])} turns: " + " | ".join(" ".join(t) or "-" for t in res["turns"]))


def cmd_console(args) -> None:
    """The terminal console: monitoring, performance, configuration and calibration of a running service."""
    from . import console
    port = args.port or (_config(args).port if Path(args.config).exists() else 3181)
    client = console.Client(args.url or f"http://127.0.0.1:{port}")
    if args.once or not sys.stdout.isatty():
        console.print_once(client)
    else:
        console.run(client)


def cmd_hwinfo(_args) -> None:
    from . import hw
    print(hw.report())


def cmd_cameras(_args) -> None:
    devs = cam_mod.list_devices()
    if not devs:
        print("No /dev/v4l/by-path entries (not Linux, or no cameras).")
    for stable, current in devs:
        print(f"{stable}  ->  {current}")


def cmd_snapshot(args) -> None:
    cfg = _config(args)
    c = next((c for c in cfg.cameras if c.id == args.camera), None)
    if c is None:
        sys.exit(f"no camera {args.camera} in the config")
    src = _open_sources(Config(cameras=[c]))[c.id]
    try:
        frame = _grab(src)
    finally:
        src.close()
    out = Path(args.out or f"{c.id}.png")
    cv2.imwrite(str(out), frame)
    print("saved", out)


def _parse_points(text: str) -> list[tuple[float, float]]:
    pts = [tuple(float(v) for v in chunk.split(",")) for chunk in text.replace(";", " ").split()]
    if any(len(p) != 2 for p in pts):
        raise ValueError("points look like 'x,y x,y x,y x,y'")
    return pts


def cmd_calibrate(args) -> None:
    cfg = _config(args)
    cam = next((c for c in cfg.cameras if c.id == args.camera), None)
    if cam is None:
        sys.exit(f"no camera {args.camera} in the config")
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"cannot read {args.image}")
    else:
        src = _open_sources(Config(cameras=[cam]))[cam.id]
        try:
            frame = _grab(src)
        finally:
            src.close()
    points = board.reference_points()
    if args.points:
        img_pts = _parse_points(args.points)
        if len(img_pts) != len(points):
            sys.exit(f"need {len(points)} points in this order: " + "; ".join(n for n, _ in points))
        h, w = frame.shape[:2]
        cal = cal_mod.fit(cam.id, (w, h), img_pts, [p for _, p in points])
    else:
        cal = cal_mod.calibrate_interactive(frame, cam.id, points)
        if cal is None:
            sys.exit("cancelled")
    refs = Path(cfg.references_dir)
    refs.mkdir(parents=True, exist_ok=True)
    ref = refs / f"{cam.id}.png"
    cv2.imwrite(str(ref), frame)
    cal.reference = ref.name
    cal_mod.CalibrationStore(cfg.calibration_file).update(cal)
    print(f"{cam.id}: calibrated, RMS error {cal.error_mm:.2f} mm (the reference points only; check darts too)")


def cmd_autocalibrate(args) -> None:
    """Calibrate from the board's rings, no clicking. The board must be empty and lit.

    With ring_spacing in the config (e.g. 120 for three cameras) all cameras are solved together and
    need no azimuth hint; one dart at the 20 and `tikka-vision orient` then settles the ring's turn.
    """
    from . import autocal
    cfg = _config(args)
    store = cal_mod.CalibrationStore(cfg.calibration_file)
    cals = store.load()
    ids = args.cameras or [c.id for c in cfg.cameras]
    hints = {c.id: c.azimuth for c in cfg.cameras if c.azimuth is not None}
    for spec in args.azimuth or []:
        cid, _, deg = spec.partition("=")
        hints[cid] = float(deg)
    frames = {}
    for cid in ids:
        cam = next((c for c in cfg.cameras if c.id == cid), None)
        if cam is None:
            sys.exit(f"no camera {cid} in the config")
        if args.image:
            frames[cid] = cv2.imread(args.image)
            continue
        src = _open_sources(Config(cameras=[cam], loop_fps=cfg.loop_fps))[cid]
        try:
            frames[cid] = _grab(src)
        finally:
            src.close()
    if cfg.ring_spacing and len(frames) == len(cfg.cameras) and len(frames) >= 2:
        results = autocal.autocalibrate_ring(frames, cfg.ring_spacing, hints, cals)
    else:
        results = {cid: autocal.autocalibrate(f, cid, hints.get(cid), cals.get(cid)) for cid, f in frames.items()}
    failed, needs_orient = False, False
    for cid, res in results.items():
        if not res.ok:
            print(f"{cid}: {res.message}")
            if res.candidates:
                print(f"    seen at azimuth {res.azimuth:.0f} deg in an arbitrary frame; the turn is one of {[round(x) for x in res.candidates]} (mod 360)")
            failed = True
            continue
        refs = Path(cfg.references_dir)
        refs.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(refs / f"{cid}.png"), frames[cid])
        res.cal.reference = f"{cid}.png"
        needs_orient |= bool(res.cal.meta.get("needs_orientation"))
        print(f"{cid}: calibrated, camera at azimuth {res.azimuth:.0f} deg, elevation {res.elevation:.0f} deg, focal {res.focal:.0f} px, "
              f"ring fit {res.rms_mm:.2f} mm, pattern match {res.match:.0%}")
        if not args.dry_run:
            cals[cid] = res.cal
    if not args.dry_run:
        store.save(cals)
    if needs_orient and not failed:
        print("The cameras agree with each other. Start the service, throw ONE dart at the 20, then run: tikka-vision orient")
    sys.exit(1 if failed else 0)


def cmd_orient(args) -> None:
    """After auto-calibrating a ring of cameras: throw one dart at the 20 and run this."""
    import json, urllib.request
    port = args.port or _config(args).port
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/config/calibration/orient?number={args.number}", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        res = json.loads(e.read())
    print(res["message"])
    sys.exit(0 if res["ok"] else 1)


def cmd_recalibrate(args) -> None:
    """The boot-time check: line the current empty-board image up with the one calibrated on."""
    cfg = _config(args)
    store = cal_mod.CalibrationStore(cfg.calibration_file)
    cals = store.load()
    ids = args.cameras or [c.id for c in cfg.cameras]
    sources = _open_sources(Config(cameras=[c for c in cfg.cameras if c.id in ids]))
    failed = False
    try:
        for cid in ids:
            cal = cals.get(cid)
            ref_path = Path(cfg.references_dir) / (cal.reference if cal else "")
            if cal is None or not ref_path.is_file():
                print(f"{cid}: no calibration or reference image, run 'tikka-vision calibrate {cid}'")
                failed = True
                continue
            ref = cv2.cvtColor(cv2.imread(str(ref_path)), cv2.COLOR_BGR2GRAY)
            cur = cv2.cvtColor(_grab(sources[cid]), cv2.COLOR_BGR2GRAY)
            new, shift, ok = cal_mod.refine_with_reference(ref, cur, cal)
            if not ok:
                print(f"{cid}: could not align with the reference (board covered? lights off?)")
                failed = True
            elif shift > args.max_shift:
                print(f"{cid}: moved {shift:.1f} px, more than --max-shift {args.max_shift}; calibrate again")
                failed = True
            else:
                print(f"{cid}: moved {shift:.1f} px" + ("" if args.dry_run else ", calibration updated"))
                cals[cid] = new
    finally:
        for s in sources.values():
            s.close()
    if not args.dry_run:
        store.save(cals)
    sys.exit(1 if failed else 0)


def cmd_simulate(args) -> None:
    """A scripted board with three simulated cameras: a demo without hardware, and a test bench for
    scoreboards. --serve exposes it on the API with a dart thrower running."""
    from .sim import Scene
    scene = Scene(seed=args.seed)
    cals = {}
    for cam in scene.cameras:
        pts = board.reference_points()
        cals[cam.camera_id] = cal_mod.fit(cam.camera_id, cam.size, cam.board_to_image([p for _, p in pts]).tolist(), [p for _, p in pts])
    sources = {c.camera_id: cam_mod.SimSource(scene, i) for i, c in enumerate(scene.cameras)}
    azimuths = {c.camera_id: float(np.degrees(np.arctan2(c.position[0], c.position[1])) % 360.0) for c in scene.cameras}
    engine = Engine(sources, cals, fps=args.fps, azimuths=azimuths)
    rng = np.random.default_rng(args.seed)

    def play_round():
        for _ in range(3):
            r, a = rng.uniform(0, 160), rng.uniform(0, 360)
            x, y = board.point_at(float(r), float(a))
            scene.hand = True; time.sleep(0.5)
            scene.throw(x, y)
            scene.hand = False; time.sleep(1.0)
        scene.hand = True; time.sleep(0.5)
        scene.clear()
        scene.hand = False; time.sleep(1.5)

    if args.serve:
        from .service import serve

        def sim_throw(q):
            scene.hand = True; time.sleep(0.4); scene.throw(float(q["x"]), float(q["y"])); scene.hand = False
            return {"ok": True}

        def thrower():
            while True:
                if engine.tracker.state != "stopped":
                    play_round()
                else:
                    time.sleep(0.5)
        threading.Thread(target=thrower, daemon=True).start()
        print(f"Simulated board on http://127.0.0.1:{args.port}  (PUT /api/start to begin; POST /sim/throw?x=0&y=103 throws a dart)")
        serve(engine, "127.0.0.1", args.port, extra={("POST", "/sim/throw"): sim_throw})
        return

    engine.start()
    last = 0
    t = threading.Thread(target=lambda: [play_round() for _ in range(args.rounds)], daemon=True)
    t.start()
    while t.is_alive():
        engine.tick()
        s = engine.snapshot()
        if s["numThrows"] != last:
            print(f"{s['event']:<18} " + " ".join(th["segment"]["name"] for th in s["throws"]))
            last = s["numThrows"]
        time.sleep(1.0 / args.fps)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="tikka-vision", description=__doc__)
    p.add_argument("--config", default="config.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run", help="run the scoring service"); s.add_argument("--host"); s.add_argument("--port", type=int); s.set_defaults(fn=cmd_run)
    s = sub.add_parser("monitor", help="live performance of a running service, one line every few seconds")
    s.add_argument("--interval", type=float, default=2.0); s.add_argument("--port", type=int); s.add_argument("--once", action="store_true"); s.set_defaults(fn=cmd_monitor)
    s = sub.add_parser("record", help="save the pictures the running service examines, to replay them later")
    s.add_argument("--seconds", type=float, default=60.0); s.add_argument("--port", type=int); s.set_defaults(fn=cmd_record)
    s = sub.add_parser("replay", help="run a recording through the tracker again and print the throws it finds")
    s.add_argument("directory"); s.add_argument("--calibration", help="calibration file, default the configured one"); s.set_defaults(fn=cmd_replay)
    s = sub.add_parser("console", help="terminal console: performance, board, calibration, settings, log of a running service (the Tikka Vision 'ad')")
    s.add_argument("--url", help="the service, default http://127.0.0.1:PORT"); s.add_argument("--port", type=int)
    s.add_argument("--once", action="store_true", help="print every screen once and exit"); s.set_defaults(fn=cmd_console)
    s = sub.add_parser("hwinfo", help="what this machine offers (cores, NEON, RAM, GPU, USB) and how Tikka Vision uses it"); s.set_defaults(fn=cmd_hwinfo)
    s = sub.add_parser("cameras", help="list cameras by USB port"); s.set_defaults(fn=cmd_cameras)
    s = sub.add_parser("snapshot", help="save a still from a camera"); s.add_argument("camera"); s.add_argument("-o", "--out"); s.set_defaults(fn=cmd_snapshot)
    s = sub.add_parser("calibrate", help="calibrate a camera by clicking the reference points")
    s.add_argument("camera"); s.add_argument("--image", help="use this saved picture instead of the camera")
    s.add_argument("--points", help="pixel positions 'x,y x,y ...' in reference-point order, instead of clicking"); s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("autocalibrate", help="calibrate from the board's rings, no clicking (empty, lit board)")
    s.add_argument("cameras", nargs="*"); s.add_argument("--azimuth", action="append", metavar="CAM=DEG",
                   help="where a camera stands, degrees clockwise from the 20 as seen from above (to within 18); also settable per camera in the config")
    s.add_argument("--image", help="use this saved picture instead of the camera"); s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_autocalibrate)
    s = sub.add_parser("orient", help="after autocalibrate of a camera ring: set the board's turn from one dart thrown at the 20")
    s.add_argument("--number", type=int, default=20); s.add_argument("--port", type=int); s.set_defaults(fn=cmd_orient)
    s = sub.add_parser("recalibrate", help="re-align calibrations to the reference pictures (run at boot)")
    s.add_argument("cameras", nargs="*"); s.add_argument("--max-shift", type=float, default=40.0)
    s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_recalibrate)
    s = sub.add_parser("simulate", help="run against simulated cameras"); s.add_argument("--serve", action="store_true")
    s.add_argument("--port", type=int, default=3181); s.add_argument("--rounds", type=int, default=2)
    s.add_argument("--fps", type=float, default=20.0); s.add_argument("--seed", type=int, default=1); s.set_defaults(fn=cmd_simulate)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
