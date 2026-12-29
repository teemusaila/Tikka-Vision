"""Runs the cameras and the tracker, and answers for the API."""
from __future__ import annotations

import math
import resource
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import autocal, board
from . import hw
from .calibration import CalibrationStore, CameraCalibration
from .camera import JpegFrame, to_bgr
from .detection import Prepared, global_change, match_colours, small_mask
from .detection import DetectionParams
import dataclasses
from .livecal import LiveCalibrator
from .tracker import BoardTracker


class Engine:
    def __init__(self, sources: dict, calibrations: dict[str, CameraCalibration],
                 params: DetectionParams | None = None, fps: float = 20.0,
                 store: CalibrationStore | None = None, azimuths: dict[str, float] | None = None,
                 references_dir: str | Path | None = None, ring_spacing: float | None = None, workers: int = 1, live_calibration: bool = False):
        self.sources = sources
        self.calibrations = calibrations
        if workers > 1:
            cv2.setNumThreads(1)       # the cameras are worked on in parallel; OpenCV's own threads on top would only fight for the cores
        self.tracker = BoardTracker({c: calibrations[c] for c in sources if c in calibrations}, params, workers=workers)
        self.fps = fps
        self.store = store                       # where auto-calibration saves its result
        self.azimuths = azimuths or {}           # configured camera positions, the hint for auto-calibration
        self.references_dir = Path(references_dir) if references_dir else None
        self.auto_params = None                  # autocal.AutoParams to override the defaults
        self.ring_spacing = ring_spacing         # cameras stand evenly around the board, this many degrees apart (e.g. 120)
        self.lock = threading.RLock()
        self.live = LiveCalibrator() if live_calibration else None   # keeps measuring the calibration during play
        self.live_every = 5.0                    # seconds between measurements (one camera each)
        self.light_settle = 5.0                  # seconds the light must have been steady: the cameras adapt to a change
        self.live_skipped = ""                   # why the last chance to measure was passed over
        self._live_thread: threading.Thread | None = None
        self._live_next = 0.0
        self._live_turn = 0
        self._live_gen = 0                       # goes up with every full calibration: a measurement from before it is dropped
        self._live_unsaved = False
        self._live_saved = float("-inf")
        self._light: dict[str, float] = {}       # each camera's brightness, and since when it has been steady
        self._light_since = time.monotonic()
        self._thread: threading.Thread | None = None
        self._run = False
        self.last_tick = 0.0
        self.ticks = 0
        self.tick_ms: deque[float] = deque(maxlen=400)          # time one frame set took (read + examine), newest last
        self._tick_times: deque[float] = deque(maxlen=400)      # when each finished, for the achieved rate
        self._started = time.monotonic()     # not the time of day: a Pi has no battery clock and starts in 1970
        self._cpu_mark = (time.time(), self._cpu_seconds())
        self._cam_mark: dict[str, tuple[int, int]] = {}         # per camera: (grabbed, delivered) at the last sample
        self._sampled = {"cpu": 0.0, "cams": {}}                # rates measured by the engine itself, so readers do not disturb each other
        self._rec = None                                        # (until, directory, count) while pictures are being recorded
        self._last_frames: dict = {}                            # the pictures examined last, to skip a tick when none is new
        self._last_error_print = 0.0
        self.errors = 0
        self.total_throws = self.uncertain_throws = 0
        self.events: deque[tuple[float, str]] = deque(maxlen=100)   # what happened, for the console
        self.config_info: dict = {}                              # what config.toml said (cameras, ports ...), set by the command line
        self.persist = None                                      # called with (name, value) when a setting is changed live

    # ---- loop
    def tick(self) -> list[str]:
        t0 = time.perf_counter()
        self._sample()
        frames = {}
        for cid, s in self.sources.items():
            f = s.read()
            if f is not None and (not hasattr(s, "age") or s.age() < 2.0):    # a camera that went quiet sits this one out
                frames[cid] = f
        if not frames:
            return []
        if all(self._last_frames.get(c) is f for c, f in frames.items()):     # no camera has a new picture yet: nothing to look at
            return []
        self._last_frames = dict(frames)
        if self._rec:
            self._record(frames)
        with self.lock:
            before = len(self.tracker.throws)
            events = self.tracker.process(frames)
            if len(self.tracker.throws) > before:
                last = self.tracker.throws[-1]
                self.total_throws += 1
                unsure = last.spread > 20.0 or len(last.cameras) < 2
                self.uncertain_throws += unsure
                self.log(f"dart {last.segment.name} at ({last.x:.0f}, {last.y:.0f}) mm, {len(last.cameras)} cameras, spread {last.spread:.0f} mm" + ("  UNSURE" if unsure else ""))
            elif events:
                for ev in events:
                    if ev != "Throw detected":
                        self.log(ev.lower())
        self.last_tick, self.ticks = time.time(), self.ticks + 1
        self._live_tick()
        self.tick_ms.append((time.perf_counter() - t0) * 1000.0)
        self._tick_times.append(self.last_tick)
        return events

    def run_forever(self) -> None:
        self._run = True
        period = 1.0 / self.fps
        while self._run:
            t0 = time.monotonic()
            if self.tracker.state == "stopped" and not self._rec:   # nothing to watch: look about twice a second
                self._sample()
                time.sleep(0.5)
                continue
            try:
                self.tick()
            except Exception as e:                      # one bad frame must not kill the service
                self.errors += 1
                if time.time() - self._last_error_print > 30.0:      # say it, but not fifteen times a second
                    self._last_error_print = time.time()
                    print(f"tick failed ({self.errors} so far): {e!r}", flush=True)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def start_loop(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run_forever, name="engine", daemon=True)
        self._thread.start()

    def stop_loop(self) -> None:
        self._run = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def evidence_image(self, throw_id: int, camera_id: str) -> bytes | None:
        """The picture a recent throw was found in, with the tip marked and the score written on it (JPEG)."""
        with self.lock:
            rec = next((r for r in self.tracker.evidence if r.id == throw_id), None)
            cal = self.calibrations.get(camera_id)
            frame = rec.frames.get(camera_id) if rec else None
        if rec is None or frame is None or cal is None:
            return None
        img = to_bgr(frame).copy()
        px, py = (int(round(v)) for v in cal.to_image(rec.x, rec.y))
        cv2.circle(img, (px, py), 12, (0, 229, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(img, (px, py), (0, 122, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        label = f"{rec.segment.name}  spread {rec.spread:.0f} mm  cameras {len(rec.cameras)}"
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def close(self) -> None:
        self.stop_loop()                                    # first: the loop uses the tracker's workers
        self.tracker.close()
        if self._live_thread:
            self._live_thread.join(timeout=5.0)
        with self.lock:
            self._live_save()
        for s in self.sources.values():
            s.close()

    # ---- control (names follow the Autodarts API)
    def log(self, text: str) -> None:
        self.events.append((time.time(), text))

    def start(self) -> None:
        with self.lock:
            self.tracker.start()
        self.log("board started")

    def stop(self) -> None:
        with self.lock:
            self.tracker.stop()
            self._live_save()
        self.log("board stopped")

    def reset(self) -> None:
        with self.lock:
            self.tracker.reset()
        self.log("reset")

    # ---- settings that can be changed while running (name: (type, lowest, highest))
    TUNABLE = {
        "diff_threshold": (float, 8, 80), "min_area": (int, 20, 2000), "stable_frames": (int, 1, 10), "confirm_frames": (int, 0, 60),
        "tip_inset_px": (float, 0, 15), "join_px": (int, 5, 61), "motion_fraction": (float, 0.0002, 0.02),
        "motion_threshold": (float, 4, 40), "clear_area": (int, 0, 200), "small_min_area": (int, 1, 100),
        "small_threshold_scale": (float, 0.3, 1.0), "max_radius_mm": (float, 170, 400), "loop_fps": (float, 2, 30),
    }

    def set_detection(self, name: str, raw) -> dict:
        """Change one detection setting now (and in config.toml when the service was started from one)."""
        if name not in self.TUNABLE:
            return {"ok": False, "message": f"{name} cannot be changed here"}
        kind, lo, hi = self.TUNABLE[name]
        try:
            value = kind(float(raw)) if kind is int else float(raw)
        except (TypeError, ValueError):
            return {"ok": False, "message": f"{raw!r} is not a number"}
        if not lo <= value <= hi:
            return {"ok": False, "message": f"{name} must be between {lo} and {hi}"}
        if name == "join_px" and value % 2 == 0:
            value += 1                                   # an odd size keeps the join centred
        with self.lock:
            if name == "loop_fps":
                self.fps = value
                for s in self.sources.values():           # the cameras hand on (and decode) pictures at the same rate
                    if hasattr(s, "set_rate"):
                        s.set_rate(value)
            else:
                setattr(self.tracker.p, name, value)
        if self.persist:
            try:
                self.persist("loop_fps" if name == "loop_fps" else name, value)
            except OSError as exc:
                return {"ok": True, "message": f"set, but could not be saved to the config file: {exc}", "value": value}
        self.log(f"{name} = {value}")
        return {"ok": True, "message": "set", "value": value}

    def config_view(self) -> dict:
        det = dataclasses.asdict(self.tracker.p)
        return {**self.config_info, "loop_fps": self.fps, "detection": det,
                "tunable": {k: {"type": t.__name__, "min": lo, "max": hi} for k, (t, lo, hi) in self.TUNABLE.items()},
                "workers": getattr(self.tracker._pool, "_max_workers", 1) if self.tracker._pool else 1,
                "calibrations": {cid: {"method": c.method, "error_mm": round(c.error_mm, 3), "created": c.created,
                                       **{k: round(v, 1) for k, v in c.meta.items() if k in ("azimuth", "elevation", "focal_px") and isinstance(v, (int, float))},
                                       "needs_orientation": bool(c.meta.get("needs_orientation"))} for cid, c in self.calibrations.items()}}

    # ---- calibration
    def autocalibrate(self, camera_ids: list[str] | None = None, force: bool = False, max_change_mm: float = 25.0) -> dict:
        """Calibrate cameras from the board's rings (the board must be empty and lit).

        A camera that already has a calibration must come out within max_change_mm of it, else the
        new result is refused (unless force): a wrong result is worse than an old one.
        """
        ids = camera_ids or list(self.sources)
        report, changed, frames_by_id = {}, False, {}
        if not force and (self.tracker.throws or self.tracker.state == "takeout"):
            return {"ok": False, "message": "darts are in the board: pull them first",
                    "cameras": {c: {"ok": False, "message": "darts are in the board: pull them first"} for c in ids}}
        for cid in ids:
            src = self.sources.get(cid)
            if src is None:
                report[cid] = {"ok": False, "message": "no such camera"}
                continue
            got = []
            for _ in range(3):
                f = src.read()
                if f is not None:
                    got.append(to_bgr(f))
                time.sleep(0.05)
            if not got:
                report[cid] = {"ok": False, "message": "no picture from the camera"}
                continue
            frames_by_id[cid] = self._usual_colours(cid, np.median(np.stack(got), axis=0).astype(np.uint8))
        if not force:
            busy = [cid for cid, f in frames_by_id.items() if self._occupied(cid, f)]
            if busy:                                      # a calibration made around darts is worse than the one we have
                msg = "something is on the board (darts left in?): kept the calibration"
                self.log(f"calibration skipped: {msg} ({', '.join(busy)})")
                return {"ok": False, "message": msg, "cameras": {c: {"ok": False, "message": msg} for c in ids}}
        # the whole ring at once when the cameras are known to stand evenly around the board
        results: dict[str, autocal.AutoResult] = {}
        if self.ring_spacing and len(frames_by_id) >= 2 and len(frames_by_id) == len(self.sources):
            results = autocal.autocalibrate_ring(frames_by_id, self.ring_spacing, self.azimuths, self.calibrations, self.auto_params)
        else:
            for cid, frame in frames_by_id.items():
                results[cid] = autocal.autocalibrate(frame, cid, self.azimuths.get(cid), self.calibrations.get(cid), self.auto_params)
        for cid, res in results.items():
            prior = self.calibrations.get(cid)
            entry = {"ok": res.ok, "message": res.message, "rms_mm": round(res.rms_mm, 3), "azimuth": None if res.azimuth is None else round(res.azimuth, 1),
                     "elevation": None if res.elevation is None else round(res.elevation, 1), "focal_px": None if res.focal is None else round(res.focal, 1),
                     "pattern_match": round(res.match, 3)}
            if res.ok and "bull_mm" in res.cal.meta:
                entry["bull_mm"] = res.cal.meta["bull_mm"]          # independent check: where the bull lands, mm from the middle
            if res.ok and res.cal.meta.get("needs_orientation"):
                entry["needs_orientation"] = True
            if res.ok and res.cal.meta.get("orientation"):
                entry["orientation"] = res.cal.meta["orientation"]          # "numbers": read from the printed numbers
            if res.ok and prior is not None and not force and not res.cal.meta.get("needs_orientation"):
                diff = _mean_difference_mm(prior, res.cal)
                entry["change_mm"] = round(diff, 2)
                if diff > max_change_mm:
                    entry.update(ok=False, message=f"the new calibration differs from the old one by {diff:.0f} mm; kept the old (use force to accept)")
            if entry["ok"]:
                with self.lock:
                    self.calibrations[cid] = res.cal
                    self.tracker.cals[cid] = res.cal
                    if self.references_dir:
                        self.references_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(self.references_dir / f"{cid}.png"), frames_by_id[cid])
                        res.cal.reference = f"{cid}.png"
                    changed = True
            report[cid] = entry
        for cid, r in report.items():
            self.log(f"calibration {cid}: " + ("ok" if r["ok"] else r["message"][:80]))
        if changed:
            with self.lock:
                self._live_restart()
                if self.store:
                    self.store.save(self.calibrations)
                self.tracker.reset()               # the references were taken with the old calibration
        out = {"ok": all(r["ok"] for r in report.values()), "cameras": report}
        if any(r.get("needs_orientation") for r in report.values()):
            out["needs_orientation"] = "throw one dart at the 20, then POST /api/config/calibration/orient"
        return out

    def _reference(self, cid: str) -> np.ndarray | None:
        """The empty-board picture this camera was calibrated on."""
        cal = self.calibrations.get(cid)
        if cal is None or not cal.reference or self.references_dir is None:
            return None
        return cv2.imread(str(self.references_dir / cal.reference))

    def _usual_colours(self, cid: str, frame: np.ndarray) -> np.ndarray:
        """The picture with the colour balance of the empty-board picture. A camera's automatic white balance can get
        stuck (seen after a start in the dark: twice the blue, two thirds of the red); neither the rings' red and green nor what is
        on the board should depend on that."""
        ref = self._reference(cid)
        return frame if ref is None or ref.shape != frame.shape else match_colours(frame, ref)

    def _occupied(self, cid: str, frame: np.ndarray) -> bool:
        """Compared with the empty-board picture this camera was calibrated on: is something small on the board now?
        A few compact changes are darts. Changes all over are another light or a moved camera, which is exactly when
        calibrating is wanted, so those do not count."""
        cal, ref = self.calibrations.get(cid), self._reference(cid)
        if ref is None or ref.shape != frame.shape:
            return False
        a, b = Prepared(ref), Prepared(frame)
        if global_change(a, b, self.tracker.p):
            return False
        m = small_mask(a, b, self.tracker.p)
        # Only the board's face counts: the room behind it changes with the daylight.
        sy, sx = m.shape[0] / frame.shape[0], m.shape[1] / frame.shape[1]
        poly = np.array([[cal.to_image(*board.point_at(175.0, ang))] for ang in range(0, 360, 10)], np.float64).reshape(-1, 2)
        face = np.zeros(m.shape, np.uint8)
        cv2.fillPoly(face, [np.round(poly * [sx, sy]).astype(np.int32)], 1)
        m = m & (face > 0)
        if m.sum() < 12:
            return False
        cells = cv2.resize(m.astype(np.uint8) * 255, (8, 6), interpolation=cv2.INTER_AREA) > 5
        return int(cells.sum()) <= 10

    def needs_orientation(self) -> bool:
        return any(c.meta.get("needs_orientation") for c in self.calibrations.values())

    def orient(self, number: int = 20) -> dict:
        """Settle the turn of the whole ring of cameras: the last dart thrown was aimed at `number`."""
        with self.lock:
            if not self.tracker.throws:
                return {"ok": False, "message": "throw a dart at the %d first (the board must be started)" % number}
            last = self.tracker.throws[-1]
            fixed, off = autocal.orient(self.calibrations, last.x, last.y, number)
            if off > 9.0:
                return {"ok": False, "message": f"that dart was {off:.0f} degrees from the middle of the {number}: aim at the {number} and try again"}
            self.calibrations.update(fixed)
            self.tracker.cals.update(fixed)
            self._live_restart()
            if self.store:
                self.store.save(self.calibrations)
            self.tracker.reset()
        self.log("orientation set")
        return {"ok": True, "message": "orientation set", "off_centre_deg": round(off, 1)}

    # ---- live calibration: measure again and again while the board is empty, and follow the median
    def _live_restart(self) -> None:
        self._live_gen += 1
        self._live_unsaved = False
        if self.live:
            self.live.clear()

    def _live_save(self) -> None:
        if self._live_unsaved and self.store:
            try:
                self.store.save(self.calibrations)
            except OSError as e:                            # a full or read-only card must not stop the board from stopping
                self.log(f"live calibration could not be saved: {e}")
            self._live_unsaved, self._live_saved = False, time.monotonic()

    def _live_ready(self) -> bool:
        """The board is empty and nothing has moved for a moment."""
        t = self.tracker
        return t.state == "throw" and not t.throws and t._ref is not None and t._calm >= max(10, t.p.stable_frames)

    def _live_tick(self) -> None:
        """Called for every frame set, so it only decides; the measuring is done on a thread of its own."""
        if self.live is None:
            return
        now = time.monotonic()
        for cid, g in (self.tracker._prev or {}).items():
            level, was = float(g.small[::6, ::6].mean()), self._light.get(cid)
            if was is None or abs(level - was) > 1.0 + 0.06 * was:
                self._light[cid], self._light_since = level, now
        if now < self._live_next or (self._live_thread and self._live_thread.is_alive()):
            return
        if now - self._light_since < self.light_settle or not self._live_ready() or self._rec:
            return
        ids = [c for c in self.sources if c in self.calibrations and self.calibrations[c].method == "auto"]
        if not ids or self.needs_orientation():
            return
        self._live_next = now + self.live_every
        self._live_turn += 1
        self._live_thread = threading.Thread(target=self._live_measure, args=(ids[self._live_turn % len(ids)],), name="live-cal", daemon=True)
        self._live_thread.start()

    def _live_measure(self, cid: str) -> None:
        try:
            self.live_skipped = self._live_step(cid) or ""
        except Exception as e:                              # never at the cost of the game
            self.live_skipped = f"{cid}: {e!r}"

    def _live_step(self, cid: str) -> str | None:
        """Measure one camera and take the result over if it is worth it. Returns why not, when it was skipped."""
        with self.lock:
            gen, calm, active = self._live_gen, self.tracker._calm, self.calibrations[cid]
        got = []
        for _ in range(3):
            f = self.sources[cid].read()
            if f is not None:
                got.append(to_bgr(f))
            time.sleep(0.05)
        with self.lock:                                     # a hand or a dart arrived while the pictures were taken
            if not self._live_ready() or self.tracker._calm < calm:
                return f"{cid}: something moved"
        if not got:
            return f"{cid}: no picture"
        frame = self._usual_colours(cid, np.median(np.stack(got), axis=0).astype(np.uint8))
        if not self._lit(active, frame):
            return f"{cid}: the light is not as it was when the camera was calibrated (are the LEDs on?)"
        if self._occupied(cid, frame):
            return f"{cid}: something is on the board"
        res = autocal.autocalibrate(frame, cid, None, active, self.auto_params)
        if not res.ok:
            return f"{cid}: {res.message}"
        with self.lock:
            if gen != self._live_gen:
                return f"{cid}: calibrated meanwhile"
            new = self.live.add(active, res.cal)
            if new is None:
                return None
            if not self._live_ready():                      # never in the middle of a turn: the next measurement brings it again
                return f"{cid}: a turn has begun"
            by = _mean_difference_mm(active, new)
            self.calibrations[cid] = self.tracker.cals[cid] = new
            self._live_unsaved = True
            if time.monotonic() - self._live_saved > 600.0:      # spare the SD card; the rest is saved when the board stops
                self._live_save()
        self.log(f"live calibration {cid}: corrected by {by:.1f} mm")
        return None

    def _lit(self, cal: CameraCalibration, frame: np.ndarray) -> bool:
        """The board's face is about as bright as in the picture the calibration was made on (taken with the LEDs on)."""
        if not cal.reference or self.references_dir is None:
            return True
        ref = cv2.imread(str(self.references_dir / cal.reference))
        if ref is None or ref.shape != frame.shape:
            return True
        poly = np.array([cal.to_image(*board.point_at(170.0, a)) for a in range(0, 360, 10)])
        face = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(face, [np.round(poly).astype(np.int32)], 1)
        a, b = (float(np.mean(cv2.mean(i, face)[:3])) for i in (ref, frame))
        return 0.75 * a <= b <= 1.33 * a

    def live_view(self) -> dict:
        with self.lock:
            return {"on": self.live is not None, "skipped": self.live_skipped, "cameras": dict(self.live.status) if self.live else {}}

    # ---- state
    def snapshot(self) -> dict:
        with self.lock:
            t = self.tracker
            throws = [{
                "segment": {"name": r.segment.name, "number": r.segment.number, "multiplier": r.segment.multiplier},
                "coords": {"x": r.x / board.R_DOUBLE_OUT, "y": r.y / board.R_DOUBLE_OUT},   # units of the outer double radius
                "mm": {"x": r.x, "y": r.y}, "spread": r.spread, "cameras": r.cameras, "bouncer": r.dropped,
                "id": r.id, "uncertain": not r.dropped and (r.spread > 20.0 or len(r.cameras) < 2),      # the cameras disagreed: worth a look and a tap-to-correct
            } for r in t.reported]
            return {"connected": True, "running": t.state != "stopped", "status": "Throw" if t.state == "takeout" and len(throws) < 3 and not t._pulling else t.status, "event": t.event,
                    "numThrows": len(throws), "throws": throws, "needsOrientation": self.needs_orientation()}

    def _sample(self) -> None:
        """Every couple of seconds: this process's CPU share and each camera's rates."""
        now = time.time()
        wall0, cpu0 = self._cpu_mark
        if now - wall0 < 2.0:
            return
        cpu = self._cpu_seconds()
        cams = {}
        for cid, s in self.sources.items():
            if hasattr(s, "grabbed"):
                g, d = self._cam_mark.get(cid, (s.grabbed, s.delivered))
                cams[cid] = (round((s.grabbed - g) / (now - wall0), 1), round((s.delivered - d) / (now - wall0), 1))
                self._cam_mark[cid] = (s.grabbed, s.delivered)
        self._sampled = {"cpu": round(100.0 * (cpu - cpu0) / (now - wall0), 1), "cams": cams}
        self._cpu_mark = (now, cpu)

    # ---- recording real pictures, to replay them through the tracker later (tikka-vision replay)
    def record(self, seconds: float) -> dict:
        if self.references_dir is None:
            return {"ok": False, "message": "no captures directory configured"}
        seconds = max(1.0, min(180.0, float(seconds)))
        d = self.references_dir.parent / "recordings" / time.strftime("%Y%m%d-%H%M%S")
        for cid in self.sources:
            (d / cid).mkdir(parents=True, exist_ok=True)
        (d / "index.csv").write_text("n,time\n")
        self._rec = [time.time() + seconds, d, 0]
        self.log(f"recording {seconds:.0f} s to {d}")
        return {"ok": True, "directory": str(d), "seconds": seconds}

    def _record(self, frames: dict) -> None:
        until, d, n = self._rec
        if time.time() > until:
            self._rec = None
            self.log(f"recorded {n} frame sets")
            return
        for cid, f in frames.items():
            data = f.data if isinstance(f, JpegFrame) else cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            (d / cid / f"{n:06d}.jpg").write_bytes(data.tobytes())
        with open(d / "index.csv", "a") as fh:
            fh.write(f"{n},{time.time():.3f}\n")
        self._rec[2] = n + 1

    @staticmethod
    def _cpu_seconds() -> float:
        r = resource.getrusage(resource.RUSAGE_SELF)
        return r.ru_utime + r.ru_stime

    def metrics(self) -> dict:
        """How the service is doing: frame rate, how long a frame takes against the time it has, CPU and memory of this
        process, per-camera rates and the machine's temperature, clock and power."""
        now = time.time()
        ms = sorted(self.tick_ms)
        q = lambda p: round(ms[min(len(ms) - 1, int(len(ms) * p))], 2) if ms else None
        recent = [t for t in self._tick_times if now - t <= 5.0]
        achieved = round((len(recent) - 1) / (recent[-1] - recent[0]), 1) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        budget = 1000.0 / self.fps
        cpu_pct = self._sampled["cpu"]                      # of one core: 100 = one core busy
        try:                                                       # Linux: the current resident size
            rss = round(int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 1024, 1)
        except (OSError, StopIteration):                            # elsewhere: the peak (bytes on macOS, kB on Linux)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss = round(peak / (1048576 if sys.platform == "darwin" else 1024), 1)
        cams = {}
        for cid, s in self.sources.items():
            age = s.age() if hasattr(s, "age") else 0.0
            entry = {"ok": age < 2.0, "frame_age_s": None if age == float("inf") else round(age, 2)}
            if hasattr(s, "grabbed"):
                if cid in self._sampled["cams"]:
                    entry["camera_fps"], entry["delivered_fps"] = self._sampled["cams"][cid]
                entry["reopens"] = s.reopens
            if hasattr(s, "lazy"):
                entry["decode"] = "reduced" if s.lazy else "full"
            cams[cid] = entry
        return {
            "uptime_s": round(time.monotonic() - self._started), "state": self.tracker.state,
            "frames": {"target_fps": self.fps, "achieved_fps": achieved, "frame_ms": {"p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": round(ms[-1], 2) if ms else None},
                       "budget_ms": round(budget, 1), "load_pct": round(100.0 * (q(0.5) or 0) / budget, 1), "errors": self.errors},
            "process": {"cpu_pct_of_one_core": cpu_pct, "rss_mb": rss, "threads": threading.active_count()},
            "cameras": cams,
            "throws": {"detected": self.total_throws, "uncertain": self.uncertain_throws, "evidence_kept": len(self.tracker.evidence)},
            "system": hw.live(),
        }

    def cameras(self) -> dict:
        out = {}
        for cid, s in self.sources.items():
            age = s.age() if hasattr(s, "age") else 0.0
            cal = self.calibrations.get(cid)
            out[cid] = {"ok": age < 2.0, "frame_age_s": None if age == float("inf") else round(age, 2),
                        "calibrated": cal is not None, "calibration_error_mm": None if cal is None else round(cal.error_mm, 3)}
        return out


def _mean_difference_mm(a: CameraCalibration, b: CameraCalibration) -> float:
    """How far apart two calibrations of the same camera put points on the board (mean over a grid)."""
    ia = np.linalg.inv(a.H)
    d = []
    for r in (0, 50, 100, 150):
        for ang in range(0, 360, 60):
            px = autocal.apply_h(ia, *board.point_at(r, ang))
            d.append(math.dist(a.to_board(*px), b.to_board(*px)))
    return float(np.mean(d))
