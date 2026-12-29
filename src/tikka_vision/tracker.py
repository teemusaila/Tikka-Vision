"""The board state machine: reference, throws, takeout.

Frames go in, throws come out. It is deliberately independent of wall-clock time and of the cameras'
frame rate, so tests can feed it synthetic frames and a Raspberry Pi can feed it live ones.

    stopped --start--> throw --3 darts--> takeout --board empty--> throw ...

While the thrower's hand is in view (the image changes between frames) nothing is examined. Once the
image has been calm for a few frames, the difference to the reference is the newest dart; the
reference then becomes the current image so the next difference isolates the next dart.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import board
from .calibration import CameraCalibration
from .detection import (DetectionParams, Prepared, changed_area_small, find_dart, global_change, grow, motion_amount, prepare,
                        relight, removal_fraction, small_mask)
from .detection import Observation
from .fusion import fuse, fuse_axes


@dataclass
class ThrowRecord:
    x: float
    y: float
    segment: board.Segment
    spread: float
    cameras: list[str]
    at: float
    id: int = 0                         # counts up for the life of the tracker; names this throw's evidence pictures
    dropped: bool = False               # it fell out of the board: a thrown dart that scores nothing
    age: int = 0                        # frames since it was found; reported from DetectionParams.confirm_frames on
    masks: dict = field(default_factory=dict, repr=False)    # which pixels it covers per camera (quarter size)
    looks: list = field(default_factory=list, repr=False)    # the measurements made once it was still
    before: dict | None = field(default=None, repr=False)    # the reference it was found against, until it has been measured again
    frames: dict = field(default_factory=dict, repr=False)   # the pictures it was found in (kept in RAM, see Tracker.evidence)


class BoardTracker:
    def __init__(self, calibrations: dict[str, CameraCalibration], params: DetectionParams | None = None,
                 min_cameras: int | None = None, workers: int = 1, evidence: int = 24):
        self.cals = calibrations
        self.p = params or DetectionParams()
        self._min_cameras = min_cameras
        # One worker per camera: decoding and differencing run in OpenCV, which lets go of the interpreter lock,
        # so the cameras are really worked on side by side (the Pi 5 has four cores).
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="cam-work") if workers > 1 else None
        self._ids = itertools.count(1)
        self.evidence: deque[ThrowRecord] = deque(maxlen=evidence)   # recent throws with their pictures: RAM is plentiful
        self.state = "stopped"                   # stopped | throw | takeout
        self.event = "Stopped"
        self.throws: list[ThrowRecord] = []
        self._prev: dict[str, Prepared] | None = None
        self._ref: dict[str, Prepared] | None = None         # board as it was before the latest dart
        self._empty: dict[str, Prepared] | None = None       # board with no darts
        self._calm = 0
        self._rebase = 0
        self._moving = 0                                     # frames of the movement going on now
        self._since_hand = 1000                              # calm frames since a hand was last at the board
        self._pulling = False                                # a player is pulling the darts: what goes missing did not fall
        self._gone = 0                                       # frames the board has been empty because every dart fell out
        self._darts: dict[str, np.ndarray] | None = None     # where the darts are, when the empty picture is from another light

    def _set_ref(self, gray: dict) -> None:
        """New reference pictures. Their full-size decode is started now, on the idle workers, so that the frame which
        finds the next dart only has to decode its own pictures."""
        self._ref = dict(gray)
        if self._pool is not None:
            for g in gray.values():
                if hasattr(g, "full"):
                    self._pool.submit(lambda g=g: g.full)

    def _map(self, fn, items: list) -> list:
        if self._pool is None or len(items) < 2:
            return [fn(i) for i in items]
        return list(self._pool.map(fn, items))

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=False)

    def _prefer_clear_tips(self, obs: list, gray: dict, fused):
        """Darts close together: in some cameras the new dart's tip is hidden behind an old dart, and the blob ends
        where the old dart begins. An end that lies right against an old dart is therefore not a tip one can trust;
        an end with clear board around it is. When the cameras disagree, go by the clear ends."""
        clear_obs = []
        for o in obs:
            c = o.camera_id
            old = small_mask(self._empty[c], self._ref[c], self.p)             # the darts already in the board, as this camera sees them
            sy, sx = old.shape[0] / self.cals[c].size[1], old.shape[1] / self.cals[c].size[0]
            keep = []
            for k, (px, py) in enumerate(o.pixels or []):
                x, y = int(round(px * sx)), int(round(py * sy))
                if not old[max(0, y - 2):y + 3, max(0, x - 2):x + 3].any() and math.hypot(*o.candidates[k]) <= self.p.max_radius_mm:
                    keep.append(k)
            if keep:
                clear_obs.append(Observation(c, [o.candidates[k] for k in keep], o.area, [o.pixels[k] for k in keep]))
        if len(clear_obs) >= 2:
            better = fuse(clear_obs, max_radius_mm=self.p.max_radius_mm)
            if better is not None and better.spread < min(fused.spread, 8.0):
                return better
        # One camera with a clear end: believe it if it is near where the others point (they are off along their own
        # line of sight, not somewhere else entirely).
        near = [(math.hypot(q[0] - fused.x, q[1] - fused.y), q, o.camera_id) for o in clear_obs for q in o.candidates]
        near = [n for n in near if n[0] <= 45.0]
        if len(clear_obs) == 1 and near:
            _, (x, y), cam = min(near)
            return type(fused)(x, y, fused.spread, [cam])
        return fused

    def _locate(self, ref: dict, gray: dict, cams: list):
        """The dart that is in `gray` but not in `ref`, or None."""
        obs = [o for o in self._map(lambda c: find_dart(c, ref[c], gray[c], self.cals[c], self.p), cams) if o]
        if len(obs) < self.min_cameras:
            return None
        # First choice: where the cameras' axis lines cross (works when the point is hidden). Otherwise the ends seen.
        fused = fuse_axes(obs, max_radius_mm=self.p.max_radius_mm) if self.p.use_axes else None
        if fused is None:
            fused = fuse(obs, max_radius_mm=self.p.max_radius_mm)
            if fused is not None and self.throws and ref is self._ref and (fused.spread > 6.0 or len(fused.cameras) < len(obs)):
                fused = self._prefer_clear_tips(obs, gray, fused)
        if fused is None or float(np.hypot(fused.x, fused.y)) > self.p.max_radius_mm:
            return None
        return fused

    def _only_pushed(self, masks: dict, gray: dict, changed: list) -> bool:
        """Has a dart that was there already only moved? Then hardly any more of the empty board is covered than before."""
        def growth(c):
            was, now = (int(small_mask(self._empty[c], g[c], self.p).sum()) for g in (self._ref, gray))
            return (now - was) / max(1, int(masks[c].sum()))
        return all(growth(c) < self.p.pushed_growth for c in changed)

    def _measure_again(self, rec: ThrowRecord, gray: dict) -> None:
        """A dart shakes for a moment after it hits. Now that it is still, and before it is reported, measure it
        properly: in a few pictures, of which the middle one counts, for a hard one can jump by some millimetres."""
        before = rec.before
        cams = [c for c in gray if c in before]
        masks = {c: small_mask(before[c], gray[c], self.p) for c in cams}
        fused = self._locate(before, gray, [c for c in cams if int(masks[c].sum()) >= self.p.small_min_area])
        if fused is not None and len(fused.cameras) >= len(rec.cameras):
            rec.looks.append(fused)
        if rec.age < self.p.settle_frames + self.p.settle_looks - 1:
            return
        looks, rec.before, rec.looks = rec.looks, None, []
        if not looks:
            return
        mx, my = np.median([(f.x, f.y) for f in looks], axis=0)
        fused = min(looks, key=lambda f: math.hypot(f.x - mx, f.y - my))
        rec.x, rec.y, rec.spread, rec.cameras = fused.x, fused.y, fused.spread, fused.cameras
        rec.segment = board.segment_at(fused.x, fused.y)
        rec.masks = {**rec.masks, **masks}
        self._set_ref(gray)

    # ---- control
    def start(self) -> None:
        if self.state == "stopped":
            self.state, self.event = "throw", "Started"
            self.throws, self._ref, self._empty, self._calm, self._rebase, self._darts = [], None, None, 0, 0, None
            self._moving, self._since_hand, self._pulling, self._gone = 0, 1000, False, 0

    def stop(self) -> None:
        self.state, self.event = "stopped", "Stopped"
        self._ref = self._empty = self._prev = self._darts = None
        self.throws = []

    def reset(self) -> None:
        """Forget the throws and take a fresh reference (the board has been emptied by hand)."""
        was = self.state
        self.stop()
        if was != "stopped":
            self.start()

    @property
    def min_cameras(self) -> int:
        """Cameras that must see a dart before it counts: two when there are two, else however many there are."""
        return self._min_cameras if self._min_cameras is not None else min(2, len(self.cals))

    @property
    def status(self) -> str:
        return {"stopped": "Stopped", "throw": "Throw", "takeout": "Takeout in progress"}[self.state]

    @property
    def reported(self) -> list[ThrowRecord]:
        """The throws to tell the scoreboard: those that have stayed in the board for a moment, and those that fell out."""
        return [t for t in self.throws if t.dropped or t.age >= self.p.confirm_frames]

    def _missing(self, masks: dict) -> list[ThrowRecord]:
        """Which darts were where the picture went back to the empty board."""
        def share(t):
            n = sum(int(m.sum()) for c, m in t.masks.items() if c in masks)
            return sum(int((m & grow(masks[c], 3)).sum()) for c, m in t.masks.items() if c in masks) / max(1, n)
        return [t for t in self.throws if not t.dropped and share(t) >= 0.6]

    def _fell_out(self, rec: ThrowRecord, gray: dict, events: list, empty: bool = True) -> list[str]:
        rec.dropped, rec.segment = True, board.MISS
        self._set_ref(gray)
        if empty:
            self._empty, self._darts = dict(gray), None
        self.event = "Dart fell out"
        events.append(self.event)
        return events

    # ---- frames
    def process(self, frames: dict[str, np.ndarray]) -> list[str]:
        """Feed one frame per camera. Returns the events this frame caused."""
        ids = [cid for cid, f in frames.items() if cid in self.cals and f is not None]
        gray = dict(zip(ids, self._map(lambda cid: prepare(frames[cid], self.p), ids)))
        prev, self._prev = self._prev, gray
        events: list[str] = []
        if self.state == "stopped" or not gray or prev is None:
            return events
        for t in self.throws:
            t.age += 1
        gray = {c: g for c, g in gray.items() if c in prev}           # a camera needs one earlier picture to compare with
        if not gray:
            return events
        if self._ref is not None:
            for c, g in gray.items():                                 # a camera that came back: reference it once the board is empty
                if c not in self._ref and not self.throws:
                    self._ref[c] = self._empty[c] = g
            gray = {c: g for c, g in gray.items() if c in self._ref}
        moved = max(motion_amount(prev[c], gray[c], self.p) for c in gray)
        if moved > self.p.motion_fraction:
            self._calm = 0
            self._moving += 1
            if moved > self.p.hand_fraction or self._moving >= self.p.hand_frames:
                self._since_hand = 0
            return events
        self._calm += 1
        if self._calm < self.p.stable_frames:
            return events
        if self._ref is None:
            self._set_ref(gray)
            self._empty = dict(gray)
            return events
        self._moving = 0
        self._since_hand += 1
        hand = self._since_hand <= 30                         # for a second: the picture may take a moment to settle

        masks = {c: small_mask(self._ref[c], gray[c], self.p) for c in gray}
        areas = {c: int(m.sum()) for c, m in masks.items()}

        # The lights went on or off (the Pi's LEDs follow the game): once the new brightness has been steady for a
        # while it is the new normal. The pictures taken before it can no longer be compared with.
        # Two signs of it: the picture still shows the same thing at another brightness (global_change), or, when the
        # reference was taken in the dark and shows nothing at all, simply that a large part of every camera's picture
        # differs and stays so with no darts in play (a hand or a dart never covers a fifth of all cameras' views).
        big = all(areas[c] >= 0.08 * gray[c].small.size for c in gray)
        from_dark = big and not self.throws and all(areas[c] >= 0.2 * gray[c].small.size or float(self._ref[c].small.std()) < 6.0 for c in gray)
        if big and (from_dark or all(global_change(self._ref[c], gray[c], self.p) for c in gray)):
            self._rebase += 1
            if self._rebase >= self.p.rebase_frames:
                if not self.throws:
                    self._empty = dict(gray)
                else:
                    # Darts are in the board, so an empty picture in the new light cannot be taken. Carry the old one
                    # over to the new light, and also remember where the darts are (from the two pictures in the old
                    # light) as a second way to see that the board has been emptied.
                    if self._darts is None:
                        self._darts = {c: small_mask(self._empty[c], self._ref[c], self.p) for c in gray if c in self._empty}
                    self._empty = {c: relight(self._empty[c], self._ref[c], gray[c]) if c in gray else e for c, e in self._empty.items()}
                self._set_ref(gray)
                self._rebase = 0
                self.event = "Lighting changed"
                events.append(self.event)
            return events
        self._rebase = 0

        if self.throws:                                       # all darts pulled out?
            cleared = all(changed_area_small(self._empty[c], gray[c], self.p) < self.p.clear_area for c in gray)
            if not cleared and self._darts is not None:       # the carried-over empty picture is an estimate: second opinion
                seen = [c for c in gray if c in self._darts and self._darts[c].sum() >= self.p.small_min_area]
                cleared = bool(seen) and all((masks[c] & grow(self._darts[c], 3)).sum() >= 0.6 * self._darts[c].sum() for c in seen)
            left = [t for t in self.throws if not t.dropped]
            if cleared and not hand and not self._pulling and len(left) == 1:
                # The only dart in the board is gone and nobody was there: it fell out. The turn goes on.
                return self._fell_out(left[0], gray, events)
            if cleared and not left and not hand:             # all fell out: the turn ends after the last one, but not at once,
                self._gone += 1                               # so that the scoreboard gets to see it
                cleared = self.state == "takeout" and self._gone > 45
            if cleared:
                self.throws, self.state, self.event, self._darts = [], "throw", "Takeout finished", None
                self._pulling, self._gone = False, 0
                self._set_ref(gray)
                self._empty = dict(gray)
                events.append(self.event)
                return events
        if self.state == "takeout" and self._pulling:
            return events

        # Cheap test first: only cameras whose quarter-size picture changed get the full-size look.
        changed = [c for c in gray if areas[c] >= self.p.small_min_area]
        last = self.throws[-1] if self.throws else None
        if last is not None and last.before is not None and not last.dropped:
            if last.age >= max(self.p.confirm_frames, self.p.settle_frames + self.p.settle_looks + 1):
                last.before = None                            # reported already: it does not change any more
            elif last.age >= self.p.settle_frames and (not changed or self._only_pushed(masks, gray, changed)):
                if sum(removal_fraction(self._ref[c], self._empty[c], gray[c], self.p) < 0.35 for c in changed) == 0:
                    self._measure_again(last, gray)
                    return events
        if len(changed) < min(self.min_cameras, len(gray)):
            return events
        if self.throws:
            # Was a dart taken away rather than added? Where one is removed the picture is back to the empty board.
            votes = [removal_fraction(self._ref[c], self._empty[c], gray[c], self.p) < 0.35 for c in changed]
            if votes and sum(votes) * 2 > len(votes):
                gone = self._missing(masks)
                if hand or len(gone) != 1:                    # two at once do not fall: they were pulled
                    self._pulling = True
                    if self.state == "takeout":
                        return events
                    # A player is pulling darts: the turn is over. The throws stay listed until the board is empty,
                    # so the scoreboard scores all of them, however many are pulled at a time.
                    self.state, self.event = "takeout", "Takeout started"
                else:
                    # No hand came near: the dart fell out by itself. It was thrown, but scores nothing.
                    if self._darts is not None:
                        for c in changed:
                            if c in self._darts:
                                self._darts[c] &= ~grow(masks[c])
                    return self._fell_out(gone[0], gray, events, empty=False)
                events.append(self.event)
                return events
        if self.state == "takeout":
            return events
        if self.throws and self._only_pushed(masks, gray, changed):
            self._set_ref(gray)                               # an older dart was pushed or sagged: nothing was thrown
            return events
        fused = self._locate(self._ref, gray, changed)
        if fused is None:
            return events
        if self._darts is not None:                           # the new dart joins the places to watch
            for c in gray:
                if c in self._darts:
                    self._darts[c] |= masks[c]
        rec = ThrowRecord(fused.x, fused.y, board.segment_at(fused.x, fused.y), fused.spread, fused.cameras, time.time(),
                          next(self._ids), masks=masks, before=self._ref, frames={c: frames[c] for c in gray})
        self.throws.append(rec)
        self.evidence.append(rec)
        self._set_ref(gray)
        self.event = "Throw detected"
        events.append(self.event)
        if len(self.throws) >= 3:
            self.state, self.event = "takeout", "Takeout started"
            events.append(self.event)
        return events
