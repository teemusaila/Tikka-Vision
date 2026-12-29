"""Accuracy and speed of the whole pipeline on the simulator.

    python tools/bench.py [rounds] [--noise N] [--gain G] [--seed S]

Plays `rounds` turns of three random darts, feeding frames as a hand would (hand in view, dart lands,
calm), then takeout. Reports how many darts were found, how many segments were right, the position
error, false throws, and the time per frame.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tikka_vision import board, sim  # noqa: E402
from tikka_vision.camera import JpegFrame  # noqa: E402
from tikka_vision.tracker import BoardTracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", type=int, nargs="?", default=30)
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--radius-max", type=float, default=168.0)
    ap.add_argument("--jpeg", choices=["no", "lazy", "eager"], default="no",
                    help="pictures as camera JPEGs: lazy = decoded as little as needed (Tikka Vision), eager = fully decoded first (the plain way)")
    ap.add_argument("--workers", type=int, default=1, help="cameras worked on in parallel")
    a = ap.parse_args()

    scene = sim.Scene(seed=a.seed)
    scene.noise, scene.gain = a.noise, a.gain
    tracker = BoardTracker(sim.calibrate(scene), workers=a.workers)
    if a.workers > 1:
        cv2.setNumThreads(1)
    tracker.start()
    rng = np.random.default_rng(a.seed + 1)
    times = []

    def feed(n, hand=False):
        scene.hand = hand
        ev = []
        for _ in range(n):
            frames = scene.frames()
            if a.jpeg != "no":
                frames = {c: JpegFrame.encode(f) for c, f in frames.items()}
            t0 = time.perf_counter()
            if a.jpeg == "eager":
                frames = {c: f.bgr() for c, f in frames.items()}      # the plain way: full colour decode of every picture
            ev += tracker.process(frames)
            times.append((time.perf_counter() - t0) * 1000)
        scene.hand = False
        return ev

    feed(8)
    found = right = missed = extra = 0
    errs, near_wire_wrong = [], 0
    for _ in range(a.rounds):
        for k in range(3):
            r, ang = math.sqrt(rng.uniform(0, 1)) * a.radius_max, rng.uniform(0, 360)
            x, y = board.point_at(float(r), float(ang))
            feed(4, hand=True)
            scene.throw(x, y)
            feed(8)
            n = len(tracker.throws)
            if n == k + 1:
                found += 1
                t = tracker.throws[-1]
                errs.append(math.dist((t.x, t.y), (x, y)))
                ok = t.segment == board.segment_at(x, y)
                right += ok
            elif n > k + 1:
                extra += 1
            else:
                missed += 1
        feed(4, hand=True)
        scene.clear()
        feed(8)
        if tracker.throws:
            extra += 1
            tracker.reset(); feed(8)
    total = a.rounds * 3
    errs = np.array(errs) if errs else np.array([0.0])
    print(f"darts thrown {total}: found {found} ({100*found/total:.1f}%), segment right {right} ({100*right/total:.1f}%), "
          f"missed {missed}, extra/false {extra}")
    print(f"position error mm: median {np.median(errs):.2f}  mean {errs.mean():.2f}  p90 {np.percentile(errs, 90):.2f}  p99 {np.percentile(errs, 99):.2f}  max {errs.max():.1f}")
    t = np.array(times)
    print(f"jpeg={a.jpeg} workers={a.workers}  tracker time per frame set (3 cameras 1280x720, decode included): median {np.median(t):.2f} ms  p99 {np.percentile(t, 99):.2f} ms  max {t.max():.1f} ms")


if __name__ == "__main__":
    main()
