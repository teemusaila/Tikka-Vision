"""Run recorded pictures through the tracker again: the way to tune detection on real throws.

Record with the service running (`tikka-vision record --seconds 60`, then throw), copy the directory off the Pi if you
like, and `tikka-vision replay DIR`. The same recording always gives the same result, so a change to a setting or to
the code can be judged on real darts instead of on the simulator.
"""
from __future__ import annotations

from pathlib import Path

from .camera import JpegFrame
from .detection import DetectionParams
from .tracker import BoardTracker


def frame_sets(directory: str | Path):
    """Yields (n, {camera: JpegFrame}) in recording order. Cameras are the sub-directories."""
    d = Path(directory)
    cams = sorted(p.name for p in d.iterdir() if p.is_dir())
    if not cams:
        raise ValueError(f"no camera directories in {d}")
    names = sorted(p.name for p in (d / cams[0]).glob("*.jpg"))
    for name in names:
        frames = {}
        for c in cams:
            f = d / c / name
            if f.exists():
                frames[c] = JpegFrame(f.read_bytes())
        yield int(Path(name).stem), frames


def replay(directory: str | Path, calibrations: dict, params: DetectionParams | None = None, workers: int = 1) -> dict:
    """Returns {"events": [(frame, event, [segments so far])], "turns": [[segment names] per turn], "frames": n}."""
    tracker = BoardTracker(calibrations, params, workers=workers)
    tracker.start()
    events, turns, n = [], [], 0
    current: list[str] = []
    for n, frames in frame_sets(directory):
        for ev in tracker.process(frames):
            names = [t.segment.name for t in tracker.throws]
            events.append((n, ev, names))
            if ev == "Throw detected":
                current = names
            if ev == "Takeout finished":
                turns.append(current)
                current = []
    if tracker.throws:
        turns.append([t.segment.name for t in tracker.throws])
    tracker.close()
    return {"events": events, "turns": turns, "frames": n + 1}
