"""Runtime configuration (config.toml)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .detection import DetectionParams


@dataclass
class CameraConfig:
    id: str
    device: str                       # /dev/v4l/by-path/..., /dev/videoN, an index, or a video/image file
    width: int = 1280
    height: int = 720
    fps: int = 30                     # what the camera is asked for
    exposure: int | None = None
    azimuth: float | None = None      # where the camera stands, degrees clockwise from the 20 as seen from above (auto-calibration)


@dataclass
class Config:
    cameras: list[CameraConfig] = field(default_factory=list)
    calibration_file: str = "calibration.json"
    references_dir: str = "captures/refs"
    host: str = "0.0.0.0"
    port: int = 3181                  # Autodarts uses 3180, so both can run side by side
    loop_fps: float = 30.0            # how many frames per second are examined (and decoded): the cameras' own rate
    allowed_hosts: list[str] = field(default_factory=list)   # extra host names the API answers to (IP addresses, localhost, *.local and this machine's name always work)
    workers: int | None = None        # cameras worked on in parallel; None = cores - 1, at most 3 (see `tikka-vision hwinfo`)
    cpu_affinity: list[int] = field(default_factory=list)   # pin the service to these cores (Linux), e.g. [1, 2, 3] to leave core 0 to the web servers
    ring_spacing: float | None = None  # cameras stand evenly around the board this many degrees apart (120 for three)
    live_calibration: bool = True      # keep measuring the calibration while the board is empty, and follow small drifts
    detection: DetectionParams = field(default_factory=DetectionParams)

    @staticmethod
    def load(path: str | Path) -> "Config":
        raw = tomllib.loads(Path(path).read_text())
        det = raw.get("detection", {})
        unknown = set(det) - {f.name for f in fields(DetectionParams)}
        if unknown:
            raise ValueError(f"unknown detection settings: {', '.join(sorted(unknown))}")
        server = raw.get("server", {})
        return Config(
            cameras=[CameraConfig(**c) for c in raw.get("cameras", [])],
            calibration_file=raw.get("calibration_file", "calibration.json"),
            references_dir=raw.get("references_dir", "captures/refs"),
            host=server.get("host", "0.0.0.0"), port=int(server.get("port", 3181)), allowed_hosts=[str(h) for h in server.get("allowed_hosts", [])],
            loop_fps=float(raw.get("loop_fps", 30.0)),
            workers=None if raw.get("workers") is None else int(raw["workers"]),
            cpu_affinity=[int(x) for x in raw.get("cpu_affinity", [])],
            ring_spacing=None if raw.get("ring_spacing") is None else float(raw["ring_spacing"]),
            live_calibration=bool(raw.get("live_calibration", True)),
            detection=DetectionParams(**det),
        )


def save_value(path: str | Path, name: str, value, table: str | None = None) -> None:
    """Write `name = value` into config.toml (top level, or the given [table]) and leave everything else as it is."""
    p = Path(path)
    lines = (p.read_text() if p.exists() else "").splitlines()
    line = f"{name} = {str(value).lower() if isinstance(value, bool) else repr(value)}"
    if table:
        header = f"[{table}]"
        start = next((i for i, l in enumerate(lines) if l.strip() == header), None)
        if start is None:
            lines += ([""] if lines and lines[-1].strip() else []) + [header, line]
            lo = hi = None
        else:
            lo, hi = start + 1, next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    else:
        lo, hi = 0, next((i for i, l in enumerate(lines) if l.lstrip().startswith("[")), len(lines))
    if lo is not None:
        for i in range(lo, hi):
            if lines[i].split("#")[0].split("=")[0].strip() == name:
                lines[i] = line
                break
        else:
            at = hi
            while at > lo and not lines[at - 1].strip():      # keep the blank line before the next table
                at -= 1
            lines.insert(at, line)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(p)
