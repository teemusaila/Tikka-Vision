"""Frame sources: USB cameras, video files and the simulator, all behind one tiny interface."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class JpegFrame:
    """A camera picture kept as the camera's own JPEG and decoded only as far as it is needed.

    Most frames only have to be compared roughly, which a JPEG decoder can do for a fraction of the cost by
    keeping only every 4th pixel (scaled decoding, `small`), and without colour (`gray`). The full colour
    picture (`bgr`) is for calibration and the images served by the API. Decoding is on the CPU (the Pi 5 has
    no JPEG hardware), so this is where most of the saving on a Pi is.
    """
    __slots__ = ("data", "_small", "_gray", "_bgr")

    def __init__(self, data):
        self.data = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray)) else np.ascontiguousarray(data).reshape(-1)
        self._small = self._gray = self._bgr = None

    @staticmethod
    def encode(bgr: np.ndarray, quality: int = 85) -> "JpegFrame":
        return JpegFrame(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1])

    def small(self) -> np.ndarray:
        if self._small is None:
            self._small = cv2.imdecode(self.data, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        return self._small

    def gray(self) -> np.ndarray:
        if self._gray is None:
            self._gray = cv2.imdecode(self.data, cv2.IMREAD_GRAYSCALE)
        return self._gray

    def bgr(self) -> np.ndarray:
        if self._bgr is None:
            self._bgr = cv2.imdecode(self.data, cv2.IMREAD_COLOR)
        return self._bgr


def to_bgr(frame) -> np.ndarray:
    """A plain colour picture from either kind of frame."""
    return frame.bgr() if isinstance(frame, JpegFrame) else frame


class FrameSource(Protocol):
    camera_id: str

    def read(self) -> "np.ndarray | JpegFrame | None": ...
    def close(self) -> None: ...


def resolve_device(spec: str | int) -> str | int:
    """'usb:1-1' -> '/dev/videoN' of the capture node on that USB port (Linux, no udev needed).

    A camera that drops off the bus and comes back gets a new /dev/video number but keeps its port, and
    cameras of the same model and serial number can only be told apart by their port.
    """
    s = str(spec)
    if not s.startswith("usb:"):
        return spec
    port = s[4:]
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        try:
            if (node / "index").read_text().strip() != "0":
                continue
            if (node / "device").resolve().name.split(":")[0] == port:
                return f"/dev/{node.name}"
        except OSError:
            continue
    raise RuntimeError(f"no camera on USB port {port}")


class UsbCamera:
    """A V4L2 (Linux) or AVFoundation (macOS) camera read on its own thread, newest frame only.

    Cameras that share a model and serial number can only be told apart by their USB port, so use a
    stable device path such as /dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0 rather
    than /dev/videoN, whose numbering changes when a camera drops off the bus.
    """

    def __init__(self, camera_id: str, device: str | int, width: int = 1280, height: int = 720, fps: int = 30,
                 exposure: int | None = None, fourcc: str = "MJPG", decode_fps: float = 20.0, lazy_decode: bool = True):
        self.camera_id = camera_id
        self._lazy = lazy_decode and fourcc == "MJPG"
        self._spec, self._opts = device, (width, height, fps, exposure, fourcc)
        self._cap = self._open()                       # raises if the camera is not there at start
        self._period = 1.0 / max(1.0, decode_fps)
        self.grabbed = self.delivered = self.reopens = 0      # counters for the monitor: frames off the camera, frames handed on, re-opens
        self._frame: np.ndarray | None = None
        self._at = 0.0
        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name=f"cam-{camera_id}", daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture:
        width, height, fps, exposure, fourcc = self._opts
        dev = resolve_device(self._spec)
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(dev) if str(dev).isdigit() else str(dev), backend)
        if not cap.isOpened():
            raise RuntimeError(f"{self.camera_id}: cannot open {dev}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        # Two driver buffers, not one: with one the camera must wait for it to be handed back and skips every other
        # frame (measured on the Pi: 15 to 18 instead of 30 fps). The thread takes every frame, so two adds no delay.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        if exposure is not None:                       # a short fixed exposure keeps darts sharp
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        if self._lazy:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)       # hand over the camera's JPEG undecoded
            if not self._raw_jpeg(cap):
                cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)   # this camera or backend does not give JPEG bytes: decode as usual
                self._lazy = False
        return cap

    @staticmethod
    def _raw_jpeg(cap) -> bool:
        for _ in range(30):
            if cap.grab():
                ok, f = cap.retrieve()
                return bool(ok) and f is not None and f.ndim <= 2 and f.size > 1000 and bytes(f.reshape(-1)[:2]) == b"\xff\xd8"
            time.sleep(0.05)
        return False

    def _reopen(self) -> None:
        """The camera dropped off the bus (a USB power dip) and may be back under another /dev/video number."""
        self.reopens += 1
        try:
            self._cap.release()
            self._cap = self._open()
        except Exception:
            pass

    def _run(self) -> None:
        """Take every frame off the camera so the driver's buffer never goes stale, but spend the CPU on
        decoding the JPEG only as often as the pictures are examined."""
        last, fail_since = 0.0, None
        while not self._stop:
            if self._cap.grab():
                self.grabbed += 1
            else:
                fail_since = fail_since or time.time()
                if time.time() - fail_since > 3.0:           # persistent: try to find the camera again
                    self._reopen()
                    fail_since = time.time() + 2.0           # and give it a few seconds before the next try
                time.sleep(0.05)
                continue
            fail_since = None
            now = time.time()
            if now - last < self._period * 0.6:          # a camera only a little faster than wanted hands on every frame
                continue
            ok, frame = self._cap.retrieve()
            if ok:
                self.delivered += 1
                last = now
                if self._lazy:
                    frame = JpegFrame(frame.copy())      # the driver reuses its buffer
                with self._lock:
                    self._frame, self._at = frame, now

    def read(self):
        with self._lock:
            f = self._frame
        return f.copy() if isinstance(f, np.ndarray) else f      # a JpegFrame is never modified

    def set_rate(self, fps: float) -> None:
        """How many pictures a second are handed on (and decoded)."""
        self._period = 1.0 / max(1.0, fps)

    @property
    def lazy(self) -> bool:
        """True when the camera's JPEG is handed on undecoded (reduced decoding downstream)."""
        return self._lazy

    def age(self) -> float:
        """Seconds since the last frame arrived (a camera that dropped off the bus keeps growing)."""
        return time.time() - self._at if self._at else float("inf")

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self._cap.release()


class FileCamera:
    """Plays a recorded video (or a still image) in a loop; handy for tuning on captured footage."""

    def __init__(self, camera_id: str, path: str | Path):
        self.camera_id = camera_id
        self._path = str(path)
        self._still = cv2.imread(self._path) if Path(self._path).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp") else None
        self._cap = None if self._still is not None else cv2.VideoCapture(self._path)
        if self._still is None and not self._cap.isOpened():
            raise RuntimeError(f"{camera_id}: cannot open {path}")

    def read(self) -> np.ndarray | None:
        if self._still is not None:
            return self._still.copy()
        ok, frame = self._cap.read()
        if not ok:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return frame if ok else None

    def age(self) -> float:
        return 0.0

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class SimSource:
    """One simulated camera of a sim.Scene. as_jpeg=True delivers JpegFrames, as a real camera does (and
    puts JPEG compression into the pictures)."""

    def __init__(self, scene, index: int, as_jpeg: bool = False):
        self.scene, self.index, self.as_jpeg = scene, index, as_jpeg
        self.camera_id = scene.cameras[index].camera_id

    def read(self):
        frame = self.scene.render(self.index)
        return JpegFrame.encode(frame) if self.as_jpeg else frame

    @property
    def lazy(self) -> bool:
        return self.as_jpeg

    def age(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


def list_devices() -> list[tuple[str, str]]:
    """USB cameras (Linux): (config device 'usb:PORT', current /dev/videoN). Works without udev."""
    out = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        try:
            if (node / "index").read_text().strip() != "0":
                continue
            dev = (node / "device").resolve()
            if "uvcvideo" not in str((dev / "driver").resolve()) or ":" not in dev.name:
                continue
            out.append((f"usb:{dev.name.split(':')[0]}", f"/dev/{node.name}"))
        except OSError:
            continue
    return out
