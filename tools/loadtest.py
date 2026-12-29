"""Does the service stay responsive while the engine runs? Many scoreboards polling /api/state.

    python tools/loadtest.py [clients] [requests_each]
"""
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from tikka_vision import sim  # noqa: E402
from tikka_vision.engine import Engine  # noqa: E402
from tikka_vision.service import serve_in_thread  # noqa: E402


class JpegSource:
    """Replays a stored frame through a JPEG decode, as a camera does (the cost a real MJPG camera adds)."""

    def __init__(self, camera_id, frame):
        self.camera_id = camera_id
        self._jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]

    def read(self):
        return cv2.imdecode(self._jpg, cv2.IMREAD_COLOR)

    def age(self):
        return 0.0

    def close(self):
        pass


def main():
    clients = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    each = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    scene = sim.Scene(seed=3)
    cals = sim.calibrate(scene)
    sources = {c.camera_id: JpegSource(c.camera_id, scene.render(i)) for i, c in enumerate(scene.cameras)}
    engine = Engine(sources, cals, fps=20)
    server, _, base = serve_in_thread(engine)
    engine.start()
    engine.start_loop()
    t0 = time.perf_counter()
    time.sleep(1.0)
    ticks0 = engine.ticks
    lat, errors = [], []

    def client():
        for _ in range(each):
            s = time.perf_counter()
            try:
                with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
                    json.loads(r.read())
                lat.append((time.perf_counter() - s) * 1000)
            except Exception as e:
                errors.append(e)

    threads = [threading.Thread(target=client) for _ in range(clients)]
    start = time.perf_counter()
    [t.start() for t in threads]
    [t.join() for t in threads]
    dur = time.perf_counter() - start
    ticks = engine.ticks - ticks0
    engine.stop_loop()
    server.shutdown()
    lat.sort()
    print(f"{clients} clients x {each} requests: {len(lat)} ok, {len(errors)} errors, {len(lat)/dur:.0f} req/s")
    print(f"latency ms: median {statistics.median(lat):.1f}  p99 {lat[int(len(lat)*0.99)-1]:.1f}  max {lat[-1]:.1f}")
    print(f"engine kept looking meanwhile: {ticks/dur:.1f} frame sets/s (asked for 20)")
    t = time.perf_counter()
    for _ in range(100):
        engine.tick()
    print(f"one engine tick incl. 3 JPEG decodes: {(time.perf_counter()-t)*10:.1f} ms")


if __name__ == "__main__":
    main()
