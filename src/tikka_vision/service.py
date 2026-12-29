"""HTTP API on the standard library only (no web framework to install on a small diskless system).

The routes and the shape of /api/state follow Autodarts', so a scoreboard written for Autodarts (such as
the Tikka page) can use this service unchanged.
"""
from __future__ import annotations

import ipaddress
import json
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

from . import __version__
from .engine import Engine


def _hostname(value: str) -> str:
    """The host part of a Host or Origin value, lower case, without scheme or port."""
    v = value.strip().lower()
    v = v.split("://", 1)[-1].split("/", 1)[0]
    if v.startswith("["):                                    # [::1]:3181
        return v[1:].split("]", 1)[0]
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


class _Handler(BaseHTTPRequestHandler):
    engine: Engine
    extra: dict
    allowed_hosts: frozenset
    slots: threading.BoundedSemaphore
    protocol_version = "HTTP/1.1"
    server_version = f"TikkaVision/{__version__}"
    timeout = 15                           # a client that stalls does not hold a thread for ever

    # ---- who may talk to this service
    # The API has no password (like Autodarts'), so it relies on the home network and on three checks that
    # stop a web page the user happens to visit from driving it: the Host must be an address or a name we
    # know (DNS rebinding), a state-changing request must not come from another site (cross-site forgery),
    # and other sites may not read answers or camera pictures (CORS names only this host's own pages).
    def _host_ok(self) -> bool:
        host = _hostname(self.headers.get("Host", ""))
        return bool(host) and (_is_ip(host) or host == "localhost" or host.endswith(".local")
                               or host in self.allowed_hosts)

    def _origin_ok(self, origin: str) -> bool:
        """An Origin is ours when it is a page served by this same host (another port is fine: the scoreboard)."""
        return _hostname(origin) == _hostname(self.headers.get("Host", ""))

    def log_message(self, *args):          # keep the console quiet; the scoreboard polls often
        pass

    # ---- plumbing
    def _send(self, code: int, body: bytes = b"", ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin")
        if origin and self._origin_ok(origin):                       # the scoreboard is a page on this host, another port
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, PUT, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode())

    def do_OPTIONS(self):
        self._guarded("OPTIONS")

    def do_GET(self):
        self._guarded("GET")

    def do_PUT(self):
        self._guarded("PUT")

    def do_POST(self):
        self._guarded("POST")

    def _guarded(self, method: str) -> None:
        if not self.slots.acquire(blocking=False):                   # too many at once: refuse, do not queue up threads
            return self._json({"error": "busy"}, 503)
        try:
            if not self._host_ok():
                return self._json({"error": "unknown host name"}, 421)
            if method in ("PUT", "POST"):
                origin = self.headers.get("Origin")
                site = self.headers.get("Sec-Fetch-Site")
                if (origin and not self._origin_ok(origin)) or site == "cross-site":
                    return self._json({"error": "cross-site request refused"}, 403)
            if method == "OPTIONS":
                return self._send(204)
            self._route(method)
        finally:
            self.slots.release()

    def _route(self, method: str) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n:
            self.rfile.read(min(n, 1 << 16))                         # bodies are not used
        path, e = url.path.rstrip("/") or "/", self.engine
        try:
            if (method, path) in self.extra:
                return self._json(self.extra[(method, path)](q))
            if method == "GET" and path == "/api/version":
                return self._json(__version__)
            if method == "GET" and path == "/api/state":
                return self._json(e.snapshot())
            if method in ("PUT", "POST") and path == "/api/start":
                e.start()
                return self._json({"ok": True})
            if method in ("PUT", "POST") and path == "/api/stop":
                e.stop()
                return self._json({"ok": True})
            if method == "POST" and path == "/api/reset":
                e.reset()
                return self._json({"ok": True})
            if method == "GET" and path == "/api/events":
                return self._json([{"at": t, "text": x} for t, x in list(e.events)[-int(q.get("n", 30)):]])
            if method == "GET" and path == "/api/config":
                return self._json(e.config_view())
            if method in ("PUT", "POST") and path == "/api/config/detection":
                res = e.set_detection(q.get("name", ""), q.get("value"))
                return self._json(res, 200 if res["ok"] else 400)
            if method in ("POST", "PUT") and path == "/api/record":
                try:
                    res = e.record(float(q.get("seconds", 20)))
                except ValueError:
                    return self._json({"ok": False, "message": "seconds must be a number"}, 400)
                return self._json(res, 200 if res["ok"] else 400)
            if method == "GET" and path == "/api/metrics":
                return self._json(e.metrics())
            if method == "GET" and path == "/metrics":                     # Prometheus text format, for Grafana and friends
                return self._send(200, prometheus_text(e.metrics()).encode(), "text/plain; version=0.0.4")
            if method == "GET" and path == "/api/cams/state":
                return self._json(e.cameras())
            if method == "GET" and path == "/api/config/calibration":
                return self._json({cid: {"error_mm": c.error_mm, "size": list(c.size), "created": c.created, "method": c.method,
                                         **{k: v for k, v in c.meta.items() if k in ("azimuth", "elevation", "focal_px")}}
                                   for cid, c in e.calibrations.items()})
            if method == "GET" and path == "/api/config/calibration/live":
                return self._json(e.live_view())
            if method in ("POST", "PUT") and path == "/api/config/calibration/auto":
                if not _CAL_LOCK.acquire(blocking=False):            # one calibration at a time, and not in a tight loop
                    return self._json({"ok": False, "message": "a calibration is already running"}, 429)
                try:
                    res = e.autocalibrate([q["camera"]] if "camera" in q else None, force=q.get("force") == "1")
                finally:
                    _CAL_LOCK.release()
                return self._json(res, 200 if res["ok"] else 422)
            if method in ("POST", "PUT") and path == "/api/config/calibration/orient":
                try:
                    number = int(q.get("number", 20))
                except ValueError:
                    return self._json({"ok": False, "message": "number must be a segment number"}, 400)
                if not 1 <= number <= 20:
                    return self._json({"ok": False, "message": "number must be 1 to 20"}, 400)
                res = e.orient(number)
                return self._json(res, 200 if res["ok"] else 422)
            m = re.fullmatch(r"/api/img/throw/(\d+)/([\w.-]+)", path)
            if method == "GET" and m:
                jpg = e.evidence_image(int(m.group(1)), m.group(2))
                if jpg is None:
                    return self._json({"error": "no such throw or camera (only the last few throws are kept)"}, 404)
                return self._send(200, jpg, "image/jpeg")
            m = re.fullmatch(r"/api/img/cams/([\w.-]+)", path)
            if method == "GET" and m:
                src = e.sources.get(m.group(1))
                if src is None:
                    return self._json({"error": "no such camera"}, 404)
                frame = src.read()
                if frame is None:
                    return self._json({"error": "no frame yet"}, 503)
                if hasattr(frame, "data") and hasattr(frame, "small"):      # already a JPEG: send the camera's own bytes
                    return self._send(200, frame.data.tobytes(), "image/jpeg")
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return self._send(200, jpg.tobytes(), "image/jpeg")
            self._json({"error": "not found"}, 404)
        except Exception as exc:                                     # never take the service down over one request
            print(f"request {method} {path} failed: {exc!r}")
            self._json({"error": "internal error"}, 500)


_CAL_LOCK = threading.Lock()


def prometheus_text(m: dict) -> str:
    lines = []

    def g(name, value, labels=""):
        if value is not None and not isinstance(value, bool):
            lines.append(f"tikka_vision_{name}{labels} {value}")
        elif isinstance(value, bool):
            lines.append(f"tikka_vision_{name}{labels} {int(value)}")
    g("uptime_seconds", m["uptime_s"])
    f = m["frames"]
    g("frames_per_second", f["achieved_fps"]); g("frames_target_per_second", f["target_fps"]); g("frame_budget_ms", f["budget_ms"])
    g("frame_load_percent", f["load_pct"]); g("frame_errors_total", f["errors"])
    for k, v in f["frame_ms"].items():
        g("frame_ms", v, f'{{quantile="{k}"}}')
    p = m["process"]
    g("process_cpu_percent", p["cpu_pct_of_one_core"]); g("process_rss_mb", p["rss_mb"]); g("process_threads", p["threads"])
    for cid, c in m["cameras"].items():
        g("camera_ok", c["ok"], f'{{camera="{cid}"}}'); g("camera_frame_age_seconds", c["frame_age_s"], f'{{camera="{cid}"}}')
        g("camera_fps", c.get("camera_fps"), f'{{camera="{cid}"}}'); g("camera_reopens_total", c.get("reopens"), f'{{camera="{cid}"}}')
    g("throws_detected_total", m["throws"]["detected"]); g("throws_uncertain_total", m["throws"]["uncertain"])
    for k, v in m["system"].items():
        g(f"system_{k}", v)
    return "\n".join(lines) + "\n"


def make_server(engine: Engine, host: str = "0.0.0.0", port: int = 3181, extra: dict | None = None,
                allowed_hosts: tuple = (), max_clients: int = 48) -> ThreadingHTTPServer:
    names = {h.lower() for h in allowed_hosts} | {socket.gethostname().lower()}
    handler = type("Handler", (_Handler,), {"engine": engine, "extra": extra or {}, "allowed_hosts": frozenset(names),
                                            "slots": threading.BoundedSemaphore(max_clients)})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(engine: Engine, host: str = "0.0.0.0", port: int = 3181, extra: dict | None = None, run_loop: bool = True,
          allowed_hosts: tuple = ()) -> None:
    server = make_server(engine, host, port, extra, allowed_hosts)
    if run_loop:
        engine.start_loop()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()


def serve_in_thread(engine: Engine, host: str = "127.0.0.1", port: int = 0, extra: dict | None = None):
    """For tests: (server, thread, base_url). Stop with server.shutdown()."""
    server = make_server(engine, host, port, extra)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, th, f"http://{host}:{server.server_address[1]}"
