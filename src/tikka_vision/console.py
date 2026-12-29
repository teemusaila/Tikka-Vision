"""A terminal console for a running Tikka Vision service, in the spirit of the `ad` console of Autodarts.

    tikka-vision console            (on the Pi: `tk`, and `ad` when Tikka Vision is the board engine)

Screens: 1 Monitor (performance), 2 Board (state, throws, start/stop/reset), 3 Calibration (status, auto-calibrate,
set orientation), 4 Settings (the configuration, detection settings that can be changed while running), 5 Log.
It talks to the service over HTTP, so it never touches the cameras and can run from any machine. The screens are
built by plain functions that return lines, so they can be tested and printed (`--once`) without a terminal.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

OK, WARN, BAD, DIM, HEAD, NORMAL = "ok", "warn", "bad", "dim", "head", "normal"
SCREENS = ["Monitor", "Board", "Calibration", "Settings", "Log"]


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, path: str, method: str = "GET"):
        req = urllib.request.Request(self.base + path, method=method)
        try:
            with urllib.request.urlopen(req, timeout=130 if "calibration" in path else 5) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except OSError as e:
            return 0, {"error": str(e)}

    def fetch(self) -> dict:
        data = {}
        for key, path in (("state", "/api/state"), ("metrics", "/api/metrics"), ("config", "/api/config"), ("events", "/api/events?n=40")):
            code, body = self.call(path)
            data[key] = body if code == 200 else None
        return data


def bar(pct: float, width: int = 20) -> str:
    n = max(0, min(width, round(width * pct / 100.0)))
    return "[" + "#" * n + "-" * (width - n) + f"] {pct:.0f}%"


def _sev(value, warn, bad):
    return BAD if value >= bad else WARN if value >= warn else OK


def monitor_lines(d: dict) -> list:
    m = d.get("metrics")
    if not m:
        return [("No answer from the service. Is it running? (rc-service tikka-vision status)", BAD)]
    f, p, s = m["frames"], m["process"], m["system"]
    up = f"{m['uptime_s'] // 3600}h {m['uptime_s'] % 3600 // 60}m"
    if m["state"] == "stopped":
        L = [("PERFORMANCE", HEAD), ("  board stopped: the cameras run, but nothing is examined until a game starts", NORMAL)]
    else:
        ms = "   ".join(f"{q} {f['frame_ms'][q]} ms" for q in ("p50", "p95", "p99")) if f["frame_ms"]["p50"] is not None else "measuring"
        L = [("PERFORMANCE", HEAD),
             (f"  frames   {f['achieved_fps']:>5} /s  (asked for {f['target_fps']:g})", OK if f["achieved_fps"] >= 0.9 * f["target_fps"] else WARN),
             (f"  per frame {ms}   (time available: {f['budget_ms']:g} ms)", NORMAL),
             (f"  load     {bar(f['load_pct'])}   share of the time available that a frame takes", _sev(f["load_pct"], 50, 80))]
    L += [
         (f"  errors   {f['errors']}", OK if not f["errors"] else BAD),
         ("PROCESS", HEAD),
         (f"  cpu      {p['cpu_pct_of_one_core']}% of one core (100 = one core busy, 4 cores = 400)", _sev(p["cpu_pct_of_one_core"], 150, 300)),
         (f"  memory   {p['rss_mb']} MB resident, {p['threads']} threads, up {up}", NORMAL),
         ("MACHINE", HEAD)]
    if "temp_c" in s:
        L.append((f"  temp     {s['temp_c']} C" + (f", clock {s['cpu_mhz']} MHz" if "cpu_mhz" in s else ""), _sev(s["temp_c"], 70, 80)))
    if "undervoltage" in s:
        L.append(("  power    UNDERVOLTAGE: weak supply, USB cameras can drop off" if s["undervoltage"] else "  power    ok (no undervoltage flag)", BAD if s["undervoltage"] else OK))
    if "mem_available_mb" in s:
        L.append((f"  memory   {s['mem_available_mb']} MB available   load average {s.get('load1', '-')}", NORMAL))
    L.append(("CAMERAS", HEAD))
    for cid, c in m["cameras"].items():
        rate = f"{c['delivered_fps']} pictures/s" if "delivered_fps" in c else "-"
        rate += f" ({c['decode']} decoding)" if "decode" in c else ""
        L.append((f"  {cid:<6} {'ok  ' if c['ok'] else 'LOST'} {rate:<40} last picture {c['frame_age_s']} s ago" + (f"   re-opened {c['reopens']}x" if c.get("reopens") else ""),
                  OK if c["ok"] else BAD))
    t = m["throws"]
    L += [("THROWS", HEAD), (f"  detected {t['detected']}, of which unsure {t['uncertain']}   (pictures kept for the last {t['evidence_kept']})", WARN if t["uncertain"] else NORMAL)]
    return L


def board_lines(d: dict) -> list:
    st = d.get("state")
    if not st:
        return [("No answer from the service.", BAD)]
    L = [("BOARD", HEAD), (f"  {st['status']}   ({st['event']})   running: {'yes' if st['running'] else 'no'}", OK if st["running"] else DIM)]
    if st.get("needsOrientation"):
        L.append(("  The cameras do not yet know which way the board is turned: throw ONE dart at the 20, then press o (Calibration).", WARN))
    L.append(("THROWS THIS TURN", HEAD))
    for i, t in enumerate(st["throws"], 1):
        mm = t["mm"]
        L.append((f"  {i}. {t['segment']['name']:<5} at {mm['x']:>6.1f}, {mm['y']:>6.1f} mm   {len(t['cameras'])} cameras  spread {t['spread']:.0f} mm" + ("   UNSURE" if t.get("uncertain") else ""),
                  WARN if t.get("uncertain") else NORMAL))
    if not st["throws"]:
        L.append(("  none", DIM))
    L += [("", NORMAL), ("  s start   x stop   r reset", DIM)]
    return L


def calibration_lines(d: dict) -> list:
    cfg = d.get("config")
    if not cfg:
        return [("No answer from the service.", BAD)]
    L = [("CALIBRATION", HEAD)]
    cals = cfg.get("calibrations", {})
    cams = [c["id"] for c in cfg.get("cameras", [])] or list(cals)
    for cid in cams:
        c = cals.get(cid)
        if c is None:
            L.append((f"  {cid:<6} NOT CALIBRATED", BAD))
            continue
        extra = ", ".join(f"{k} {c[k]}" for k in ("azimuth", "elevation", "focal_px") if k in c)
        age = int((time.time() - c["created"]) / 3600)
        L.append((f"  {cid:<6} {c['method']:<6} fit {c['error_mm']} mm   {extra}   {age} h old" + ("   NEEDS ORIENTATION" if c["needs_orientation"] else ""),
                  WARN if c["needs_orientation"] else OK))
    ring = cfg.get("ring_spacing")
    L += [("", NORMAL),
          (f"  camera ring: {'evenly spaced, ' + format(ring, 'g') + ' degrees apart' if ring else 'not set (give each camera an azimuth)'}", NORMAL),
          ("", NORMAL),
          ("  a  auto-calibrate all cameras now (empty, lit board; takes a few seconds)", DIM),
          ("  o  set orientation: after a ring calibration, throw one dart at the 20, then press o", DIM)]
    return L


def settings_lines(d: dict, sel: int = 0) -> tuple[list, list]:
    """(lines, names of the editable rows in order). The selected row is marked."""
    cfg = d.get("config")
    if not cfg:
        return [("No answer from the service.", BAD)], []
    L = [("CONFIGURATION", HEAD),
         (f"  file     {cfg.get('config_file', '-')}", DIM),
         (f"  server   {cfg.get('host', '-')}:{cfg.get('port', '-')}   workers {cfg.get('workers')}   cpu cores {cfg.get('cpu_affinity') or 'any'}", NORMAL)]
    for c in cfg.get("cameras", []):
        L.append((f"  camera   {c['id']}  {c['device']}  {c.get('size', '')}" + (f"  azimuth {c['azimuth']}" if c.get("azimuth") is not None else ""), NORMAL))
    L += [("", NORMAL), ("DETECTION SETTINGS   (up/down select, +/- change, e type a value; saved to the config file)", HEAD)]
    names = []
    det = dict(cfg["detection"], loop_fps=cfg["loop_fps"])
    for name, spec in cfg["tunable"].items():
        v = det.get(name)
        mark = ">" if len(names) == sel else " "
        L.append((f" {mark} {name:<22} {v!s:<10} ({spec['min']} .. {spec['max']})", HEAD if len(names) == sel else NORMAL))
        names.append(name)
    return L, names


def log_lines(d: dict) -> list:
    ev = d.get("events")
    if ev is None:
        return [("No answer from the service.", BAD)]
    L = [("LOG", HEAD)]
    for e in reversed(ev):
        L.append((f"  {time.strftime('%H:%M:%S', time.localtime(e['at']))}  {e['text']}", BAD if "UNSURE" in e["text"] or "FAIL" in e["text"] else NORMAL))
    return L if len(L) > 1 else L + [("  nothing yet", DIM)]


def step_value(spec: dict, value, direction: int):
    """The next value up or down for a setting: about a tenth of the way, at least one unit for whole numbers."""
    span = spec["max"] - spec["min"]
    step = max(1, round(span / 20)) if spec["type"] == "int" else span / 40
    new = value + direction * step
    new = min(spec["max"], max(spec["min"], new))
    return int(new) if spec["type"] == "int" else round(new, 4)


def screen_lines(index: int, d: dict, sel: int = 0) -> list:
    if index == 0:
        return monitor_lines(d)
    if index == 1:
        return board_lines(d)
    if index == 2:
        return calibration_lines(d)
    if index == 3:
        return settings_lines(d, sel)[0]
    return log_lines(d)


def print_once(client: Client) -> None:
    d = client.fetch()
    for i, name in enumerate(SCREENS):
        print(f"=== {name} ===")
        for text, _ in screen_lines(i, d):
            print(text)
        print()


def run(client: Client) -> None:
    import curses

    def main(scr):
        curses.curs_set(0)
        has_color = curses.has_colors()
        if has_color:
            curses.start_color()
            curses.use_default_colors()
            for n, fg in enumerate((curses.COLOR_GREEN, curses.COLOR_YELLOW, curses.COLOR_RED, curses.COLOR_CYAN, curses.COLOR_WHITE), 1):
                curses.init_pair(n, fg, -1)
        attr = {OK: curses.color_pair(1) if has_color else 0, WARN: curses.color_pair(2) if has_color else curses.A_BOLD,
                BAD: (curses.color_pair(3) if has_color else 0) | curses.A_BOLD, HEAD: (curses.color_pair(4) if has_color else 0) | curses.A_BOLD,
                DIM: curses.A_DIM, NORMAL: 0}
        scr.timeout(1000)
        screen, sel, message, data, last = 0, 0, "", client.fetch(), time.time()
        while True:
            if time.time() - last >= 1.0:
                data, last = client.fetch(), time.time()
            scr.erase()
            h, w = scr.getmaxyx()
            tabs = "  ".join(f"[{i + 1}] {n}" for i, n in enumerate(SCREENS))
            scr.addnstr(0, 1, "Tikka Vision  " + tabs, w - 2, attr[HEAD])
            lines = screen_lines(screen, data, sel)
            for r, (text, kind) in enumerate(lines[: h - 3]):
                scr.addnstr(2 + r, 0, text, w - 1, attr.get(kind, 0))
            scr.addnstr(h - 1, 1, (message or "q quit   1-5 or Tab: screens   s/x/r board   a calibrate   o orient   up/down + - e: settings")[: w - 2], w - 2, attr[DIM])
            scr.refresh()
            key = scr.getch()
            if key == ord("q"):
                return
            if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                screen = key - ord("1")
            elif key == 9:
                screen = (screen + 1) % len(SCREENS)
            elif key == ord("s"):
                client.call("/api/start", "PUT"); message = "started"
            elif key == ord("x"):
                client.call("/api/stop", "PUT"); message = "stopped"
            elif key == ord("r"):
                client.call("/api/reset", "POST"); message = "reset"
            elif key == ord("a"):
                message = "calibrating, a few seconds ..."
                scr.addnstr(h - 1, 1, message, w - 2, attr[WARN]); scr.refresh()
                code, res = client.call("/api/config/calibration/auto", "POST")
                message = ("calibrated" if res.get("ok") else next((c["message"] for c in res.get("cameras", {}).values() if not c.get("ok")), res.get("message", "failed"))) if code else "no answer"
                if res.get("needs_orientation"):
                    message += "  - now throw one dart at the 20 and press o"
            elif key == ord("o"):
                code, res = client.call("/api/config/calibration/orient?number=20", "POST")
                message = res.get("message", "no answer")
            elif screen == 3:
                lines_, names = settings_lines(data, sel)
                if key == curses.KEY_UP:
                    sel = max(0, sel - 1)
                elif key == curses.KEY_DOWN:
                    sel = min(len(names) - 1, sel + 1)
                elif key in (ord("+"), ord("-"), ord("="), ord("e")) and names:
                    name, cfg = names[sel], data["config"]
                    spec, cur = cfg["tunable"][names[sel]], dict(cfg["detection"], loop_fps=cfg["loop_fps"])[names[sel]]
                    if key == ord("e"):
                        curses.echo(); curses.curs_set(1); scr.timeout(-1)
                        scr.addnstr(h - 1, 1, " " * (w - 2), w - 2); scr.addnstr(h - 1, 1, f"{name} = ", w - 2)
                        raw = scr.getstr(h - 1, len(name) + 4, 12).decode(errors="ignore").strip()
                        curses.noecho(); curses.curs_set(0); scr.timeout(1000)
                        value = raw
                    else:
                        value = step_value(spec, cur, -1 if key == ord("-") else 1)
                    if value != "":
                        code, res = client.call(f"/api/config/detection?name={name}&value={value}", "PUT")
                        message = f"{name}: {res.get('message', 'no answer')}"
                        data, last = client.fetch(), time.time()

    curses.wrapper(main)
