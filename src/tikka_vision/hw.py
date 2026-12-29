"""What the machine offers and how Tikka Vision uses it (`tikka-vision hwinfo`).

Written for the Raspberry Pi 5 (four Cortex-A76 cores with NEON and dot-product instructions, 4 or 8 GB
RAM, a VideoCore VII GPU that OpenCV cannot use and no JPEG hardware) but reads whatever it finds, so the
same command shows the difference on any other machine. It ends with a short measurement on this machine.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import cv2
import numpy as np


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def cpu_features() -> dict:
    info = _read("/proc/cpuinfo")
    feats = set()
    for line in info.splitlines():
        if line.lower().startswith(("features", "flags")):
            feats |= set(line.split(":", 1)[1].split())
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.lower().startswith(("model name", "cpu part"))), "")
    return {"model": model, "features": feats, "cores": os.cpu_count() or 1,
            "neon": "asimd" in feats or "neon" in feats, "dotprod": "asimddp" in feats,
            "fp16": "asimdhp" in feats or "fphp" in feats, "avx2": "avx2" in feats}


def default_workers(cores: int | None = None) -> int:
    """One worker per camera, but leave a core for the camera threads, the web servers and the lights."""
    return max(1, min(3, (cores or os.cpu_count() or 1) - 1))


def opencv_facts() -> dict:
    b = cv2.getBuildInformation()
    def find(pat):
        m = re.search(pat, b)
        return m.group(1).strip() if m else "?"
    return {"version": cv2.__version__, "threads": cv2.getNumThreads(), "optimized": cv2.useOptimized(),
            "parallel": find(r"Parallel framework:\s*(.+)"), "jpeg": find(r"JPEG:\s*(.+)"),
            "baseline": find(r"CPU/HW features:\s*\n\s*Baseline:\s*(.+)"), "opencl": cv2.ocl.haveOpenCL() if hasattr(cv2, "ocl") else False}


def _bench_ms(fn, n: int = 30) -> float:
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def report(measure: bool = True) -> str:
    cpu, cvf = cpu_features(), opencv_facts()
    out = []
    mem = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in _read("/proc/meminfo").splitlines() if ":" in l)}
    out.append(f"CPU     {cpu['model'] or 'unknown'}, {cpu['cores']} cores; "
               + ", ".join(f for f, on in (("NEON", cpu["neon"]), ("dot-product", cpu["dotprod"]), ("half-precision", cpu["fp16"]), ("AVX2", cpu["avx2"])) if on))
    gov = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov:
        out.append(f"        governor {gov}, {int(_read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq') or 0)/1000:.0f} MHz now, "
                   f"max {int(_read('/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq') or 0)/1000:.0f} MHz"
                   + ("   <- set the governor to 'performance' for steady frame times" if gov not in ("performance",) else ""))
    if mem:
        out.append(f"RAM     {mem.get('MemTotal', 0)/1048576:.1f} GB, {mem.get('MemAvailable', 0)/1048576:.1f} GB available "
                   f"(Tikka Vision keeps references and the last throws' pictures in RAM: tens of MB)")
    drm = Path("/dev/dri").exists() and any(Path("/dev/dri").iterdir())
    out.append(f"GPU     {'DRM device present' if drm else 'no DRM device (GPU drivers not loaded)'}; OpenCL {'available' if cvf['opencl'] else 'not available'}: "
               f"the pixel work runs on the CPU (NEON); the Pi 5 has no JPEG hardware, so pictures are decoded reduced-size to save CPU")
    out.append(f"OpenCV  {cvf['version']}, {cvf['threads']} threads, optimised={cvf['optimized']}, parallel: {cvf['parallel']}, JPEG: {cvf['jpeg']}")
    if cvf["baseline"] != "?":
        out.append(f"        built for: {cvf['baseline']}")
    cams = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])) if Path("/sys/class/video4linux").exists() else []:
        if _read(str(node / "index")) != "0":
            continue
        dev = (node / "device").resolve()
        if ":" not in dev.name:
            continue
        port = dev.name.split(":")[0]
        speed = _read(f"/sys/bus/usb/devices/{port}/speed")
        if speed:
            cams.append(f"usb:{port} {speed} Mbit/s")
    if cams:
        out.append("USB     cameras: " + "; ".join(cams))
    mods = {l.split()[0] for l in _read("/proc/modules").splitlines() if l.strip()}
    release = os.uname().release if hasattr(os, "uname") else ""
    on_disk = lambda name: any(Path(f"/lib/modules/{release}").rglob(f"{name}.ko*")) if release and Path(f"/lib/modules/{release}").exists() else False
    if mods:                                             # Linux
        miss = []
        if "uvcvideo" not in mods:
            miss.append("uvcvideo not loaded: USB cameras will not appear")
        gpu = [m for m in ("v3d", "vc4") if m in mods]
        if not gpu:
            how = "present on disk but not enabled: add dtoverlay=vc4-kms-v3d to config.txt" if on_disk("v3d") else "not in this kernel"
            miss.append(f"GPU driver (v3d/vc4) {how}. Optional: Tikka Vision does not use the GPU, so scoring is unaffected")
        out.append("Drivers " + ("; ".join(miss) if miss else "uvcvideo and the GPU driver are loaded") +
                   ("" if "uvcvideo" not in mods or miss else ""))
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    volt = next((str(h) for h in Path("/sys/class/hwmon").glob("hwmon*") if _read(f"{h}/name") == "rpi_volt"), None) if Path("/sys/class/hwmon").exists() else None
    power = []
    if temp:
        power.append(f"{int(temp)/1000:.0f} C")
    if volt:
        power.append("UNDERVOLTAGE reported (weak power supply: USB cameras can drop off)" if _read(f"{volt}/in0_lcrit_alarm") == "1" else "no undervoltage flag")
    elif Path("/sys/class/thermal").exists():
        power.append("undervoltage not visible (raspberrypi_hwmon not loaded)")
    if power:
        out.append("Power   " + ", ".join(power))
    out.append(f"Use     {default_workers(cpu['cores'])} parallel camera workers (workers = cores - 1, at most 3), OpenCV threads 1 while they run")
    if measure:
        frame = np.zeros((720, 1280, 3), np.uint8)
        cv2.randu(frame, 0, 255)
        frame = cv2.GaussianBlur(frame, (0, 0), 6)           # smooth like a real picture: random noise would make JPEG slow
        data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        full = _bench_ms(lambda: cv2.imdecode(data, cv2.IMREAD_COLOR))
        gray = _bench_ms(lambda: cv2.imdecode(data, cv2.IMREAD_GRAYSCALE))
        red = _bench_ms(lambda: cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_4))
        out.append(f"Test    1280x720 JPEG decode: colour {full:.2f} ms, grey {gray:.2f} ms, reduced quarter-size grey {red:.2f} ms "
                   f"(Tikka Vision decodes the last one for every frame: {full/red:.1f}x cheaper)")
    return "\n".join(out)


def live() -> dict:
    """Readings that change while the service runs: temperature, undervoltage, clock, memory, load."""
    out = {}
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    if t:
        out["temp_c"] = round(int(t) / 1000, 1)
    volt = next((str(p) for p in Path("/sys/class/hwmon").glob("hwmon*") if _read(f"{p}/name") == "rpi_volt"), None) if Path("/sys/class/hwmon").exists() else None
    if volt:
        out["undervoltage"] = _read(f"{volt}/in0_lcrit_alarm") == "1"
    f = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if f:
        out["cpu_mhz"] = round(int(f) / 1000)
    mem = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in _read("/proc/meminfo").splitlines() if ":" in l)}
    if mem.get("MemAvailable"):
        out["mem_available_mb"] = round(mem["MemAvailable"] / 1024)
    try:
        out["load1"] = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    return out
