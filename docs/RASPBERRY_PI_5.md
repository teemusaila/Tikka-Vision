# Raspberry Pi 5: what it offers and how Tikka Vision uses it

Specifications are from Raspberry Pi's own pages ([product page](https://www.raspberrypi.com/products/raspberry-pi-5/),
[processors](https://www.raspberrypi.com/documentation/computers/processors.html),
[USB power delivery white paper](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009856-WP-1-USB%20Power%20delivery%20on%20Raspberry%20Pi%205.pdf)).
The "measured on the Pi" column was read from a real Pi 5 running Alpine Linux (kernel 6.18 rpi) with `/proc` and `/sys`.

| Part | Official specification | Measured on the Pi | What Tikka Vision does with it |
|---|---|---|---|
| CPU | BCM2712, 4 x Arm Cortex-A76 (Armv8-A), up to 2.4 GHz, 64 kB L1 I and D per core, 512 kB L2 per core, 2 MB shared L3 | 4 cores, 2.4 GHz, governor `performance`; features `asimd` (NEON), `asimddp` (dot product), `asimdhp` (half precision), `aes`, `crc32`, `atomics` | OpenCV's NEON code does the pixel work (use the Alpine `py3-opencv`, built for NEON). One worker thread per camera, three of the four cores; the fourth stays free for the camera threads, the web servers and the lights. |
| GPU | VideoCore VII, 12 cores, OpenGL ES 3.1 and Vulkan 1.3 | `v3d.ko` and `vc4.ko` are in the kernel but **not loaded**: `config.txt` has no `dtoverlay=vc4-kms-v3d`, so there is no `/dev/dri` | Not used. OpenCV has no OpenCL backend for VideoCore, so its image operations cannot run on it, and the scoring work per frame is milliseconds on the CPU anyway. Enabling the GPU would only cost memory and boot time. |
| Video | 4Kp60 HEVC hardware decode; "other codecs run in software" (no hardware JPEG or H.264 encode listed) | `rpi_hevc_dec` loaded | The cameras send MJPEG, which is decoded on the CPU. Tikka Vision therefore decodes **reduced-size grey** (quarter size, `IMREAD_REDUCED_GRAYSCALE_4`) for every frame and the full picture only when a dart must be located. |
| RAM | LPDDR4X-4267, 32-bit, up to 17 GB/s; 1 to 16 GB | 8 GB, about 7.7 GB available; THP off; CMA 64 MB | The working set is tens of MB: JPEGs of the references and of the last 24 throws' pictures are kept for evidence images (`/api/img/throw/ID/CAM`). Nothing is swapped or reloaded. |
| USB | 2 x USB 3.0 (5 Gbit/s) and 2 x USB 2.0, through the RP1 chip | the three HBVCAM cameras enumerate as USB 2.0 (480 Mbit/s): one on one bus, two on another | MJPEG 720p30 is about 10 to 15 Mbit/s per camera: far below the bus. Cameras are found by USB port (`usb:1-1`), not by `/dev/videoN`. |
| Power | 5 V / 5 A recommended; USB ports get 1.6 A with a 5 A supply, otherwise 600 mA (`usb_max_current_enable=1` forces 1.6 A) | `rpi_volt` hwmon present (undervoltage flag readable); fan and thermal zone present | `tikka-vision hwinfo` shows the undervoltage flag and temperature. Three USB cameras on a 600 mA budget can drop off the bus: a 27 W supply is the fix, `usb_max_current_enable=1` only helps if the supply really can deliver 5 A. |
| Camera ISP | PiSP, 1 gigapixel/s, for the MIPI camera connectors | `pisp_be` loaded | Not involved: these cameras are USB UVC. (MIPI cameras would be a different source class.) |

## Drivers: what the current Alpine install lacks

Present and needed: `uvcvideo` (USB cameras), cpufreq (`performance`, 2.4 GHz), `cpu_thermal`, `raspberrypi_hwmon` (undervoltage),
`pwm_fan`. Missing but **optional**: `v3d`/`vc4` (GPU). To load them, add `dtoverlay=vc4-kms-v3d` to
`config.txt` (and the Mesa packages if something is to use them). Tikka Vision works without; `tikka-vision hwinfo` says which are
loaded. `raspberrypi-utils` (with `vcgencmd`) is an Alpine package if you want the firmware's own throttling report.

## Tuning in the code

- **Quarter-size first.** An idle frame costs a reduced JPEG decode, a 3x3 blur and a quarter-size difference. Only
  when something changed does the full-size picture get decoded, joined and measured.
- **Parallel cameras.** `workers` (default cores - 1, at most 3) runs each camera's decode and difference on its own
  thread; OpenCV releases the interpreter lock, so they really run side by side. OpenCV's own thread pool is set
  to one thread while the workers run, so they do not fight for the four cores. `cpu_affinity = [1, 2, 3]`
  keeps the work off core 0 if the scoreboard's web server needs the headroom.
- **Camera thread** takes every frame off the camera (so the driver's buffer is never stale) but hands over a JPEG only as
  often as pictures are examined (`loop_fps`, 15 to 20).
- **Idle when stopped.** With the board stopped the engine looks twice a second.

## Measured (on a 10-core laptop; the Pi has not run this yet)

`tools/bench.py 25 --jpeg MODE --workers N`, three simulated 1280x720 cameras, pictures JPEG-compressed, decode included:

| Pictures | Median per frame set | p99 |
|---|---|---|
| fully decoded first, one thread | 3.56 ms | 10.8 ms |
| reduced decoding, one thread | 2.01 ms | 13.1 ms |
| reduced decoding, 3 worker threads | **0.81 ms** | 5.3 ms |

The same 75 darts scored identically in all three (96 % of segments right, median error 0.71 mm, no missed or false darts).
A Pi 5 core is several times slower than a laptop core, so expect roughly 3 to 6 times these figures: still well inside the
50 ms available per frame at 20 frames/s. Run `tikka-vision hwinfo` on the Pi for its own decode timings, and
`python tools/bench.py` and `tools/loadtest.py` for the rest.
