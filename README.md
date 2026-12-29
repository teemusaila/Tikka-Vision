# Tikka Vision

Camera-based darts scoring for a Raspberry Pi, the camera half of [Tikka](https://github.com/teemusaila/Tikka)
("tikka" is Finnish for both a dart and a woodpecker). Three cameras watch the board; Tikka Vision finds each
dart, works out which segment it hit and serves the result over an HTTP API compatible with
[Autodarts](https://autodarts.io), so a scoreboard written for Autodarts (for example the
[Tikka scoreboard](https://github.com/teemusaila/Tikka)) can use it unchanged. Tikka Vision is an independent
project, not made by or affiliated with Autodarts.

What is in it:

- **Cameras:** USB capture (newest frame only), stable naming by USB port, video files for tuning.
- **Calibration:** no clicking needed. `tikka-vision autocalibrate` finds the red and green rings, fits each camera's
  pose from the two ring ellipses (it recovers focal length, height and angle as well) and works out the board's
  turn from the ring colours. Cameras that stand evenly around the board (three, 120 degrees apart) are solved
  together without any hint, and the board's turn is read from the numbers printed on it (a dart at the 20, `tikka-vision orient`, is the fallback).
  Clicking eight wire crossings still works (`tikka-vision calibrate`), and `tikka-vision recalibrate` re-aligns a camera that was bumped.
- **Detection:** reference-frame differencing, tip finding, multi-camera fusion that outvotes a camera that
  saw something else, takeout detection.
- **No login, so not on the network:** on the Pi the API listens on 127.0.0.1 only; the scoreboard reaches it through its own signed-in CGI. Cross-site requests and unknown host names are refused in any case.
- **Service:** `/api/state`, `/api/start`, `/api/stop`, `/api/reset`, camera health and live stills,
  `POST /api/config/calibration/auto` and `/orient`. Standard library only: no web framework to install.
- **Uses the Pi 5's hardware, and says what it lacks:** [docs/RASPBERRY_PI_5.md](docs/RASPBERRY_PI_5.md) has the specifications (with sources), what the Alpine install has and has not loaded, and the tuning: reduced-size JPEG decoding, one worker per camera, RAM evidence pictures, `tikka-vision hwinfo`.
- **Made for a small diskless Linux:** runs on Alpine's own `py3-numpy` and `py3-opencv` packages (nothing to compile),
  finds cameras by USB port without udev, re-opens a camera that dropped off the bus, decodes only the frames it
  examines and looks at a quarter-size picture until something changes (3 cameras at 1280x720: about 0.5 ms per
  idle frame on a laptop, 14 times less than the first version).
- **Simulator:** a synthetic board with 3D darts and three cameras. The whole pipeline is tested on it, and
  `tikka-vision simulate --serve` lets you develop a scoreboard without hardware.

> **Status:** in use on the author's own board (Raspberry Pi 5, three HBVCAM cameras 120 degrees apart, steel darts), and
> tuned and tested on that setup only. On 201 recorded throws of real games, 194 were placed by three agreeing cameras and
> 4 more by two that both saw the point; the place typically agrees with a further camera to about 1 mm. A dart within a
> millimetre or so of a wire can still go either way, and a dart almost hidden behind others stays the hardest case. Other
> cameras, lights or boards may need some [settings](docs/ARCHITECTURE.md#known-limits) tuned.

> **This code was generated with AI** (Claude by Anthropic), directed and tested by the author. Review it before relying
> on it.

## Quick start

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # a few minutes

.venv/bin/tikka-vision simulate --rounds 2  # a scripted game on simulated cameras
.venv/bin/tikka-vision simulate --serve     # the same, on http://127.0.0.1:3181
curl -X PUT localhost:3181/api/start; curl localhost:3181/api/state
```

On the Pi:

```sh
cp config.example.toml config.toml     # set the cameras (usb:PORT, see `tikka-vision cameras`)
tikka-vision cameras                        # lists them by USB port
tikka-vision autocalibrate                  # empty, lit board: finds the rings, no clicking
tikka-vision run                            # serves http://<pi>:3181
#   with a ring of cameras: PUT /api/start, throw ONE dart at the 20, then:  tikka-vision orient
```

Point a scoreboard's board address at `http://<pi>:3181`. Calibration is explained in
[docs/CALIBRATION.md](docs/CALIBRATION.md).

## Commands

| Command | Does |
|---|---|
| `tikka-vision run` | Start the scoring service. |
| `tikka-vision cameras` | List cameras by USB port. |
| `tikka-vision hwinfo` | CPU, NEON, RAM, GPU, USB, power and missing drivers on this machine, how Tikka Vision uses them, and a decode timing. |
| `tikka-vision snapshot CAM` | Save a still from a camera. |
| `tikka-vision autocalibrate [CAM...]` | Calibrate from the board's rings (empty board). `--azimuth CAM=DEG` or `ring_spacing` in the config resolves the board's turn. |
| `tikka-vision orient` | Fallback when the numbers could not be read: set the turn from one dart thrown at the 20. |
| `tikka-vision console` | Terminal console (`tk`): live performance, board, calibration and editable settings, log. |
| `tikka-vision record`, `tikka-vision replay DIR` | Save the pictures the service examines while you throw, then run them through the tracker again: tuning on real darts. |
| `tikka-vision monitor` | One line of performance every few seconds (`/api/metrics`; `/metrics` is Prometheus text). |
| `tikka-vision calibrate CAM` | Click-to-calibrate (or `--image`, `--points`). |
| `tikka-vision recalibrate` | Re-align calibrations to their reference pictures (run at boot). |
| `tikka-vision simulate` | Simulated cameras: scripted game, or `--serve` for the API. |

## What it needs

- A Raspberry Pi 5 (what it is tested on) or another Linux computer with USB cameras; Python 3.11 or newer, NumPy and OpenCV.
- At least two cameras that see the whole board from different sides; three are much better.
- A board with the usual red and green rings, evenly lit. The cameras' exposure should be fixed.

## Licence

MIT.
