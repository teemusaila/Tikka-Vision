# Architecture

```
 cameras (USB)        calibration.json            scoreboard
     |                      |                         ^
 camera.py  -->  tracker.py (state machine)  -->  service.py  (Autodarts-compatible HTTP API)
                    |   ^
        detection.py   fusion.py
        (per camera)   (all cameras)
```

| Module | Job |
|---|---|
| `board.py` | Dartboard geometry in millimetres; `segment_at(x, y)` turns a position into S/D/T + number; reference points for calibration. |
| `calibration.py` | Per-camera homography image -> board plane, stored in `calibration.json`; ECC drift correction against a reference picture; the click-to-calibrate window. |
| `rings.py`, `pose.py`, `numbers.py`, `autocal.py` | Automatic calibration in four parts: finding the ring ellipses (RANSAC, thick colour regions cut out) and the bull check; camera pose from two concentric circles (closed form, then Levenberg-Marquardt); reading the printed numbers; and the orchestration (turn from ring colours, even-ring solver, `orient`). |
| `replay.py` | Runs recorded pictures (`tikka-vision record`) through the tracker again, to tune on real throws. |
| `console.py`, `hw.py` | The terminal console and the hardware report. |
| `camera.py` | Frame sources: USB (newest frame only, own thread), video files, simulator. |
| `detection.py` | Reference-frame differencing, blob -> two tip candidates per camera. |
| `fusion.py` | Chooses the tip end per camera so the cameras agree, outvotes a camera that saw something else, averages. |
| `tracker.py` | `stopped -> throw -> takeout -> throw`. Waits for the hand to leave, finds the newest dart, updates the reference, clears after takeout. No wall-clock dependence, so tests feed it synthetic frames. |
| `engine.py` | Runs the loop, owns the lock, builds the API snapshot. |
| `service.py` | Standard-library HTTP server: `/api/state`, `/api/start`, `/api/stop`, `/api/reset`, `/api/cams/state`, `/api/img/cams/{id}`, `/api/config/calibration/{auto,orient}`. |
| `sim.py` | Synthetic board and cameras with 3D darts; used by the tests, `tikka-vision simulate` and scoreboard development. |

## Why a homography is enough

A camera sees the board face as a plane. Four or more wire crossings with known board coordinates
fix the 3x3 matrix that maps any pixel on that plane to board millimetres. A dart's **tip** lies on the
face, so the tip's pixel maps to where the dart scored. The rest of the dart (barrel, shaft, flight)
stands off the plane and maps to nonsense, which is why finding the tip end matters:

1. Difference the current picture with the reference taken before the dart (so only the new dart is left).
2. Take out everything wider than a barrel (the flights) and find the straight line that carries most of the rest: the
   dart's barrel, shaft and point. Its two ends are the tip candidates. The biggest changed piece is often the flight
   alone, so it is only a fallback.
3. Carried to the board plane, that line passes through the place where the dart sticks in. `fusion.py` takes the point
   where the cameras' lines cross, so the steel point itself need not be visible. Where it is, its end refines the place:
   a black point is looked for along the dart's line at a much lower threshold (`point_level`) and is found in about 80 % of
   views. Two cameras that both see it are believed even when the third is blocked.
4. A new dart can push the ones beside it, and these then differ too. Each camera therefore also passes on what else may
   be the dart. When the first choices do not agree, a combination on which all three do is looked for; it only
   replaces two cameras that both saw the dart end in one place when it is as well supported itself.

Two or three cameras at different angles are what make that choice reliable and what average out the
error from a camera seeing the dart edge-on.

## Events

`Started` and `Stopped` come from the API. The rest come from the pictures:

| Event | Meaning |
|---|---|
| `Throw detected` | After about 3 calm frames, a new dart-shaped change that at least two cameras agree on. |
| `Takeout started` | The third dart was detected, **or a hand pulled a dart out** before that. Status "Takeout in progress". All throws stay listed until the board is empty, so a scoreboard scores every dart however many are pulled at a time. |
| `Takeout finished` | The board matches the empty-board picture on every camera again: throws are cleared. |
| `Dart fell out` | A dart disappeared with no hand near the board. It was thrown, but scores nothing (a miss with `bouncer: true`), and the turn goes on. |
| `Lighting changed` | The whole picture changed brightness but still shows the same thing (lights on or off) and stayed that way for about 12 calm frames: the references are rebuilt. With darts in the board, the empty-board picture is carried over to the new light by the smoothed brightness ratio. |

A hand in view (the image changing from frame to frame) is never examined. A dart that bounces off the board and leaves nothing behind produces no event.

## Takeout and reset

After three darts the state is `takeout`. When the picture matches the stored empty-board picture the
darts are out, the throws are cleared and the empty reference is refreshed (this also follows slow
lighting changes). Bouncing a dart out, or pulling one early, is handled the same way: the board is compared
with the *empty* reference, not with the last dart.

If hardly any more of the empty board is covered than before (`pushed_growth`), an older dart only moved or sagged: no
throw. A dart shakes for a moment after it hits, so its place is measured again after `settle_frames` (0.3 s), before
it is reported: the middle one of `settle_looks` measurements.

A dart is reported once it has stayed in the board for `confirm_frames` (18 frames, 0.6 s). One that disappears with no
hand near the board fell out: it stays in the list as a miss with `bouncer: true`, so it scores nothing but was thrown.
A hand is told from a falling dart by how much of the picture moves and for how long (`hand_fraction`, `hand_frames`).

## API compatibility

`/api/state` returns the fields the Tikka scoreboard reads from Autodarts: `connected`,
`running`, `status` ("Throw", "Takeout in progress", "Stopped"), `event`, `numThrows`, and
`throws[].segment.{number,multiplier}` with `coords` in units of the outer double radius (y up).
`PUT /api/start`, `PUT /api/stop` and `POST /api/reset` work the same way. Point the scoreboard's
board address at `http://<pi>:3181`.

## Known limits

- Detection is tuned on one real setup (three HBVCAM cameras, one board, one lamp). Other cameras and lights may need
  `DetectionParams` tuned on recorded footage (`tikka-vision record`, `tikka-vision replay`).
- A dart landing right next to another one can merge with it in a camera's view; the other cameras
  outvote it, but with two cameras a merge can go wrong.
- Lens distortion is not modelled (a homography assumes a pinhole camera). Wide-angle cameras would need
  an undistort step first.
- Auto-calibration needs the board's red and green rings in view and of normal colour. When the
  printed numbers cannot be read, the board's turn needs one extra fact (a ring of cameras plus one dart at the 20, a camera azimuth, or a previous calibration).

## What was tried and left out

- **Lens distortion.** A radial term fitted to the ring pixels of three real cameras improved the fit by 4 % (2.75 to
  2.64 mm rms, which is mostly the width of the ring bands). Independently, the bull, which takes no part in the
  calibration, lands 0.9 to 1.4 mm from the middle of the board on all three cameras. A pinhole model is enough for these
  cameras; the bull check (`bull_mm`, refused above 7 mm) guards every calibration.
- **Ink amount per printed number**, as a second feature next to label width: +0.04 correlation on the real board, slightly
  less margin on the simulator. Not worth the extra code.
- **Darts in a tight cluster** (all three within 22 mm): about 87 % of segments right in simulation against 98 % for normal
  spreads. Tip ends that lie against an older dart are now distrusted, which helps a little; this stays the weakest case and
  such throws are flagged `uncertain`.

## Measured on real games

On 201 real throws of one evening (steel darts, three cameras), throws placed by fewer than three agreeing cameras went from
43 to 7 when the thin part of the dart replaced the biggest blob and the cameras could offer alternatives.
Letting two cameras place a dart and checking with the third camera's line, the seen points brought the typical miss from
1.36 to 1.07 mm. Tried without gain: fitting the axis to the weighted middle of each cross-section of the barrel.
