# Calibrating the cameras

## Automatic (recommended)

With the board empty and lit, run `tikka-vision autocalibrate`. For each camera it:

1. finds the red/green double ring and treble ring (HSV colour, so the board needs its normal red and green) and fits an ellipse to each;
2. fits the camera pose (focal length, position, angle) so that both ellipses are circles of 170 and 107 mm on one plane; this gives the picture-to-board mapping, to a fraction of a millimetre in simulation;
3. reads the red/green pattern around the ring to find the board's turn **modulo 36 degrees** (the pattern repeats every two segments).

That leaves the board's turn in steps of 36 degrees (ten possibilities). It is settled in this order:

- **The printed numbers (automatic).** The numbers on the outer ring are unwrapped into a strip, the width of each label is measured (a two-digit number is about twice as wide as a one-digit one) and the 20 widths are matched against the board's number order, which looks different from every turn. The cameras' votes are added; the result is used only if it is clearly the best (correlation 0.45 or more and 0.15 ahead of the next turn), otherwise nothing is guessed. On the first real pictures (three cameras, the board with darts in it) 60 of 60 labels were read and the printed 20 landed 1.6 degrees from the top with no clicking and no dart. A camera that sees the numbers badly (a very grazing view) may not be sure on its own: in a ring the others carry it. Fonts differ; the thresholds are `number_*` in `AutoParams`.
- **Otherwise one of these closes it:**

- **A ring of cameras** (`ring_spacing = 120` for three): the cameras must stand 120 degrees apart, which fixes the turns *relative to each other*. If the layout is not clearly an even ring, the command refuses instead of guessing. Then start the service, `PUT /api/start`, throw **one dart at the 20** and run `tikka-vision orient` (or `POST /api/config/calibration/orient`). It rotates all cameras by the multiple of 36 degrees that puts that dart in the 20.
- **An azimuth** for a camera, in the config or `--azimuth cam0=30`: where it stands in degrees clockwise from the 20 as seen from above, to within 18 degrees.
- **A previous calibration:** the boot-time case. The old azimuth is the hint, so nothing needs to be given, and a result that differs from the old calibration by more than 25 mm is refused (`force=1` overrides).

Every result is also checked against the **bull**: it takes no part in the calibration, so it must land within 7 mm of the middle of the board (`bull_mm` in the result; about 1 mm on the real board). A calibration is refused while darts are in the board, or when the picture shows a few compact changes against the empty-board picture it was last calibrated on (darts left in).

Hints and checks protect you from a wrong result: it is better to keep the old calibration than to accept a rotated board.

Auto-calibration needs the whole double and treble rings visible and not hidden by darts, a picture not badly over- or under-exposed, and the usual red and green ring colours. Boards with faded or unusual colours may need `AutoParams` tuned (saturation and value thresholds in `autocal.py`), or the manual method below.

## Manual (clicking)

Each camera needs its own calibration. Do it once after mounting, and again if a camera is moved.

1. Light the board evenly and keep the cameras' exposure fixed (`exposure:` in `config.toml`).
2. Make sure the board is empty: no darts, no hand.
3. Run `tikka-vision calibrate cam0`. A window shows the camera picture. Click the eight points it asks
   for, in order (the top of the window names the next one). They are where the wires cross the
   outer edge of the double ring and the outer edge of the treble ring at the 20|1, 6|10, 3|19 and 11|14 boundaries.
   Backspace undoes a click, Enter saves, Esc cancels.
4. The tool prints the RMS error of the reference points (clicks should land within a pixel or two) and
   stores the calibration in `calibration.json` and the picture in `captures/refs/cam0.png`.
5. Check it: `tikka-vision run`, `PUT /api/start`, throw a dart at a treble and compare the reported segment.

On a Pi without a screen, take a still (`tikka-vision snapshot cam0 -o cam0.png`), copy it to your computer,
run `tikka-vision calibrate cam0 --image cam0.png` there (needs `pip install tikka-vision[gui]` for the window),
and copy `calibration.json` and `captures/refs/` back. You can also give the clicks directly:
`--points "x,y x,y ..."` in reference-point order (`python -c "from tikka_vision import board; print(board.reference_points())"`).

## At boot

`tikka-vision recalibrate` captures a fresh empty-board picture per camera and aligns it with the reference
picture (ECC, homography model). The warp is folded into the original calibration, so running it at every
boot does not accumulate error. If a camera moved more than `--max-shift` pixels, or the pictures can't be
aligned (board covered, lights off), it leaves the calibration alone and exits non-zero; calibrate again.

Typical boot order on a Pi: lights on, wait a few seconds for exposure to settle, `tikka-vision recalibrate`,
then `tikka-vision run`.

## Live calibration

While a game is on and the board is empty, lit and calm, the service measures one camera every 5 seconds and keeps
the median of the last 24 measurements. When that differs from the calibration in use by 0.3 mm or more it is taken
over, only ever between turns. A single calibration jitters by about 0.4 mm; the median by 0.1 to 0.2 mm.

It waits 5 seconds after any change of light, and only measures when the board is about as bright as in the picture
of the last full calibration, so make that one with the board's LEDs on. It never goes further than 25 mm from the
last full calibration. `GET /api/config/calibration/live` shows what it sees. Off: `live_calibration = false`.

The correction is for perspective (a homography per camera). Lens distortion is not modelled, and averaging does not
remove what it causes.

## Tips

- Click the wire crossings, not the middle of a segment. The wires are thin: zoom the picture first (the window
  uses the full camera resolution).
- Use a fixed exposure and white balance; otherwise the picture changes when someone walks past.
- If the error is large for one camera, one point is probably misplaced. Undo and redo that click.
