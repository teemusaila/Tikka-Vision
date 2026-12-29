# Changelog

Versions are numbered [MAJOR.MINOR.PATCH](https://semver.org): PATCH fixes things, MINOR adds things, MAJOR changes
something you have to act on when updating. Each version is a tag and a
[release](https://github.com/teemusaila/Tikka-Vision/releases) with a download.

## 1.0.0 (2026-12-29)

The first public version. In it:

- Capture from two or more USB cameras, told apart by USB port, on a Raspberry Pi 5 with Alpine Linux or another Linux.
- Calibration without clicking, from the board's rings and printed numbers, and small corrections while the board is in use.
  A camera's stuck white balance does not disturb it.
- Dart detection from the barrel and the steel point, combined over the cameras; pushed or sagging older darts are not
  counted, and a dart that falls out scores nothing.
- An HTTP API compatible with Autodarts, so that the [Tikka](https://github.com/teemusaila/Tikka) scoreboard can use it.
- A simulator, recording and replay, and a terminal console.
