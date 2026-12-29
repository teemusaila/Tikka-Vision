# Tikka Vision

Camera-based darts scoring for a Raspberry Pi: capture, calibration, dart detection, and an
Autodarts-compatible HTTP API so the Tikka scoreboard can use it unchanged.

## Layout

`src/tikka_vision/` (board, calibration, autocal, camera, detection, fusion, tracker, engine, service, sim, cli, config),
`tests/`, `docs/` (ARCHITECTURE.md, CALIBRATION.md), `config.example.toml`.

## Workflow

- Python 3.11+, venv in `.venv`: `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.
- `.venv/bin/python -m pytest -q` before every commit (a few minutes; the pipeline tests run the whole
  detection chain on synthetic cameras).
- Detection changes: check them with `tikka-vision simulate` and the pipeline tests, and note that the simulator is
  kinder than real footage. Prefer tuning `DetectionParams` over special cases.
- Commit as `teemusaila <44017932+teemusaila@users.noreply.github.com>`.

## Rules

- `config.toml`, `calibration.json` and `captures/` are local and git-ignored. Never commit camera pictures of
  people or the home.
- Keep the `/api/state` shape compatible with Autodarts (see docs/ARCHITECTURE.md); the scoreboard depends on it.
- The tracker must stay independent of wall-clock time so tests stay deterministic.
- Dependencies stay at numpy and OpenCV (Alpine ships both as apk packages). No web framework, no YAML: the target is a
  small diskless Linux where `pip install` is not an option.
