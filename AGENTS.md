# Repository Guide (`local-video-studio`)

`local-video-studio` is a Python 3.10+ local video production CLI whose core planning, FFmpeg filter generation, QC, and cleanup modules have zero third-party runtime dependencies.

## Engineering Rules

- **Keep core stdlib-only:** `config.py`, `edit_plan.py`, `ffmpeg_ops.py`, `cleanup.py`, and `cli.py` must import only Python standard library modules so unit tests run fast in CI without GPU/ML wheels.
- **Optional heavy extras:** Keep `faster-whisper`, `rembg`, `playwright`, `opencv-python`, `Pillow`, and `numpy` strictly behind lazy imports inside `transcribe.py` and `cover.py`.
- **Theme everything via `studio.json`:** Never hardcode personal filesystem paths, usernames, or private brand names.

## Common Commands

- Install core editable: `python -m pip install --no-deps -e .`
- Run test suite: `python -m unittest discover -s tests -v`
- Validate agent skills: `python -m skill_lint . --strict`

## Verification

Before committing, confirm all unit tests pass and `python -m skill_lint . --strict` exits `0`.
