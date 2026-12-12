"""Entry point for `python -m local_video_studio`."""

from __future__ import annotations

import sys

from local_video_studio.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
