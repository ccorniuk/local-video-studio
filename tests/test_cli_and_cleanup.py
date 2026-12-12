"""CLI integration tests for `init`, `plan`, and `clean`."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from local_video_studio.cli import main
from tests.test_edit_plan import _write_synthetic_wav


class TestCLIAndCleanup(unittest.TestCase):
    def test_init_plan_and_clean_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "studio.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["init", "--output", str(cfg_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(cfg_path.is_file())

            # Create fake work scratch + deliverable for a slug
            work_slug = root / "work" / "demo-vid"
            deliv_slug = root / "deliverables" / "demo-vid"
            work_slug.mkdir(parents=True)
            deliv_slug.mkdir(parents=True)
            _write_synthetic_wav(work_slug / "audio_16k.wav", duration_sec=4.0)
            (work_slug / "transcript.json").write_text(
                json.dumps(
                    {
                        "input": "raw.mp4",
                        "segments": [
                            {
                                "start": 0.5,
                                "end": 1.5,
                                "text": "Hello world.",
                                "words": [
                                    {"word": "Hello", "start": 0.5, "end": 0.9},
                                    {"word": "world.", "start": 0.95, "end": 1.5},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (deliv_slug / "demo-vid_16x9.mp4").write_bytes(b"fake-final-mp4")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_plan = main(["--config", str(cfg_path), "plan", "--slug", "demo-vid", "--mode", "16x9"])
            self.assertEqual(rc_plan, 0)
            self.assertTrue((work_slug / "edit_plan.json").is_file())
            self.assertTrue((work_slug / "captions_16x9.ass").is_file())

            # Dry-run clean leaves work folder intact
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc_dry = main(["--config", str(cfg_path), "clean", "--slug", "demo-vid", "--dry-run"])
            self.assertEqual(rc_dry, 0)
            self.assertTrue(work_slug.exists())

            # Real clean deletes scratch work folder but preserves deliverables!
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc_clean = main(["--config", str(cfg_path), "clean", "--slug", "demo-vid"])
            self.assertEqual(rc_clean, 0)
            self.assertFalse(work_slug.exists())
            self.assertTrue((deliv_slug / "demo-vid_16x9.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
