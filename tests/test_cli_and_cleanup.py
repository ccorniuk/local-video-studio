"""CLI integration tests for `init`, `plan`, and `clean`."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from local_video_studio.cleanup import clean_project
from local_video_studio.cli import main
from local_video_studio.config import StudioConfig
from local_video_studio.cover import make_cover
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
            self.assertTrue((work_slug / "edit_plan_16x9.json").is_file())
            self.assertTrue((work_slug / "captions_16x9.ass").is_file())

            # Chapters uses edit_plan_16x9.json cleanly
            buf_ch = io.StringIO()
            with redirect_stdout(buf_ch):
                rc_ch = main([
                    "--config", str(cfg_path), "chapters",
                    "--slug", "demo-vid", "--mode", "16x9", "--markers", "0:Intro",
                ])
            self.assertEqual(rc_ch, 0)
            self.assertIn("00:00 Intro", buf_ch.getvalue())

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

    def test_slug_traversal_and_missing_config_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "studio.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "--output", str(cfg_path)]), 0)

            for bad_slug in ("..", "../escape", str(root / "abs")):
                err = io.StringIO()
                with redirect_stderr(err):
                    rc = main(["--config", str(cfg_path), "clean", "--slug", bad_slug])
                self.assertEqual(rc, 1)
                self.assertIn("Invalid project slug", err.getvalue())

            err_cfg = io.StringIO()
            with redirect_stderr(err_cfg):
                rc_cfg = main(["--config", str(root / "missing.json"), "clean", "--slug", "ok-slug"])
            self.assertEqual(rc_cfg, 2)

    def test_cleanup_reports_failed_removals_without_ignoring_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = StudioConfig(work_dir=root / "work", deliverables_dir=root / "deliverables")
            work = cfg.work_dir / "locked"
            work.mkdir(parents=True)
            locked_file = work / "big.bin"
            locked_file.write_bytes(b"x" * 1024)

            def fake_rmtree(path, onexc=None, onerror=None):
                exc = PermissionError("access denied")
                if onexc is not None:
                    onexc(None, str(locked_file), exc)
                elif onerror is not None:
                    onerror(None, str(locked_file), (type(exc), exc, None))

            with mock.patch("local_video_studio.cleanup.shutil.rmtree", side_effect=fake_rmtree):
                summary = clean_project(slug="locked", config=cfg)

            self.assertTrue(summary.failed_removals)
            self.assertIn("access denied", summary.failed_removals[0])
            self.assertFalse(summary.removed)

    def test_cli_catches_called_process_error_and_cover_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "studio.json"
            with redirect_stdout(io.StringIO()):
                main(["init", "--output", str(cfg_path)])

            err = io.StringIO()
            with (
                mock.patch(
                    "local_video_studio.cli.run_qc",
                    side_effect=subprocess.CalledProcessError(1, ["ffprobe"]),
                ),
                redirect_stderr(err),
            ):
                rc = main(["--config", str(cfg_path), "qc", "--input", str(root / "x.mp4")])
            self.assertEqual(rc, 1)

            cfg = StudioConfig(work_dir=root / "work", deliverables_dir=root / "deliverables")
            hero = root / "hero.png"
            hero.write_bytes(b"png")
            # Missing optional explicit bg / prop_html raise FileNotFoundError (when optional extras mocked)
            with mock.patch.dict("sys.modules", {"PIL": mock.MagicMock(), "playwright.sync_api": mock.MagicMock()}):
                with self.assertRaises(FileNotFoundError):
                    make_cover(
                        hero_path=hero, slug="demo", fmt="16x9",
                        kicker="K", line1="L1", line2="L2",
                        bg_path=root / "missing-bg.jpg", skip_cutout=True, config=cfg,
                    )
                with self.assertRaises(FileNotFoundError):
                    make_cover(
                        hero_path=hero, slug="demo", fmt="16x9",
                        kicker="K", line1="L1", line2="L2",
                        prop_html_path=root / "missing-prop.html", skip_cutout=True, config=cfg,
                    )


if __name__ == "__main__":
    unittest.main()
