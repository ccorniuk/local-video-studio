"""Unit tests for studio configuration and ASS color conversions."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_video_studio.config import (
    StudioConfig,
    hex_to_ass_color,
    hex_to_rgb_tuple,
    normalize_hex,
    register_windows_nvidia_dlls,
    resolve_slug_dir,
    validate_slug,
)


class TestConfig(unittest.TestCase):
    def test_hex_to_ass_bgr_conversion(self) -> None:
        # #F4F2EC -> R=F4, G=F2, B=EC -> ASS &H00ECF2F4
        self.assertEqual(hex_to_ass_color("#F4F2EC"), "&H00ECF2F4")
        # #3B82F6 -> R=3B, G=82, B=F6 -> ASS &H00F6823B
        self.assertEqual(hex_to_ass_color("#3B82F6"), "&H00F6823B")
        # Alpha channel support
        self.assertEqual(hex_to_ass_color("#0C0D12", alpha=0x90), "&H90120D0C")
        self.assertEqual(hex_to_rgb_tuple("#3B82F6"), (0x3B, 0x82, 0xF6))
        self.assertEqual(normalize_hex("not-a-color", "#112233"), "#112233")

    def test_load_studio_json_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "studio.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "work_dir": "./tmp-work",
                        "deliverables_dir": "./exports",
                        "whisper_model": "small",
                        "vocabulary_replacements": {"my-?brand": "MyBrand"},
                        "theme": {"accent_glow": "22c55e", "bg_dark": "bad-hex", "caption_font": "Impact"},
                        "audio": {"target_lufs": -16.0},
                        "edit": {"fps": 60, "max_gap_9x16": 0.35, "punch_in_scale": 1.0},
                    }
                ),
                encoding="utf-8",
            )
            cfg = StudioConfig.load(config_path=cfg_file)
            self.assertEqual(cfg.work_dir, (root / "tmp-work").resolve())
            self.assertEqual(cfg.deliverables_dir, (root / "exports").resolve())
            self.assertEqual(cfg.whisper_model, "small")
            self.assertEqual(cfg.theme.accent_glow, "#22C55E")
            self.assertEqual(cfg.theme.bg_dark, "#121318")  # invalid hex falls back
            self.assertEqual(cfg.theme.caption_font, "Impact")
            self.assertEqual(cfg.audio.target_lufs, -16.0)
            self.assertEqual(cfg.edit.fps, 60)
            self.assertEqual(cfg.edit.max_gap_9x16, 0.35)
            self.assertEqual(cfg.edit.punch_in_scale, 1.0)

    def test_load_missing_explicit_config_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            StudioConfig.load(config_path=Path("/nonexistent/studio.json"))

    def test_apply_dict_validation(self) -> None:
        cfg = StudioConfig()
        with self.assertRaises(ValueError):
            cfg.apply_dict({"audio": {"target_lufs": True}})
        with self.assertRaises(ValueError):
            cfg.apply_dict({"edit": {"max_gap_16x9": False}})
        with self.assertRaises(ValueError):
            cfg.apply_dict({"edit": {"fps": 0}})
        with self.assertRaises(ValueError):
            cfg.apply_dict({"edit": {"rms_window_ms": -5}})
        with self.assertRaises(ValueError):
            cfg.apply_dict({"audio": {"true_peak_db": math.nan}})
        with self.assertRaises(ValueError):
            cfg.apply_dict({"edit": {"max_gap_9x16": math.inf}})

    def test_validate_slug_and_resolve_slug_dir(self) -> None:
        self.assertEqual(validate_slug("demo-vid_01"), "demo-vid_01")
        for bad in ("", "..", ".", "../evil", "a/b", r"a\b", "-leading", "C:\\abs", "/abs", "a" * 65):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                validate_slug(bad)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            resolved = resolve_slug_dir(base, "my-project")
            self.assertEqual(resolved, (base / "my-project").resolve())
            with self.assertRaises(ValueError):
                resolve_slug_dir(base, "..")

    def test_register_windows_nvidia_dlls_uses_site_and_sysconfig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site"
            dll_dir = site_dir / "nvidia" / "cublas" / "bin"
            dll_dir.mkdir(parents=True)
            (dll_dir / "cublas64_12.dll").write_bytes(b"")

            added: list[str] = []
            with (
                mock.patch("local_video_studio.config.sys.platform", "win32"),
                mock.patch("local_video_studio.config.os.add_dll_directory", side_effect=added.append, create=True),
                mock.patch("local_video_studio.config.site.getsitepackages", return_value=[str(site_dir)]),
                mock.patch("local_video_studio.config.sysconfig.get_path", return_value=str(site_dir)),
            ):
                register_windows_nvidia_dlls()

            self.assertEqual(added, [str(dll_dir.resolve())])


if __name__ == "__main__":
    unittest.main()
