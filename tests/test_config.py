"""Unit tests for studio configuration and ASS color conversions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_video_studio.config import (
    StudioConfig,
    hex_to_ass_color,
    hex_to_rgb_tuple,
    normalize_hex,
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
                        "theme": {"accent_glow": "#22C55E", "caption_font": "Impact"},
                        "audio": {"target_lufs": -16.0},
                        "edit": {"fps": 60, "max_gap_9x16": 0.35},
                    }
                ),
                encoding="utf-8",
            )
            cfg = StudioConfig.load(config_path=cfg_file)
            self.assertEqual(cfg.work_dir, (root / "tmp-work").resolve())
            self.assertEqual(cfg.deliverables_dir, (root / "exports").resolve())
            self.assertEqual(cfg.whisper_model, "small")
            self.assertEqual(cfg.theme.accent_glow, "#22C55E")
            self.assertEqual(cfg.theme.caption_font, "Impact")
            self.assertEqual(cfg.audio.target_lufs, -16.0)
            self.assertEqual(cfg.edit.fps, 60)
            self.assertEqual(cfg.edit.max_gap_9x16, 0.35)


if __name__ == "__main__":
    unittest.main()
