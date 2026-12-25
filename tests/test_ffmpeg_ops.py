"""Unit tests for FFmpeg expression builders, HDR tonemap injection, LUFS filters, and cover HTML."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_video_studio.config import AudioSettings, BrandTheme, StudioConfig
from local_video_studio.cover import render_cover_html
from local_video_studio.edit_plan import build_ass_subtitles
from local_video_studio.ffmpeg_ops import (
    HLG_TONEMAP_FILTER,
    LoudnessInfo,
    ProbeInfo,
    _build_atempo_chain,
    build_balanced_sum_expr,
    build_linear_loudnorm_filter,
    build_render_filter_complex,
    build_select_expressions,
    escape_ffmpeg_filter_path,
    measure_loudness_lufs,
    parse_punch_in_windows,
    render_from_edit_plan,
)


class TestFFmpegOpsAndCoverHTML(unittest.TestCase):
    def test_balanced_binary_tree_sum_expression(self) -> None:
        self.assertEqual(build_balanced_sum_expr([]), "0")
        self.assertEqual(build_balanced_sum_expr(["a"]), "a")
        self.assertEqual(build_balanced_sum_expr(["a", "b", "c", "d"]), "((a+b)+(c+d))")

        # 128 clips should stay logarithmic depth (depth 7, not 127)
        terms = [f"t{i}" for i in range(128)]
        expr = build_balanced_sum_expr(terms)
        max_depth = 0
        depth = 0
        for ch in expr:
            if ch == "(":
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ")":
                depth -= 1
        self.assertEqual(max_depth, 7)

    def test_select_expressions_and_render_filter_graph(self) -> None:
        clips = [{"fs": 10, "fe": 40}, {"fs": 90, "fe": 150}]
        v_sel, a_sel = build_select_expressions(clips, fps=30)
        self.assertEqual(v_sel, "(gte(n,10)*lt(n,40)+gte(n,90)*lt(n,150))")
        self.assertEqual(a_sel, "(gte(t,10/30)*lt(t,40/30)+gte(t,90/30)*lt(t,150/30))")

        loud = LoudnessInfo(input_i=-21.4, input_tp=-3.2, input_lra=6.5, input_thresh=-32.1)
        ln_filter = build_linear_loudnorm_filter(loud, AudioSettings())
        self.assertIn("linear=true", ln_filter)
        self.assertIn("I=-14.0", ln_filter)

        fc = build_render_filter_complex(
            clips,
            mode="9x16",
            fps=30,
            is_hlg_hdr=True,
            ass_path=None,
            loudnorm_filter=ln_filter,
            speed=1.06,
        )
        self.assertIn(HLG_TONEMAP_FILTER, fc)
        self.assertIn("scale=1080:1920", fc)
        self.assertIn("asetnsamples=n=160:p=0,aselect=", fc)
        self.assertIn("atempo=1.0600", fc)
        self.assertIn("linear=true", fc)
        # Exact duration = (30 + 60) / 30 / 1.06 = 2.830189s
        self.assertTrue(fc.endswith("atrim=0:2.830189,asetpts=PTS-STARTPTS[aout]"))

        with self.assertRaises(ValueError):
            build_select_expressions(clips, fps=0)
        with self.assertRaises(ValueError):
            build_render_filter_complex(clips, speed=0.0)
        with self.assertRaises(ValueError):
            build_render_filter_complex(clips, speed=math.nan)

    def test_atempo_chain_and_punch_in_scale_le_one(self) -> None:
        self.assertEqual(_build_atempo_chain(4.0), ["atempo=2.0", "atempo=2.0000"])
        self.assertEqual(_build_atempo_chain(0.25), ["atempo=0.5", "atempo=0.5000"])
        self.assertEqual(_build_atempo_chain(1.06), ["atempo=1.0600"])
        for bad in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                _build_atempo_chain(bad)

        fc = build_render_filter_complex(
            [{"fs": 0, "fe": 120}],
            mode="16x9",
            fps=30,
            punch_in_windows=[(1.0, 2.0)],
            punch_in_scale=1.0,
        )
        self.assertNotIn(",,", fc)

    def test_escape_ffmpeg_filter_path_apostrophe(self) -> None:
        p = Path("/tmp/Cameron's test/captions_16x9.ass")
        esc = escape_ffmpeg_filter_path(p)
        self.assertIn("'\\\\\\''", esc)
        if esc.startswith(("C", "c")) or ":" in p.resolve().as_posix():
            self.assertIn(r"\:", esc)

    def test_fault_16_filter_complex_fallback_and_stderr_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = StudioConfig(work_dir=root / "work", deliverables_dir=root / "deliverables")
            work = cfg.work_dir / "demo"
            work.mkdir(parents=True)
            raw = root / "raw.mp4"
            raw.write_bytes(b"fake")
            (work / "edit_plan_16x9.json").write_text(
                json.dumps({"input": str(raw), "mode": "16x9", "fps": 30, "clips": [{"fs": 0, "fe": 30}]}),
                encoding="utf-8",
            )
            fake_probe = ProbeInfo(1920, 1080, 30.0, "bt709", 1.0, 1.0, 0.0)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs))
                if len(calls) == 1:
                    return subprocess.CompletedProcess(
                        cmd, 1, "", "Unrecognized option '/filter_complex'.\nOption not found\n"
                    )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (
                mock.patch("local_video_studio.ffmpeg_ops._require_tool", return_value="ffmpeg"),
                mock.patch("local_video_studio.ffmpeg_ops.probe_video", return_value=fake_probe),
                mock.patch("local_video_studio.ffmpeg_ops.measure_loudness_lufs", return_value=None),
                mock.patch("local_video_studio.ffmpeg_ops.has_nvenc_encoder", return_value=False),
                mock.patch("local_video_studio.ffmpeg_ops.subprocess.run", side_effect=fake_run),
            ):
                render_from_edit_plan("demo", mode="16x9", burn_captions=False, config=cfg)

            self.assertEqual(len(calls), 2)
            self.assertIn("-filter_complex_script", calls[1][0])
            self.assertTrue(calls[1][1].get("capture_output"))
            self.assertEqual(calls[1][1].get("encoding"), "utf-8")

            # Fallback failure raises RuntimeError with stderr
            def fake_run_fail(cmd, **kwargs):
                if "-/filter_complex" in cmd:
                    return subprocess.CompletedProcess(cmd, 1, "", "Unrecognized option '/filter_complex'.")
                return subprocess.CompletedProcess(cmd, 2, "", "boom fallback stderr")

            with (
                mock.patch("local_video_studio.ffmpeg_ops._require_tool", return_value="ffmpeg"),
                mock.patch("local_video_studio.ffmpeg_ops.probe_video", return_value=fake_probe),
                mock.patch("local_video_studio.ffmpeg_ops.measure_loudness_lufs", return_value=None),
                mock.patch("local_video_studio.ffmpeg_ops.has_nvenc_encoder", return_value=False),
                mock.patch("local_video_studio.ffmpeg_ops.subprocess.run", side_effect=fake_run_fail),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom fallback stderr"):
                    render_from_edit_plan("demo", mode="16x9", burn_captions=False, config=cfg)

    def test_measure_loudness_rejects_nonfinite_and_out_of_range(self) -> None:
        for bad_i in ("-inf", "inf", "nan", "-120.0", "1.5"):
            fake_stderr = json.dumps({
                "input_i": bad_i,
                "input_tp": "-2.0",
                "input_lra": "5.0",
                "input_thresh": "-30.0",
            })
            with (
                mock.patch("local_video_studio.ffmpeg_ops._require_tool", return_value="ffmpeg"),
                mock.patch(
                    "local_video_studio.ffmpeg_ops.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, "", fake_stderr),
                ),
            ):
                self.assertIsNone(measure_loudness_lufs(Path("x.mp4")))

    def test_render_speed_generates_adjusted_ass_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = StudioConfig(work_dir=root / "work", deliverables_dir=root / "deliverables")
            work = cfg.work_dir / "spd"
            work.mkdir(parents=True)
            raw = root / "raw.mp4"
            raw.write_bytes(b"fake")
            clips = [{"fs": 0, "fe": 60, "words": [{"word": "Hi", "start": 0.0, "end": 2.0, "raw_seg": 0}]}]
            (work / "edit_plan_16x9.json").write_text(
                json.dumps({"input": str(raw), "mode": "16x9", "fps": 30, "clips": clips}),
                encoding="utf-8",
            )
            (work / "captions_16x9.ass").write_text(
                build_ass_subtitles(clips, 2.0, "16x9", cfg.theme), encoding="utf-8"
            )
            fake_probe = ProbeInfo(1920, 1080, 30.0, "bt709", 2.0, 2.0, 0.0)
            with (
                mock.patch("local_video_studio.ffmpeg_ops._require_tool", return_value="ffmpeg"),
                mock.patch("local_video_studio.ffmpeg_ops.probe_video", return_value=fake_probe),
                mock.patch("local_video_studio.ffmpeg_ops.measure_loudness_lufs", return_value=None),
                mock.patch("local_video_studio.ffmpeg_ops.has_nvenc_encoder", return_value=False),
                mock.patch(
                    "local_video_studio.ffmpeg_ops.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, "", ""),
                ),
            ):
                render_from_edit_plan("spd", mode="16x9", speed=2.0, config=cfg)

            spd_ass = work / "captions_16x9_speed.ass"
            self.assertTrue(spd_ass.is_file())
            self.assertIn("0:00:01.00", spd_ass.read_text(encoding="utf-8"))
            fc_text = (work / "filter_complex_16x9.txt").read_text(encoding="utf-8")
            self.assertIn("captions_16x9_speed.ass", fc_text)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
    def test_live_ffmpeg_apostrophe_ass_and_silent_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Cameron's test"
            root.mkdir(parents=True)
            src = root / "silent.mp4"
            ass = root / "captions_16x9.ass"
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=duration=2:size=320x180:rate=30",
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-shortest",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", str(src),
            ], check=True)
            self.assertIsNone(measure_loudness_lufs(src))
            ass.write_text(
                build_ass_subtitles(
                    [{"words": [{"word": "Test", "start": 0.0, "end": 1.0, "raw_seg": 0}]}],
                    2.0, "16x9", BrandTheme(),
                ),
                encoding="utf-8",
            )
            esc = escape_ffmpeg_filter_path(ass)
            proc = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                 "-vf", f"ass='{esc}'", "-f", "null", "-"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_punch_in_windows_and_108_zoom_filter(self) -> None:
        windows = parse_punch_in_windows("12.5-16.0, 40.0-44.2")
        self.assertEqual(windows, [(12.5, 16.0), (40.0, 44.2)])
        fc = build_render_filter_complex(
            [{"fs": 0, "fe": 300}],
            mode="16x9",
            fps=30,
            punch_in_windows=windows,
            punch_in_scale=1.08,
        )
        self.assertIn("scale=2074:1166,crop=1920:1080", fc)
        self.assertIn("between(t,12.500,16.000)", fc)
        self.assertIn("between(t,40.000,44.200)", fc)

    def test_render_cover_html_applies_theme_and_escapes_text(self) -> None:
        theme = BrandTheme(accent_glow="#10B981", text_primary="#FAFAFA")
        markup, vw, vh = render_cover_html(
            fmt="16x9",
            kicker="DEMO & TEST",
            line1="LINE <1>",
            line2="ACCENT",
            cutout_uri="data:image/png;base64,AAA",
            theme=theme,
            fonts_dir=Path("/nonexistent/fonts"),
        )
        self.assertEqual((vw, vh), (1920, 1080))
        self.assertIn("#10B981", markup)
        self.assertIn("DEMO &amp; TEST", markup)
        self.assertIn("LINE &lt;1&gt;", markup)

        _, vw9, vh9 = render_cover_html(
            fmt="9x16",
            kicker="SHORT",
            line1="TOP",
            line2="BOTTOM",
            cutout_uri="data:image/png;base64,AAA",
            theme=theme,
            fonts_dir=Path("/nonexistent/fonts"),
        )
        self.assertEqual((vw9, vh9), (1080, 1920))


if __name__ == "__main__":
    unittest.main()
