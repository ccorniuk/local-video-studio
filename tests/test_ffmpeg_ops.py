"""Unit tests for FFmpeg expression builders, HDR tonemap injection, LUFS filters, and cover HTML."""

from __future__ import annotations

import unittest
from pathlib import Path

from local_video_studio.config import AudioSettings, BrandTheme
from local_video_studio.cover import render_cover_html
from local_video_studio.ffmpeg_ops import (
    HLG_TONEMAP_FILTER,
    LoudnessInfo,
    build_balanced_sum_expr,
    build_linear_loudnorm_filter,
    build_render_filter_complex,
    build_select_expressions,
    parse_punch_in_windows,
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
        self.assertIn("atempo=1.0600", fc)
        self.assertIn("linear=true", fc)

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
