"""Dual-mask cutout (birefnet-portrait + u2net_human_seg) and headless Chromium cover renderer."""

from __future__ import annotations

import base64
import html as html_lib
import io
import os
import sys
from pathlib import Path

from local_video_studio.config import (
    BrandTheme,
    StudioConfig,
    detect_chrome_executable,
    hex_to_rgb_tuple,
)


def _register_windows_nvidia_dlls() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not venv_site.is_dir():
        return
    for root, _, files in os.walk(venv_site):
        if any(f.lower().endswith(".dll") for f in files):
            os.add_dll_directory(root)
            os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")


def _font_face_css(font_family: str, font_path: Path, weight: str = "400") -> str:
    if not font_path.is_file():
        return ""
    b64 = base64.b64encode(font_path.read_bytes()).decode("ascii")
    return (
        f"@font-face {{ font-family:'{font_family}'; "
        f"src:url('data:font/ttf;base64,{b64}') format('truetype'); font-weight:{weight}; }}"
    )


def _img_b64_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_cover_html(
    *,
    fmt: str,
    kicker: str,
    line1: str,
    line2: str,
    cutout_uri: str,
    theme: BrandTheme,
    fonts_dir: Path,
    bg_path: Path | None = None,
    prop_snippet: str = "",
) -> tuple[str, int, int]:
    """Generate deterministic HTML/CSS markup for a 16:9 or 9:16 cover."""
    r_deep, g_deep, b_deep = hex_to_rgb_tuple(theme.bg_deep)
    r_dark, g_dark, b_dark = hex_to_rgb_tuple(theme.bg_dark)
    r_acc, g_acc, b_acc = hex_to_rgb_tuple(theme.accent_primary)
    r_glow, g_glow, b_glow = hex_to_rgb_tuple(theme.accent_glow)
    r_txt, g_txt, b_txt = hex_to_rgb_tuple(theme.text_primary)

    if bg_path is not None and bg_path.is_file():
        bg_uri = _img_b64_uri(bg_path)
        bg_css_16x9 = (
            f"background: linear-gradient(90deg, rgba({r_deep},{g_deep},{b_deep},0.82) 0%, "
            f"rgba({r_deep},{g_deep},{b_deep},0.44) 52%, rgba({r_deep},{g_deep},{b_deep},0.18) 100%), "
            f"url('{bg_uri}') center/cover no-repeat;"
        )
        bg_css_9x16 = (
            f"background: linear-gradient(180deg, rgba({r_deep},{g_deep},{b_deep},0.80) 0%, "
            f"rgba({r_deep},{g_deep},{b_deep},0.36) 48%, rgba({r_deep},{g_deep},{b_deep},0.18) 100%), "
            f"url('{bg_uri}') center/cover no-repeat;"
        )
    else:
        bg_css_16x9 = (
            f"background: radial-gradient(ellipse 58% 68% at 78% 58%, rgba({r_acc},{g_acc},{b_acc},0.34), transparent 68%), "
            f"radial-gradient(ellipse 55% 55% at 20% 22%, rgba({r_glow},{g_glow},{b_glow},0.20), transparent 65%), "
            f"linear-gradient(rgba({r_txt},{g_txt},{b_txt},0.035) 1px, transparent 1px), "
            f"linear-gradient(90deg, rgba({r_txt},{g_txt},{b_txt},0.035) 1px, transparent 1px), {theme.bg_dark}; "
            "background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px, 100% 100%;"
        )
        bg_css_9x16 = (
            f"background: radial-gradient(ellipse 75% 50% at 50% 62%, rgba({r_acc},{g_acc},{b_acc},0.34), transparent 68%), "
            f"radial-gradient(ellipse 65% 45% at 50% 18%, rgba({r_glow},{g_glow},{b_glow},0.18), transparent 65%), "
            f"linear-gradient(rgba({r_txt},{g_txt},{b_txt},0.035) 1px, transparent 1px), "
            f"linear-gradient(90deg, rgba({r_txt},{g_txt},{b_txt},0.035) 1px, transparent 1px), {theme.bg_dark}; "
            "background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px, 100% 100%;"
        )

    cover_face = _font_face_css(theme.cover_font, fonts_dir / theme.cover_font_file)
    body_face = _font_face_css(theme.body_font, fonts_dir / theme.body_font_file, weight="400 800")

    esc_kicker = html_lib.escape(kicker)
    esc_line1 = html_lib.escape(line1)
    esc_line2 = html_lib.escape(line2)

    if fmt == "16x9":
        vw, vh = 1920, 1080
        markup = f"""<!doctype html><html><head><meta charset="utf-8"><style>
        {cover_face}
        {body_face}
        * {{ box-sizing:border-box; margin:0; padding:0; }}
        body {{
          width:1920px; height:1080px; overflow:hidden; position:relative;
          font-family:'{theme.body_font}',system-ui,sans-serif;
          {bg_css_16x9}
        }}
        .left {{ position:absolute; left:86px; top:76px; width:1040px; z-index:4; }}
        .pill {{
          display:inline-block; font-family:'{theme.mono_font}','Consolas',monospace;
          font-size:26px; font-weight:700; letter-spacing:0.14em;
          color:{theme.accent_light}; background:rgba({r_dark},{g_dark},{b_dark},0.92);
          border:2.5px solid {theme.accent_glow}; border-radius:999px; padding:10px 28px; margin-bottom:24px;
        }}
        .title {{
          font-family:'{theme.cover_font}',Impact,sans-serif; font-size:196px; line-height:0.93;
          color:{theme.text_primary}; text-shadow:0 12px 32px rgba(0,0,0,0.88);
          -webkit-text-stroke:4px {theme.bg_deep};
        }}
        .title .accent {{ color:{theme.accent_glow}; }}
        .hero-wrap {{
          position:absolute; right:-10px; bottom:0; height:1030px; z-index:5;
          filter:drop-shadow(-18px 10px 28px rgba(0,0,0,0.78));
        }}
        .hero-wrap img {{ height:100%; width:auto; display:block; }}
        </style></head><body>
          <div class="left">
            <div class="pill">{esc_kicker}</div>
            <div class="title">{esc_line1}<br><span class="accent">{esc_line2}</span></div>
            {prop_snippet}
          </div>
          <div class="hero-wrap"><img src="{cutout_uri}" alt="subject"></div>
        </body></html>"""
    else:
        vw, vh = 1080, 1920
        markup = f"""<!doctype html><html><head><meta charset="utf-8"><style>
        {cover_face}
        {body_face}
        * {{ box-sizing:border-box; margin:0; padding:0; }}
        body {{
          width:1080px; height:1920px; overflow:hidden; position:relative; text-align:center;
          font-family:'{theme.body_font}',system-ui,sans-serif;
          {bg_css_9x16}
        }}
        .top {{ position:absolute; top:140px; left:40px; right:40px; z-index:4; }}
        .pill {{
          display:inline-block; font-family:'{theme.mono_font}','Consolas',monospace;
          font-size:28px; font-weight:700; letter-spacing:0.12em;
          color:{theme.accent_light}; background:rgba({r_dark},{g_dark},{b_dark},0.92);
          border:2.5px solid {theme.accent_glow}; border-radius:999px; padding:12px 32px; margin-bottom:24px;
        }}
        .title {{
          font-family:'{theme.cover_font}',Impact,sans-serif; font-size:152px; line-height:0.95;
          color:{theme.text_primary}; text-shadow:0 12px 32px rgba(0,0,0,0.88);
          -webkit-text-stroke:4px {theme.bg_deep};
        }}
        .title .accent {{ color:{theme.accent_glow}; font-size:184px; }}
        .hero-wrap {{
          position:absolute; left:0; right:0; bottom:0; height:1200px; z-index:5;
          display:flex; justify-content:center;
          filter:drop-shadow(0 -10px 28px rgba(0,0,0,0.78));
        }}
        .hero-wrap img {{ height:100%; width:auto; display:block; }}
        </style></head><body>
          <div class="top">
            <div class="pill">{esc_kicker}</div>
            <div class="title">{esc_line1}<br><span class="accent">{esc_line2}</span></div>
            {prop_snippet}
          </div>
          <div class="hero-wrap"><img src="{cutout_uri}" alt="subject"></div>
        </body></html>"""

    return markup, vw, vh


def build_dual_mask_cutout_uri(hero_path: Path, *, feather_left: bool = True) -> str:
    """Create a shoulder-preserving portrait cutout using birefnet-portrait + u2net_human_seg."""
    _register_windows_nvidia_dlls()
    try:
        import cv2
        import numpy as np
        from PIL import Image
        from rembg import new_session, remove
    except ImportError as exc:
        raise RuntimeError(
            "Cover cutout requires optional extras. Install with: pip install 'local-video-studio[covers]'"
        ) from exc

    hero_pil = Image.open(hero_path).convert("RGB")
    w, h = hero_pil.size
    hero_np = np.array(hero_pil, dtype=np.float32) / 255.0
    # Slight gamma lift improves dark-clothing segmentation around shoulders
    lifted = Image.fromarray(np.clip((hero_np ** 0.70) * 255.0, 0, 255).astype(np.uint8))

    m_biref = np.array(remove(lifted, session=new_session("birefnet-portrait"), only_mask=True), dtype=np.uint8)
    m_human = np.array(remove(lifted, session=new_session("u2net_human_seg"), only_mask=True), dtype=np.uint8)

    y_split = int(h * 0.58)
    mask = m_biref.copy()
    mask[y_split:, :] = np.maximum(m_biref[y_split:, :], m_human[y_split:, :])
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    if feather_left and w > 90:
        fade_w = 90
        ramp = np.linspace(0.0, 1.0, fade_w, dtype=np.float32) ** 1.3
        mask_f = mask.astype(np.float32)
        mask_f[y_split:, :fade_w] *= ramp[None, :]
        mask = np.clip(mask_f, 0, 255).astype(np.uint8)

    rgba = hero_pil.convert("RGBA")
    rgba.putalpha(Image.fromarray(mask))
    ys, _ = np.where(mask > 20)
    if len(ys) > 0:
        y0 = max(0, int(ys.min()) - 8)
        rgba = rgba.crop((0, y0, w, h))

    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_cover(
    *,
    hero_path: Path,
    slug: str,
    fmt: str,
    kicker: str,
    line1: str,
    line2: str,
    bg_path: Path | None = None,
    prop_html_path: Path | None = None,
    skip_cutout: bool = False,
    config: StudioConfig,
) -> list[Path]:
    """Render a 16:9 or 9:16 cover JPEG (+ automatic TikTok 3:4 crop for 9:16)."""
    try:
        from PIL import Image
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Cover rendering requires optional extras. Install with: pip install 'local-video-studio[covers]'"
        ) from exc

    out_dir = config.deliverables_dir / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}_Cover_{fmt}.jpg"

    cutout_uri = (
        _img_b64_uri(hero_path)
        if skip_cutout
        else build_dual_mask_cutout_uri(hero_path, feather_left=(fmt == "16x9"))
    )
    prop_snippet = (
        prop_html_path.read_text(encoding="utf-8")
        if prop_html_path is not None and prop_html_path.is_file()
        else ""
    )

    markup, vw, vh = render_cover_html(
        fmt=fmt,
        kicker=kicker,
        line1=line1,
        line2=line2,
        cutout_uri=cutout_uri,
        theme=config.theme,
        fonts_dir=config.fonts_dir,
        bg_path=bg_path,
        prop_snippet=prop_snippet,
    )

    chrome_exe = detect_chrome_executable(config.chrome_path)
    launch_kwargs = {"headless": True}
    if chrome_exe:
        launch_kwargs["executable_path"] = chrome_exe

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": vw, "height": vh})
        page.set_content(markup, wait_until="load")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(out_path), type="jpeg", quality=94)
        browser.close()

    outputs = [out_path]
    if fmt == "9x16":
        # Export 3:4 (1080x1440) TikTok profile cover so TikTok Studio never slices off the headline
        tt_path = out_dir / f"{slug}_Cover_TikTok_3x4.jpg"
        Image.open(out_path).crop((0, 95, 1080, 1535)).save(tt_path, quality=94)
        outputs.append(tt_path)

    return outputs
