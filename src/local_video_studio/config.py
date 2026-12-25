"""Studio configuration, brand palette theming, and ASS color utilities."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import site
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_slug(slug: str) -> str:
    """Validate a project slug to prevent path traversal or invalid directory names."""
    if not isinstance(slug, str) or not _SLUG_RE.match(slug):
        raise ValueError(
            f"Invalid project slug {slug!r}. Must match {_SLUG_RE.pattern} "
            "(1-64 chars, alphanumeric start, letters/digits/_/- only)."
        )
    return slug


def resolve_slug_dir(base_dir: Path, slug: str) -> Path:
    """Validate `slug` and resolve `base_dir / slug`, asserting strict containment."""
    safe_slug = validate_slug(slug)
    base_resolved = base_dir.resolve()
    target = (base_resolved / safe_slug).resolve()
    if target == base_resolved or not target.is_relative_to(base_resolved):
        raise ValueError(f"Slug {slug!r} escapes base directory {base_resolved}.")
    return target


def register_windows_nvidia_dlls() -> None:
    """Ensure pip-installed NVIDIA CUDA DLLs are discoverable on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = []
    try:
        candidates.extend(Path(p) for p in site.getsitepackages())
    except (AttributeError, OSError):
        pass
    purelib = sysconfig.get_path("purelib")
    if purelib:
        candidates.append(Path(purelib))
    seen: set[Path] = set()
    for site_dir in candidates:
        nvidia_dir = (site_dir / "nvidia").resolve()
        if nvidia_dir in seen or not nvidia_dir.is_dir():
            continue
        seen.add(nvidia_dir)
        for root, _, files in os.walk(nvidia_dir):
            if any(f.lower().endswith(".dll") for f in files):
                os.add_dll_directory(root)
                os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def normalize_hex(color: str, fallback: str = "#FFFFFF") -> str:
    """Validate and normalize a 6-digit hex color string to `#RRGGBB`."""
    m = _HEX_COLOR_RE.match(color.strip())
    if not m:
        return fallback
    return f"#{m.group(1).upper()}"


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert `#RRGGBB` + alpha (0x00 opaque .. 0xFF transparent) to ASS `&HAABBGGRR`."""
    norm = normalize_hex(hex_color).lstrip("#")
    rr, gg, bb = norm[0:2], norm[2:4], norm[4:6]
    aa = max(0, min(255, int(alpha)))
    return f"&H{aa:02X}{bb}{gg}{rr}"


def hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    """Convert `#RRGGBB` to `(r, g, b)` integers."""
    norm = normalize_hex(hex_color).lstrip("#")
    return int(norm[0:2], 16), int(norm[2:4], 16), int(norm[4:6], 16)


@dataclass
class BrandTheme:
    """Visual palette, typography, and caption/cover styling."""

    name: str = "Cobalt Studio"
    bg_dark: str = "#121318"
    bg_deep: str = "#0C0D12"
    text_primary: str = "#F4F2EC"
    accent_primary: str = "#1D4ED8"
    accent_glow: str = "#3B82F6"
    accent_light: str = "#93C5FD"
    muted: str = "#9CA3AF"

    cover_font: str = "Anton"
    body_font: str = "Inter"
    mono_font: str = "Cascadia Code"
    caption_font: str = "Barlow Condensed ExtraBold"

    cover_font_file: str = "Anton-Regular.ttf"
    body_font_file: str = "Inter-Variable.ttf"


@dataclass
class AudioSettings:
    """Loudness & audio policy (zero voice-altering DSP)."""

    target_lufs: float = -14.0
    trigger_below_lufs: float = -17.0
    true_peak_db: float = -1.5
    aac_bitrate: str = "320k"


@dataclass
class EditSettings:
    """Timing & silence-cutting defaults."""

    fps: int = 30
    max_gap_16x9: float = 1.35
    max_gap_9x16: float = 0.45
    min_tail_pad: float = 0.28
    max_tail_pad: float = 0.55
    min_head_lead: float = 0.12
    max_head_lead: float = 0.22
    first_clip_lead: float = 0.06
    rms_window_ms: int = 20
    punch_in_scale: float = 1.08
    filler_words: list[str] = field(
        default_factory=lambda: [
            "um", "uh", "uhm", "erm", "hmm", "you know", "kind of", "sort of", "basically",
        ]
    )


@dataclass
class StudioConfig:
    """Top-level configuration loaded from `studio.json` or environment variables."""

    work_dir: Path = field(default_factory=lambda: Path("./work"))
    deliverables_dir: Path = field(default_factory=lambda: Path("./deliverables"))
    fonts_dir: Path = field(default_factory=lambda: Path("./assets/fonts"))
    chrome_path: str = ""
    whisper_model: str = "medium"
    whisper_device: str = "auto"  # auto | cuda | cpu
    language: str = "en"
    vocabulary_replacements: dict[str, str] = field(
        default_factory=lambda: {
            r"anti-?gravity": "Antigravity",
        }
    )
    two_word_merges: dict[str, str] = field(
        default_factory=lambda: {
            "chat gpt": "ChatGPT",
        }
    )
    theme: BrandTheme = field(default_factory=BrandTheme)
    audio: AudioSettings = field(default_factory=AudioSettings)
    edit: EditSettings = field(default_factory=EditSettings)

    @classmethod
    def load(cls, config_path: Path | None = None, search_dir: Path | None = None) -> "StudioConfig":
        """Load studio configuration from explicit path or auto-discovered `studio.json`."""
        cfg = cls()
        candidate = config_path
        if candidate is not None:
            if not candidate.is_file():
                raise FileNotFoundError(f"Config file not found: {candidate}")
        else:
            base = search_dir or Path.cwd()
            default_cfg = base / "studio.json"
            if default_cfg.is_file():
                candidate = default_cfg

        if candidate is not None:
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Failed to read config {candidate}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Config file {candidate} must contain a JSON object.")
            cfg.apply_dict(raw, base_dir=candidate.parent)

        # Environment overrides (useful in CI or multi-machine setups)
        if os.environ.get("VIDEO_STUDIO_WORK_DIR"):
            cfg.work_dir = Path(os.environ["VIDEO_STUDIO_WORK_DIR"]).expanduser()
        if os.environ.get("VIDEO_STUDIO_DELIVERABLES_DIR"):
            cfg.deliverables_dir = Path(os.environ["VIDEO_STUDIO_DELIVERABLES_DIR"]).expanduser()
        if os.environ.get("VIDEO_STUDIO_FONTS_DIR"):
            cfg.fonts_dir = Path(os.environ["VIDEO_STUDIO_FONTS_DIR"]).expanduser()
        if os.environ.get("VIDEO_STUDIO_CHROME_PATH"):
            cfg.chrome_path = os.environ["VIDEO_STUDIO_CHROME_PATH"]
        return cfg

    def apply_dict(self, data: dict[str, Any], *, base_dir: Path | None = None) -> None:
        """Apply parsed JSON dictionary values onto this configuration."""
        def _resolve_path(val: str) -> Path:
            p = Path(val).expanduser()
            if not p.is_absolute() and base_dir is not None:
                return (base_dir / p).resolve()
            return p

        if isinstance(data.get("work_dir"), str):
            self.work_dir = _resolve_path(data["work_dir"])
        if isinstance(data.get("deliverables_dir"), str):
            self.deliverables_dir = _resolve_path(data["deliverables_dir"])
        if isinstance(data.get("fonts_dir"), str):
            self.fonts_dir = _resolve_path(data["fonts_dir"])
        if isinstance(data.get("chrome_path"), str):
            self.chrome_path = data["chrome_path"].strip()
        if isinstance(data.get("whisper_model"), str):
            self.whisper_model = data["whisper_model"].strip()
        if isinstance(data.get("whisper_device"), str):
            self.whisper_device = data["whisper_device"].strip().lower()
        if isinstance(data.get("language"), str):
            self.language = data["language"].strip()
        if isinstance(data.get("vocabulary_replacements"), dict):
            self.vocabulary_replacements = {
                str(k): str(v) for k, v in data["vocabulary_replacements"].items()
            }
        if isinstance(data.get("two_word_merges"), dict):
            self.two_word_merges = {
                str(k).lower(): str(v) for k, v in data["two_word_merges"].items()
            }

        theme_raw = data.get("theme")
        if isinstance(theme_raw, dict):
            color_keys = {
                "bg_dark", "bg_deep", "text_primary", "accent_primary",
                "accent_glow", "accent_light", "muted",
            }
            for key in (
                "name", "bg_dark", "bg_deep", "text_primary", "accent_primary",
                "accent_glow", "accent_light", "muted", "cover_font", "body_font",
                "mono_font", "caption_font", "cover_font_file", "body_font_file",
            ):
                if isinstance(theme_raw.get(key), str):
                    val = theme_raw[key].strip()
                    if key in color_keys:
                        val = normalize_hex(val, fallback=getattr(self.theme, key))
                    setattr(self.theme, key, val)

        audio_raw = data.get("audio")
        if isinstance(audio_raw, dict):
            for key in ("target_lufs", "trigger_below_lufs", "true_peak_db"):
                if key in audio_raw:
                    val = audio_raw[key]
                    if not _is_finite_number(val):
                        raise ValueError(f"Config audio.{key} must be a finite number (got {val!r}).")
                    setattr(self.audio, key, float(val))
            if isinstance(audio_raw.get("aac_bitrate"), str):
                self.audio.aac_bitrate = audio_raw["aac_bitrate"].strip()

        edit_raw = data.get("edit")
        if isinstance(edit_raw, dict):
            for key in ("fps", "rms_window_ms"):
                if key in edit_raw:
                    val = edit_raw[key]
                    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                        raise ValueError(f"Config edit.{key} must be a positive integer (got {val!r}).")
                    setattr(self.edit, key, val)
            for key in (
                "max_gap_16x9", "max_gap_9x16", "min_tail_pad", "max_tail_pad",
                "min_head_lead", "max_head_lead", "first_clip_lead", "punch_in_scale",
            ):
                if key in edit_raw:
                    val = edit_raw[key]
                    if not _is_finite_number(val):
                        raise ValueError(f"Config edit.{key} must be a finite number (got {val!r}).")
                    setattr(self.edit, key, float(val))
            if isinstance(edit_raw.get("filler_words"), list):
                self.edit.filler_words = [
                    str(w).strip().lower() for w in edit_raw["filler_words"] if str(w).strip()
                ]

    def to_template_dict(self) -> dict[str, Any]:
        """Serialize a clean starter `studio.json` template."""
        return {
            "work_dir": "./work",
            "deliverables_dir": "./deliverables",
            "fonts_dir": "./assets/fonts",
            "chrome_path": "",
            "whisper_model": self.whisper_model,
            "whisper_device": self.whisper_device,
            "language": self.language,
            "vocabulary_replacements": dict(self.vocabulary_replacements),
            "two_word_merges": dict(self.two_word_merges),
            "theme": {
                "name": self.theme.name,
                "bg_dark": self.theme.bg_dark,
                "bg_deep": self.theme.bg_deep,
                "text_primary": self.theme.text_primary,
                "accent_primary": self.theme.accent_primary,
                "accent_glow": self.theme.accent_glow,
                "accent_light": self.theme.accent_light,
                "muted": self.theme.muted,
                "cover_font": self.theme.cover_font,
                "body_font": self.theme.body_font,
                "mono_font": self.theme.mono_font,
                "caption_font": self.theme.caption_font,
                "cover_font_file": self.theme.cover_font_file,
                "body_font_file": self.theme.body_font_file,
            },
            "audio": {
                "target_lufs": self.audio.target_lufs,
                "trigger_below_lufs": self.audio.trigger_below_lufs,
                "true_peak_db": self.audio.true_peak_db,
                "aac_bitrate": self.audio.aac_bitrate,
            },
            "edit": {
                "fps": self.edit.fps,
                "max_gap_16x9": self.edit.max_gap_16x9,
                "max_gap_9x16": self.edit.max_gap_9x16,
                "min_tail_pad": self.edit.min_tail_pad,
                "max_tail_pad": self.edit.max_tail_pad,
                "min_head_lead": self.edit.min_head_lead,
                "max_head_lead": self.edit.max_head_lead,
                "first_clip_lead": self.edit.first_clip_lead,
                "rms_window_ms": self.edit.rms_window_ms,
                "punch_in_scale": self.edit.punch_in_scale,
                "filler_words": list(self.edit.filler_words),
            },
        }


def detect_chrome_executable(explicit: str = "") -> str | None:
    """Locate a local Chrome/Chromium/Edge binary, or return None to use Playwright's bundled Chromium."""
    if explicit and Path(explicit).is_file():
        return explicit

    candidates = [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None
