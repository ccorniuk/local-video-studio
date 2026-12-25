"""FFmpeg/FFprobe operations: balanced binary-tree cuts, HLG HDR tone-mapping, LUFS leveling, render, and QC."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_video_studio.config import AudioSettings, StudioConfig, resolve_slug_dir
from local_video_studio.edit_plan import adjust_ass_speed, load_edit_plan

HLG_TONEMAP_FILTER = (
    "zscale=t=linear:npl=100,format=gbrpf32le,"
    "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)

_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")


@dataclass
class ProbeInfo:
    """Structured video/audio metadata from ffprobe."""

    width: int
    height: int
    fps: float
    color_transfer: str
    video_duration: float
    audio_duration: float
    av_sync_ms: float

    @property
    def is_hlg_hdr(self) -> bool:
        return self.color_transfer.lower() in ("arib-std-b67", "smpte2084")


@dataclass
class LoudnessInfo:
    """Integrated loudness measurements from FFmpeg loudnorm pass 1."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float


@dataclass
class QCResult:
    """Automated technical quality-control report."""

    video_path: Path
    probe: ProbeInfo
    freeze_segments: list[tuple[float, float]] = field(default_factory=list)
    loudness: LoudnessInfo | None = None
    contact_sheet: Path | None = None
    passed: bool = True
    issues: list[str] = field(default_factory=list)


def build_balanced_sum_expr(terms: list[str]) -> str:
    """Combine FFmpeg boolean terms into a balanced binary tree `(a+b)+(c+d)`.

    Flat left-associative sums `a+b+c+...` can exceed FFmpeg's expression recursion depth
    on long videos with 100+ jump cuts. A balanced binary tree keeps depth O(log N).
    """
    if not terms:
        return "0"
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    left = build_balanced_sum_expr(terms[:mid])
    right = build_balanced_sum_expr(terms[mid:])
    return f"({left}+{right})"


def build_select_expressions(clips: list[dict[str, Any]], fps: int = 30) -> tuple[str, str]:
    """Build exact integer half-open video `select` and audio `aselect` expressions."""
    if fps <= 0:
        raise ValueError(f"fps must be > 0 (got {fps}).")
    v_terms = [f"gte(n,{int(c['fs'])})*lt(n,{int(c['fe'])})" for c in clips]
    a_terms = [f"gte(t,{int(c['fs'])}/{fps})*lt(t,{int(c['fe'])}/{fps})" for c in clips]
    return build_balanced_sum_expr(v_terms), build_balanced_sum_expr(a_terms)


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for FFmpeg `ass='...'` filter syntax (Windows & POSIX safe)."""
    posix = path.resolve().as_posix()
    posix = posix.replace("\\", r"\\").replace(":", r"\:").replace("'", r"'\\\''")
    return posix


def _build_atempo_chain(speed: float) -> list[str]:
    """Build a chain of FFmpeg `atempo` filters supporting arbitrary positive speed multipliers."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"Speed must be a finite positive number (got {speed!r}).")
    filters: list[str] = []
    remaining = speed
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-6 or not filters:
        filters.append(f"atempo={remaining:.4f}")
    return filters


def build_linear_loudnorm_filter(loudness: LoudnessInfo, audio: AudioSettings) -> str:
    """Build a zero-DSP linear volume boost filter (`loudnorm=linear=true`)."""
    return (
        f"loudnorm=I={audio.target_lufs:.1f}:TP={audio.true_peak_db:.1f}:LRA=11:"
        f"measured_I={loudness.input_i:.2f}:measured_TP={loudness.input_tp:.2f}:"
        f"measured_LRA={loudness.input_lra:.2f}:measured_thresh={loudness.input_thresh:.2f}:"
        "linear=true"
    )


def _require_tool(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"Required tool '{name}' was not found on PATH. Please install FFmpeg.")
    return exe


def _parse_frac_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_video(video_path: Path) -> ProbeInfo:
    """Inspect video and audio stream metadata using ffprobe."""
    ffprobe = _require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True
    )
    payload = json.loads(proc.stdout)

    fmt_dur = float(payload.get("format", {}).get("duration") or 0.0)
    v_stream = next((s for s in payload.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in payload.get("streams", []) if s.get("codec_type") == "audio"), {})

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    fps = _parse_frac_fps(str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/0"))
    color_transfer = str(v_stream.get("color_transfer") or "")

    v_dur = float(v_stream.get("duration") or fmt_dur)
    a_dur = float(a_stream.get("duration") or fmt_dur) if a_stream else v_dur
    av_sync_ms = abs(v_dur - a_dur) * 1000.0

    return ProbeInfo(
        width=width,
        height=height,
        fps=round(fps, 3),
        color_transfer=color_transfer,
        video_duration=round(v_dur, 4),
        audio_duration=round(a_dur, 4),
        av_sync_ms=round(av_sync_ms, 1),
    )


def measure_loudness_lufs(media_path: Path, audio: AudioSettings | None = None) -> LoudnessInfo | None:
    """Measure integrated loudness (LUFS) via FFmpeg loudnorm analysis pass."""
    ffmpeg = _require_tool("ffmpeg")
    cfg_a = audio or AudioSettings()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i", str(media_path),
        "-vn",
        "-af", f"loudnorm=I={cfg_a.target_lufs:.1f}:TP={cfg_a.true_peak_db:.1f}:LRA=11:print_format=json",
        "-f", "null",
        "-",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    stderr = proc.stderr or ""
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(stderr[start : end + 1])
        input_i = float(data["input_i"])
        input_tp = float(data["input_tp"])
        input_lra = float(data["input_lra"])
        input_thresh = float(data["input_thresh"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    if not all(math.isfinite(v) for v in (input_i, input_tp, input_lra, input_thresh)):
        return None
    if not (-99.0 <= input_i <= 0.0):
        return None
    return LoudnessInfo(
        input_i=input_i,
        input_tp=input_tp,
        input_lra=input_lra,
        input_thresh=input_thresh,
    )


def detect_freeze_frames(video_path: Path, *, noise_db: str = "-60dB", min_duration: float = 1.0) -> list[tuple[float, float]]:
    """Run FFmpeg `freezedetect` to catch static freeze segments that trigger Shorts suppression."""
    ffmpeg = _require_tool("ffmpeg")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i", str(video_path),
        "-vf", f"freezedetect=n={noise_db}:d={min_duration}",
        "-f", "null",
        "-",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    stderr = proc.stderr or ""
    starts = [float(m.group(1)) for m in _FREEZE_START_RE.finditer(stderr)]
    durs = [float(m.group(1)) for m in _FREEZE_DUR_RE.finditer(stderr)]
    segments: list[tuple[float, float]] = []
    for idx, st in enumerate(starts):
        dur = durs[idx] if idx < len(durs) else min_duration
        segments.append((round(st, 2), round(dur, 2)))
    return segments


def has_nvenc_encoder() -> bool:
    """Return True if FFmpeg lists `h264_nvenc`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return "h264_nvenc" in (proc.stdout or "")


def generate_contact_sheet(video_path: Path, out_image: Path, *, cols: int = 5, rows: int = 4) -> Path:
    """Render a cols x rows visual QC contact sheet JPEG from evenly sampled frames."""
    ffmpeg = _require_tool("ffmpeg")
    probe = probe_video(video_path)
    total_frames = max(1, int(probe.video_duration * max(1.0, probe.fps)))
    tile_count = cols * rows
    step = max(1, total_frames // tile_count)

    out_image.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"select='not(mod(n,{step}))',scale=384:-1,tile={cols}x{rows}",
        "-frames:v", "1",
        "-q:v", "3",
        str(out_image),
    ]
    subprocess.run(cmd, check=True)
    return out_image


def parse_punch_in_windows(spec: str) -> list[tuple[float, float]]:
    """Parse comma-separated `start-end` punch-in beat windows (e.g. '12.5-16.0,40.0-44.2')."""
    windows: list[tuple[float, float]] = []
    for part in spec.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        if "-" not in cleaned:
            raise ValueError(f"Invalid punch-in window '{cleaned}' (expected 'start-end', e.g. '12.5-16.0').")
        a_str, b_str = cleaned.split("-", 1)
        start_s, end_s = float(a_str.strip()), float(b_str.strip())
        if end_s <= start_s or start_s < 0:
            raise ValueError(f"Invalid punch-in window '{cleaned}': end must be greater than start >= 0.")
        windows.append((start_s, end_s))
    return windows


def build_punch_in_filter(
    windows: list[tuple[float, float]],
    *,
    width: int,
    height: int,
    scale: float = 1.08,
) -> str:
    """Build deterministic FFmpeg 108% center crop-zoom filter expression for emphasis beats."""
    if not windows or scale <= 1.0:
        return ""
    cond_terms = [f"between(t,{s:.3f},{e:.3f})" for s, e in windows]
    cond = build_balanced_sum_expr(cond_terms)
    zoom_w = int(round(width * scale))
    zoom_h = int(round(height * scale))
    # Crop-zoomed branch overlaid conditionally only during active emphasis windows
    return (
        f"split[vbase][vzoom_in];"
        f"[vzoom_in]scale={zoom_w}:{zoom_h},crop={width}:{height}[vzoom];"
        f"[vbase][vzoom]overlay=0:0:enable='{cond}'"
    )


def build_render_filter_complex(
    clips: list[dict[str, Any]],
    *,
    mode: str = "16x9",
    fps: int = 30,
    is_hlg_hdr: bool = False,
    ass_path: Path | None = None,
    loudnorm_filter: str | None = None,
    speed: float = 1.0,
    punch_in_windows: list[tuple[float, float]] | None = None,
    punch_in_scale: float = 1.08,
) -> str:
    """Construct the complete deterministic FFmpeg filter_complex graph."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"Speed must be a finite positive number (got {speed!r}).")
    v_sel, a_sel = build_select_expressions(clips, fps=fps)
    target_w, target_h = (1920, 1080) if mode == "16x9" else (1080, 1920)
    exact_dur = (sum(int(c["fe"]) - int(c["fs"]) for c in clips) / float(fps)) / float(speed)

    v_pre = [
        f"fps={fps}",
        f"select='{v_sel}'",
        "setpts=N/FRAME_RATE/TB",
    ]
    if is_hlg_hdr:
        v_pre.append(HLG_TONEMAP_FILTER)

    # Full-frame cover scale + center crop (keeps camera 100% live, zero sidebars)
    v_pre.append(
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
        f"crop={target_w}:{target_h}"
    )
    if abs(speed - 1.0) > 1e-6:
        v_pre.append(f"setpts=PTS/{speed:.4f}")

    v_post: list[str] = []
    if ass_path is not None:
        v_post.append(f"ass='{escape_ffmpeg_filter_path(ass_path)}'")
    v_post.append("format=yuv420p")

    punch_graph = (
        build_punch_in_filter(
            punch_in_windows,
            width=target_w,
            height=target_h,
            scale=punch_in_scale,
        )
        if punch_in_windows
        else ""
    )
    if punch_graph:
        v_chain = f"[0:v]{','.join(v_pre)},{punch_graph},{','.join(v_post)}[vout]"
    else:
        v_chain = f"[0:v]{','.join(v_pre + v_post)}[vout]"

    a_steps = [
        "asetnsamples=n=160:p=0",
        f"aselect='{a_sel}'",
        "asetpts=N/SR/TB",
    ]
    if abs(speed - 1.0) > 1e-6:
        a_steps.extend(_build_atempo_chain(speed))
    if loudnorm_filter:
        a_steps.append(loudnorm_filter)
    a_steps.append(f"atrim=0:{exact_dur:.6f}")
    a_steps.append("asetpts=PTS-STARTPTS")

    return f"{v_chain};[0:a]{','.join(a_steps)}[aout]"


def render_from_edit_plan(
    slug: str,
    *,
    mode: str = "16x9",
    burn_captions: bool = True,
    encoder: str = "auto",
    speed: float = 1.0,
    punch_ins: str = "",
    config: StudioConfig,
) -> Path:
    """Execute deterministic cut, HDR tone-map, captions, and optional linear LUFS boost."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"Speed must be a finite positive number (got {speed!r}).")
    ffmpeg = _require_tool("ffmpeg")
    work = resolve_slug_dir(config.work_dir, slug)
    plan = load_edit_plan(work, mode)
    clips = plan.get("clips") or []
    if not clips:
        raise ValueError("Edit plan produced 0 clips.")

    raw_input = Path(plan["input"])
    if not raw_input.is_file():
        raise FileNotFoundError(f"Source video not found: {raw_input}")

    probe = probe_video(raw_input)
    ass_path = (work / f"captions_{mode}.ass") if burn_captions else None
    if ass_path is not None and not ass_path.is_file():
        ass_path = None
    if ass_path is not None and abs(speed - 1.0) > 1e-6:
        speed_ass_path = work / f"captions_{mode}_speed.ass"
        speed_ass_path.write_text(
            adjust_ass_speed(ass_path.read_text(encoding="utf-8"), speed),
            encoding="utf-8",
        )
        ass_path = speed_ass_path

    # Measure raw loudness and apply linear boost ONLY if quieter than threshold (zero voice DSP)
    loudness = measure_loudness_lufs(raw_input, config.audio)
    loudnorm_filter: str | None = None
    if loudness is not None and loudness.input_i < config.audio.trigger_below_lufs:
        loudnorm_filter = build_linear_loudnorm_filter(loudness, config.audio)

    punch_windows = parse_punch_in_windows(punch_ins) if punch_ins.strip() else None

    fc_text = build_render_filter_complex(
        clips,
        mode=mode,
        fps=int(plan.get("fps", config.edit.fps)),
        is_hlg_hdr=probe.is_hlg_hdr,
        ass_path=ass_path,
        loudnorm_filter=loudnorm_filter,
        speed=speed,
        punch_in_windows=punch_windows,
        punch_in_scale=config.edit.punch_in_scale,
    )
    fc_file = work / f"filter_complex_{mode}.txt"
    fc_file.write_text(fc_text, encoding="utf-8")

    out_dir = resolve_slug_dir(config.deliverables_dir, slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{slug}_{mode}.mp4"

    use_nvenc = (encoder == "nvenc") or (encoder == "auto" and has_nvenc_encoder())
    v_codec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-b:v", "0"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    )

    # Modern FFmpeg supports `-/filter_complex <file>`; fall back to `-filter_complex_script` if older
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "warning",
        "-i", str(raw_input),
        "-/filter_complex", str(fc_file),
        "-map", "[vout]",
        "-map", "[aout]",
        *v_codec_args,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", config.audio.aac_bitrate,
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    if proc.returncode != 0 and "/filter_complex" in (proc.stderr or ""):
        cmd[cmd.index("-/filter_complex")] = "-filter_complex_script"
        fb_proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        if fb_proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg render failed with -filter_complex_script fallback "
                f"(exit {fb_proc.returncode}):\n{fb_proc.stderr}"
            )
    elif proc.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed (exit {proc.returncode}):\n{proc.stderr}")

    return out_mp4


def run_qc(
    video_path: Path,
    *,
    max_av_sync_ms: float = 70.0,
    check_freeze: bool = True,
    make_sheet: bool = True,
    sheet_path: Path | None = None,
    config: StudioConfig | None = None,
) -> QCResult:
    """Run automated technical quality control against a rendered video."""
    cfg = config or StudioConfig()
    probe = probe_video(video_path)
    issues: list[str] = []

    if probe.av_sync_ms > max_av_sync_ms:
        issues.append(f"A/V sync drift is {probe.av_sync_ms:.1f} ms (max {max_av_sync_ms:.1f} ms).")

    freezes: list[tuple[float, float]] = []
    if check_freeze:
        freezes = detect_freeze_frames(video_path)
        if freezes:
            issues.append(f"Detected {len(freezes)} static freeze segment(s) >= 1.0s: {freezes[:5]}")

    loudness = measure_loudness_lufs(video_path, cfg.audio)
    if loudness is not None and loudness.input_i < cfg.audio.trigger_below_lufs:
        issues.append(
            f"Integrated loudness is quiet ({loudness.input_i:.1f} LUFS; below {cfg.audio.trigger_below_lufs:.1f} LUFS)."
        )

    out_sheet: Path | None = None
    if make_sheet:
        target_sheet = sheet_path or video_path.with_name(f"{video_path.stem}_qc_sheet.jpg")
        out_sheet = generate_contact_sheet(video_path, target_sheet)

    return QCResult(
        video_path=video_path,
        probe=probe,
        freeze_segments=freezes,
        loudness=loudness,
        contact_sheet=out_sheet,
        passed=(len(issues) == 0),
        issues=issues,
    )
