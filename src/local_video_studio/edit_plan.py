"""Clip-proof word-level RMS-valley edit planner and ASS subtitle generator (pure Python stdlib)."""

from __future__ import annotations

import array
import json
import math
import re
import wave
from pathlib import Path
from typing import Any

from local_video_studio.config import BrandTheme, EditSettings, StudioConfig, hex_to_ass_color


def load_wav_rms(wav_path: Path, win_ms: int = 20) -> tuple[list[float], float, float]:
    """Compute per-window RMS energy from a 16-bit PCM WAV file using pure Python stdlib.

    Returns:
        (rms_bins, bin_seconds, total_duration_seconds)
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth}.")
        raw_bytes = wf.readframes(wf.getnframes())

    samples = array.array("h")
    samples.frombytes(raw_bytes)
    if n_channels > 1:
        # Downmix interleaved channels to mono
        mono = [
            sum(samples[i : i + n_channels]) / (n_channels * 32768.0)
            for i in range(0, len(samples), n_channels)
        ]
    else:
        mono = [s / 32768.0 for s in samples]

    step = max(1, int(sr * win_ms / 1000))
    n_bins = len(mono) // step
    rms: list[float] = []
    for b in range(n_bins):
        seg = mono[b * step : (b + 1) * step]
        mean_sq = sum(x * x for x in seg) / len(seg)
        rms.append(math.sqrt(mean_sq))

    total_dur = len(mono) / float(sr) if sr > 0 else 0.0
    return rms, win_ms / 1000.0, total_dur


def find_safe_tail_cut(
    t_word_end: float,
    t_next_speech: float,
    rms: list[float],
    bin_sec: float,
    *,
    min_pad: float = 0.28,
    max_pad: float = 0.55,
) -> float:
    """Find the quietest 40ms audio valley after a word so stop consonants never clip."""
    lo = t_word_end + min_pad
    hi = min(t_word_end + max_pad, t_next_speech - 0.14)
    if hi <= lo:
        return min(t_word_end + 0.22, t_next_speech - 0.08)

    b_lo = max(0, int(lo / bin_sec))
    b_hi = min(len(rms) - 2, int(hi / bin_sec))
    if b_hi <= b_lo:
        return lo

    best_idx = b_lo
    best_val = 0.5 * (rms[b_lo] + rms[b_lo + 1])
    for i in range(b_lo + 1, b_hi):
        val = 0.5 * (rms[i] + rms[i + 1])
        if val < best_val:
            best_val = val
            best_idx = i
    return (best_idx + 1) * bin_sec


def find_safe_head_cut(
    t_word_start: float,
    t_prev_end: float,
    rms: list[float],
    bin_sec: float,
    *,
    is_first: bool = False,
    first_clip_lead: float = 0.06,
    min_lead: float = 0.12,
    max_lead: float = 0.22,
) -> float:
    """Find a clean head cut before speech (instant Frame-0 start on clip 0)."""
    if is_first:
        return max(0.0, t_word_start - first_clip_lead)

    hi = t_word_start - min_lead
    lo = max(t_word_start - max_lead, t_prev_end + 0.10, 0.0)
    if hi <= lo:
        return max(t_word_start - 0.08, t_prev_end + 0.04, 0.0)

    b_lo = max(0, int(lo / bin_sec))
    b_hi = min(len(rms) - 2, int(hi / bin_sec))
    if b_hi <= b_lo:
        return hi

    best_idx = b_lo
    best_val = 0.5 * (rms[b_lo] + rms[b_lo + 1])
    for i in range(b_lo + 1, b_hi):
        val = 0.5 * (rms[i] + rms[i + 1])
        if val < best_val:
            best_val = val
            best_idx = i
    return (best_idx + 1) * bin_sec


def fmt_ass_time(sec: float) -> str:
    """Format seconds as ASS timestamp `H:MM:SS.cc`."""
    sec = max(0.0, sec)
    whole = int(sec)
    h = whole // 3600
    m = (whole % 3600) // 60
    s = whole % 60
    cs = int(round((sec - whole) * 100))
    if cs >= 100:
        cs = 0
        s += 1
        if s >= 60:
            s = 0
            m += 1
            if m >= 60:
                m = 0
                h += 1
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def normalize_words(
    raw_words: list[dict[str, Any]],
    seg_idx: int,
    *,
    vocabulary_replacements: dict[str, str] | None = None,
    two_word_merges: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Merge Whisper hyphen-split tokens and apply configurable vocabulary spellings."""
    merged: list[dict[str, Any]] = []
    for w in raw_words:
        txt = str(w.get("word", "")).strip()
        if not txt:
            continue
        if merged and txt.startswith("-"):
            merged[-1]["word"] = merged[-1]["word"] + txt
            merged[-1]["end"] = max(float(merged[-1]["end"]), float(w["end"]))
        else:
            merged.append(
                {
                    "word": txt,
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "raw_seg": seg_idx,
                }
            )

    replacements = vocabulary_replacements or {}
    for w in merged:
        text = w["word"]
        for pattern, target in replacements.items():
            text = re.sub(pattern, target, text, flags=re.IGNORECASE)
        w["word"] = text

    pair_map = {k.lower(): v for k, v in (two_word_merges or {}).items()}
    if not pair_map:
        return merged

    out: list[dict[str, Any]] = []
    i = 0
    while i < len(merged):
        if i + 1 < len(merged):
            w1_clean = re.sub(r"[^\w]", "", merged[i]["word"]).lower()
            w2_raw = merged[i + 1]["word"]
            w2_match = re.match(r"^([A-Za-z0-9]+)(.*)$", w2_raw)
            if w2_match:
                pair_key = f"{w1_clean} {w2_match.group(1).lower()}"
                if pair_key in pair_map:
                    punct = w2_match.group(2)
                    out.append(
                        {
                            "word": pair_map[pair_key] + punct,
                            "start": merged[i]["start"],
                            "end": merged[i + 1]["end"],
                            "raw_seg": seg_idx,
                        }
                    )
                    i += 2
                    continue
        out.append(merged[i])
        i += 1
    return out


def build_ass_subtitles(
    clips: list[dict[str, Any]],
    total_out: float,
    mode: str,
    theme: BrandTheme,
) -> str:
    """Build word-by-word active-highlight ASS subtitles for 16:9 or 9:16."""
    all_words = [w for c in clips for w in c["words"]]
    max_w = 8 if mode == "16x9" else 3
    max_ch = 54 if mode == "16x9" else 20

    phrases: list[list[dict[str, Any]]] = []
    buf: list[dict[str, Any]] = []
    for w in all_words:
        if buf:
            gap = w["start"] - buf[-1]["end"]
            ch_len = sum(len(x["word"]) + 1 for x in buf) + len(w["word"])
            if (
                len(buf) >= max_w
                or ch_len > max_ch
                or gap > 0.55
                or buf[-1]["word"].endswith((".", "?", "!"))
            ):
                phrases.append(buf)
                buf = []
        buf.append(w)
    if buf:
        phrases.append(buf)

    res_x, res_y = (1920, 1080) if mode == "16x9" else (1080, 1920)
    primary_ass = hex_to_ass_color(theme.text_primary, alpha=0)
    accent_ass = hex_to_ass_color(theme.accent_glow, alpha=0)
    outline_ass = hex_to_ass_color(theme.bg_dark, alpha=0)
    shadow_ass = hex_to_ass_color(theme.bg_deep, alpha=0x90)

    if mode == "16x9":
        style = (
            f"Style: Cap,{theme.caption_font},56,{primary_ass},{accent_ass},{outline_ass},{shadow_ass},"
            "-1,0,0,0,100,100,1.5,0,1,4,2,2,120,120,44,1"
        )
    else:
        style = (
            f"Style: Cap,{theme.caption_font},78,{primary_ass},{accent_ass},{outline_ass},{shadow_ass},"
            "-1,0,0,0,100,100,1.5,0,1,6,3,2,70,70,420,1"
        )

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for pi, ph in enumerate(phrases):
        limit = phrases[pi + 1][0]["start"] if pi + 1 < len(phrases) else total_out
        for wi, w in enumerate(ph):
            es = w["start"]
            ee = ph[wi + 1]["start"] if wi + 1 < len(ph) else min(w["end"] + 0.28, limit)
            ee = max(es + 0.05, ee)
            parts: list[str] = []
            for j, pw in enumerate(ph):
                txt = pw["word"].upper().replace("{", "").replace("}", "")
                if j == wi:
                    parts.append(f"{{\\c{accent_ass}&}}{txt}{{\\c{primary_ass}&}}")
                else:
                    parts.append(txt)
            lines.append(
                f"Dialogue: 0,{fmt_ass_time(es)},{fmt_ass_time(ee)},Cap,,0,0,0,,{' '.join(parts)}"
            )

    return "\n".join(lines) + "\n"


def detect_filler_words(
    clips: list[dict[str, Any]],
    filler_words: list[str],
) -> list[dict[str, Any]]:
    """Flag spoken filler words/bigrams in the post-cut timeline without blind auto-deletion."""
    single_fillers = {f.lower() for f in filler_words if " " not in f}
    bigram_fillers = {f.lower() for f in filler_words if " " in f}
    all_words = [w for c in clips for w in c["words"]]

    flags: list[dict[str, Any]] = []
    i = 0
    while i < len(all_words):
        w1 = re.sub(r"[^\w']", "", all_words[i]["word"]).lower()
        if i + 1 < len(all_words):
            w2 = re.sub(r"[^\w']", "", all_words[i + 1]["word"]).lower()
            pair = f"{w1} {w2}"
            if pair in bigram_fillers:
                flags.append(
                    {
                        "filler": pair,
                        "out_start": all_words[i]["start"],
                        "raw_seg": all_words[i]["raw_seg"],
                    }
                )
                i += 2
                continue
        if w1 in single_fillers:
            flags.append(
                {
                    "filler": w1,
                    "out_start": all_words[i]["start"],
                    "raw_seg": all_words[i]["raw_seg"],
                }
            )
        i += 1
    return flags


def fmt_youtube_timestamp(sec: float) -> str:
    """Format seconds as YouTube chapter timestamp (`MM:SS` or `H:MM:SS`)."""
    whole = max(0, int(round(sec)))
    h = whole // 3600
    m = (whole % 3600) // 60
    s = whole % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_youtube_chapters(
    edit_plan: dict[str, Any],
    chapter_specs: list[tuple[int, str]],
) -> str:
    """Map raw Whisper segment indices (`[(0, 'Intro'), (12, 'Demo')]`) to post-cut YouTube timestamps."""
    seg_map: dict[str, dict[str, float]] = edit_plan.get("seg_time_map") or {}
    sorted_seg_ids = sorted(int(k) for k in seg_map)
    if not sorted_seg_ids:
        raise ValueError("edit_plan.json has an empty seg_time_map.")

    lines: list[str] = []
    for idx, (raw_seg, label) in enumerate(chapter_specs):
        # If the exact raw segment was dropped, snap forward to the next kept segment
        target_seg = raw_seg
        if str(target_seg) not in seg_map:
            candidates = [s for s in sorted_seg_ids if s >= raw_seg]
            target_seg = candidates[0] if candidates else sorted_seg_ids[-1]
        ts_sec = 0.0 if idx == 0 else float(seg_map[str(target_seg)]["start"])
        lines.append(f"{fmt_youtube_timestamp(ts_sec)} {label.strip()}")
    return "\n".join(lines) + "\n"


def create_edit_plan(
    transcript_data: dict[str, Any],
    rms: list[float],
    bin_sec: float,
    total_dur: float,
    *,
    mode: str = "16x9",
    drop_segs: set[int] | None = None,
    max_gap: float | None = None,
    config: StudioConfig | None = None,
) -> tuple[dict[str, Any], str]:
    """Compute a clip-proof edit plan dictionary and matching ASS caption file contents."""
    cfg = config or StudioConfig()
    ed: EditSettings = cfg.edit
    fps = ed.fps
    resolved_gap = max_gap if max_gap is not None else (ed.max_gap_16x9 if mode == "16x9" else ed.max_gap_9x16)
    drop_set = drop_segs or set()

    word_stream: list[dict[str, Any]] = []
    for i, seg in enumerate(transcript_data.get("segments") or []):
        if i in drop_set:
            continue
        word_stream.extend(
            normalize_words(
                seg.get("words") or [],
                i,
                vocabulary_replacements=cfg.vocabulary_replacements,
                two_word_merges=cfg.two_word_merges,
            )
        )

    if not word_stream:
        raise ValueError("No words remain after applying --drop filters.")

    chunks: list[list[dict[str, Any]]] = [[word_stream[0]]]
    for w in word_stream[1:]:
        prev = chunks[-1][-1]
        gap = w["start"] - prev["end"]
        seg_jump = (w["raw_seg"] - prev["raw_seg"]) > 1 or (w["raw_seg"] < prev["raw_seg"])
        if seg_jump or gap > resolved_gap:
            chunks.append([w])
        else:
            chunks[-1].append(w)

    clips: list[dict[str, Any]] = []
    cursor = 0
    max_frame = int(round(total_dur * fps))

    for ci, ch in enumerate(chunks):
        first_w, last_w = ch[0], ch[-1]
        prev_end = chunks[ci - 1][-1]["end"] if ci > 0 else 0.0
        next_start = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else total_dur

        head_sec = find_safe_head_cut(
            first_w["start"],
            prev_end,
            rms,
            bin_sec,
            is_first=(ci == 0),
            first_clip_lead=ed.first_clip_lead,
            min_lead=ed.min_head_lead,
            max_lead=ed.max_head_lead,
        )
        tail_sec = find_safe_tail_cut(
            last_w["end"],
            next_start,
            rms,
            bin_sec,
            min_pad=ed.min_tail_pad,
            max_pad=ed.max_tail_pad,
        )

        fs = max(0, int(round(head_sec * fps)))
        fe = min(max_frame, int(round(tail_sec * fps)))
        if clips and fs < clips[-1]["fe"] and abs(fs - clips[-1]["fe"]) < int(fps / 2):
            fs = clips[-1]["fe"]
        if fe <= fs:
            continue

        out_start = cursor / fps
        out_end = (cursor + (fe - fs)) / fps
        out_words: list[dict[str, Any]] = []
        for w in ch:
            ws = (w["start"] - fs / fps) + out_start
            we = (w["end"] - fs / fps) + out_start
            if we - ws > 1.2:
                ws = max(out_start, we - 0.45)
            out_words.append(
                {
                    "word": w["word"],
                    "start": round(max(out_start, ws), 3),
                    "end": round(min(out_end, max(ws + 0.05, we)), 3),
                    "raw_seg": w["raw_seg"],
                }
            )

        clips.append(
            {
                "clip_id": len(clips),
                "raw_segs": sorted({w["raw_seg"] for w in ch}),
                "fs": fs,
                "fe": fe,
                "out_start": round(out_start, 3),
                "out_end": round(out_end, 3),
                "words": out_words,
            }
        )
        cursor += fe - fs

    total_out = cursor / fps
    seg_map: dict[str, dict[str, float]] = {}
    for c in clips:
        for w in c["words"]:
            si = str(w["raw_seg"])
            if si not in seg_map:
                seg_map[si] = {"start": w["start"], "end": w["end"]}
            else:
                seg_map[si]["end"] = max(seg_map[si]["end"], w["end"])

    filler_flags = detect_filler_words(clips, ed.filler_words)

    plan = {
        "input": transcript_data.get("input", ""),
        "mode": mode,
        "fps": fps,
        "max_gap": resolved_gap,
        "raw_duration": round(total_dur, 3),
        "out_duration": round(total_out, 3),
        "total_frames": cursor,
        "num_clips": len(clips),
        "dropped_segs": sorted(drop_set),
        "filler_flags": filler_flags,
        "seg_time_map": seg_map,
        "clips": clips,
    }
    ass_text = build_ass_subtitles(clips, total_out, mode, cfg.theme)
    return plan, ass_text


def run_build_edit_plan(
    slug: str,
    *,
    mode: str = "16x9",
    drop_csv: str = "",
    max_gap: float | None = None,
    config: StudioConfig,
) -> tuple[Path, Path, dict[str, Any]]:
    """Read transcript + 16kHz WAV for `slug` and write `edit_plan.json` + `captions_<mode>.ass`."""
    work = config.work_dir / slug
    transcript_path = work / "transcript.json"
    wav_path = work / "audio_16k.wav"
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Missing transcript: {transcript_path}. Run `video-studio transcribe` first.")
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing 16kHz WAV: {wav_path}. Run `video-studio transcribe` first.")

    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    drop_set = {int(x.strip()) for x in drop_csv.split(",") if x.strip()}
    rms, bin_sec, total_dur = load_wav_rms(wav_path, win_ms=config.edit.rms_window_ms)

    plan, ass_text = create_edit_plan(
        data,
        rms,
        bin_sec,
        total_dur,
        mode=mode,
        drop_segs=drop_set,
        max_gap=max_gap,
        config=config,
    )

    ass_path = work / f"captions_{mode}.ass"
    plan_path = work / "edit_plan.json"
    ass_path.write_text(ass_text, encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan_path, ass_path, plan
