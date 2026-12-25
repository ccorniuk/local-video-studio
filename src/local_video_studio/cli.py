"""Unified command-line interface for local-video-studio (`video-studio`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from local_video_studio import __version__
from local_video_studio.cleanup import clean_project
from local_video_studio.config import StudioConfig, resolve_slug_dir
from local_video_studio.cover import make_cover
from local_video_studio.edit_plan import (
    build_youtube_chapters,
    load_edit_plan,
    run_build_edit_plan,
)
from local_video_studio.ffmpeg_ops import render_from_edit_plan, run_qc
from local_video_studio.transcribe import transcribe_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-studio",
        description=(
            "Deterministic local video editing, RMS-valley silence cutting, "
            "HLG HDR tone-mapping, ASS captions, QC gating, and Chromium thumbnail pipeline."
        ),
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Path to studio.json configuration file (auto-discovers ./studio.json).",
    )
    parser.add_argument("-V", "--version", action="version", version=f"local-video-studio {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Create a starter studio.json config and project folders.")
    p_init.add_argument("--output", type=Path, default=Path("studio.json"), help="Config destination path.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config file.")

    # transcribe
    p_tr = sub.add_parser("transcribe", help="Extract 16kHz WAV and transcribe with faster-whisper.")
    p_tr.add_argument("--input", type=Path, required=True, help="Raw video path (.mov, .mp4, .mkv).")
    p_tr.add_argument("--slug", required=True, help="Short project slug (e.g. demo-launch).")
    p_tr.add_argument("--model", default=None, help="Whisper model size (default from studio.json: medium).")
    p_tr.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None, help="Compute device.")
    p_tr.add_argument("--language", default=None, help="Language code (default: en).")

    # plan
    p_plan = sub.add_parser("plan", help="Build clip-proof RMS-valley edit_plan.json + ASS captions.")
    p_plan.add_argument("--slug", required=True, help="Project slug.")
    p_plan.add_argument("--mode", choices=("16x9", "9x16"), default="16x9", help="Target aspect ratio.")
    p_plan.add_argument("--drop", default="", help="Comma-separated segment indices to remove (retakes/false starts).")
    p_plan.add_argument("--max-gap", type=float, default=None, help="Override word-level silence gap threshold (seconds).")
    p_plan.add_argument("--flag-fillers", action="store_true", help="Print detailed timestamps for flagged filler words.")

    # chapters
    p_ch = sub.add_parser("chapters", help="Map raw segment markers to post-cut YouTube MM:SS chapters.txt.")
    p_ch.add_argument("--slug", required=True, help="Project slug.")
    p_ch.add_argument("--mode", choices=("16x9", "9x16"), default="16x9", help="Edit plan mode.")
    p_ch.add_argument(
        "--markers",
        required=True,
        help="Comma-separated `raw_seg:Title` pairs (e.g. '0:Intro,12:Live Demo,28:Wrap').",
    )
    p_ch.add_argument("--output", type=Path, default=None, help="Optional output path (defaults to deliverables/<slug>/chapters.txt).")

    # render
    p_ren = sub.add_parser("render", help="Render cut video with auto HLG tone-map, ASS captions, and linear LUFS boost.")
    p_ren.add_argument("--slug", required=True, help="Project slug.")
    p_ren.add_argument("--mode", choices=("16x9", "9x16"), default="16x9", help="Target aspect ratio.")
    p_ren.add_argument("--no-captions", action="store_true", help="Render without burning in ASS captions.")
    p_ren.add_argument("--encoder", choices=("auto", "nvenc", "x264"), default="auto", help="H.264 encoder.")
    p_ren.add_argument("--speed", type=float, default=1.0, help="Playback tempo multiplier (e.g. 1.06 for Shorts).")
    p_ren.add_argument(
        "--punch-ins",
        default="",
        help="Optional comma-separated emphasis punch-in windows in output seconds (e.g. '15.0-18.5,42.0-46.0').",
    )

    # qc
    p_qc = sub.add_parser("qc", help="Run automated QC gate (A/V sync, freezedetect, LUFS, 5x4 contact sheet).")
    p_qc.add_argument("--input", type=Path, required=True, help="Rendered video file to inspect.")
    p_qc.add_argument("--max-sync-ms", type=float, default=70.0, help="Maximum allowed A/V duration drift (ms).")
    p_qc.add_argument("--no-freeze", action="store_true", help="Skip freezedetect scan.")
    p_qc.add_argument("--no-sheet", action="store_true", help="Skip 5x4 contact sheet generation.")
    p_qc.add_argument("--sheet-out", type=Path, default=None, help="Optional output path for contact sheet JPEG.")

    # cover
    p_cov = sub.add_parser("cover", help="Render a dual-mask + headless Chromium cover (+ TikTok 3:4 crop for 9x16).")
    p_cov.add_argument("--hero", type=Path, required=True, help="Full-res Rec.709 hero frame image.")
    p_cov.add_argument("--slug", required=True, help="Project slug.")
    p_cov.add_argument("--format", dest="fmt", choices=("16x9", "9x16"), default="16x9", help="Cover aspect ratio.")
    p_cov.add_argument("--kicker", required=True, help="Top pill badge text.")
    p_cov.add_argument("--line1", required=True, help="Primary headline line 1.")
    p_cov.add_argument("--line2", required=True, help="Accent headline line 2.")
    p_cov.add_argument("--bg", type=Path, default=None, help="Optional custom background image.")
    p_cov.add_argument("--prop-html", type=Path, default=None, help="Optional HTML/SVG storytelling prop snippet.")
    p_cov.add_argument("--skip-cutout", action="store_true", help="Use --hero directly without rembg cutout.")

    # clean
    p_cln = sub.add_parser("clean", help="Delete scratch files for an approved project while keeping deliverables.")
    p_cln.add_argument("--slug", default=None, help="Approved project slug to clean.")
    p_cln.add_argument("--all-scratch", action="store_true", help="Clean all working folders under work_dir.")
    p_cln.add_argument("--dry-run", action="store_true", help="Show what would be deleted without removing files.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        out_path: Path = args.output
        if out_path.exists() and not args.force:
            print(f"video-studio: {out_path} already exists (use --force to overwrite).", file=sys.stderr)
            return 1
        cfg = StudioConfig()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cfg.to_template_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Created starter config -> {out_path}")
        return 0

    try:
        config = StudioConfig.load(config_path=args.config)
    except (ValueError, FileNotFoundError) as exc:
        print(f"video-studio: error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.command == "transcribe":
            _, txt_path, data = transcribe_video(
                args.input,
                args.slug,
                model_size=args.model,
                device=args.device,
                language=args.language,
                config=config,
            )
            print(
                f"Transcribed {len(data['segments'])} segments ({data['duration']:.1f}s) "
                f"on {data['device']} in {data['elapsed_sec']:.1f}s"
            )
            print(f"Readable transcript -> {txt_path}")
            return 0

        if args.command == "plan":
            plan_path, ass_path, plan = run_build_edit_plan(
                args.slug,
                mode=args.mode,
                drop_csv=args.drop,
                max_gap=args.max_gap,
                config=config,
            )
            print(
                f"Edit plan ({args.mode}, max_gap={plan['max_gap']}s): "
                f"{plan['raw_duration']:.2f}s -> {plan['out_duration']:.2f}s "
                f"({plan['num_clips']} clips, {plan['total_frames']} frames)"
            )
            fillers = plan.get("filler_flags") or []
            print(f"Fillers  -> {len(fillers)} flagged")
            if args.flag_fillers and fillers:
                for fl in fillers:
                    print(f"  - [{fl['out_start']:6.2f}s] (seg {fl['raw_seg']}): '{fl['filler']}'")
            print(f"Plan     -> {plan_path}")
            print(f"Captions -> {ass_path}")
            return 0

        if args.command == "chapters":
            work = resolve_slug_dir(config.work_dir, args.slug)
            plan = load_edit_plan(work, args.mode)
            specs: list[tuple[int, str]] = []
            for part in args.markers.split(","):
                cleaned = part.strip()
                if not cleaned:
                    continue
                if ":" not in cleaned:
                    raise ValueError(f"Invalid chapter marker '{cleaned}' (expected 'seg_index:Label').")
                seg_s, lbl = cleaned.split(":", 1)
                specs.append((int(seg_s.strip()), lbl.strip()))
            if not specs:
                raise ValueError("Provide at least one `seg_index:Label` chapter marker.")
            ch_text = build_youtube_chapters(plan, specs)
            out_path = args.output or (resolve_slug_dir(config.deliverables_dir, args.slug) / "chapters.txt")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(ch_text, encoding="utf-8")
            print(ch_text.rstrip())
            print(f"Saved chapters -> {out_path}")
            return 0

        if args.command == "render":
            out_mp4 = render_from_edit_plan(
                args.slug,
                mode=args.mode,
                burn_captions=not args.no_captions,
                encoder=args.encoder,
                speed=args.speed,
                punch_ins=args.punch_ins,
                config=config,
            )
            print(f"Rendered -> {out_mp4}")
            return 0

        if args.command == "qc":
            res = run_qc(
                args.input,
                max_av_sync_ms=args.max_sync_ms,
                check_freeze=not args.no_freeze,
                make_sheet=not args.no_sheet,
                sheet_path=args.sheet_out,
                config=config,
            )
            p = res.probe
            print(f"QC Report: {res.video_path}")
            print(f"  Resolution : {p.width}x{p.height} @ {p.fps} fps (transfer: {p.color_transfer or 'bt709'})")
            print(f"  Duration   : video={p.video_duration:.3f}s, audio={p.audio_duration:.3f}s (drift={p.av_sync_ms:.1f} ms)")
            print(f"  Freezes    : {len(res.freeze_segments)}")
            if res.loudness is not None:
                print(f"  Loudness   : {res.loudness.input_i:.1f} LUFS (TP {res.loudness.input_tp:.1f} dBTP)")
            if res.contact_sheet is not None:
                print(f"  Sheet      : {res.contact_sheet}")
            if res.passed:
                print("[PASS] All QC gates passed.")
                return 0
            for issue in res.issues:
                print(f"[FAIL] {issue}")
            return 1

        if args.command == "cover":
            outputs = make_cover(
                hero_path=args.hero,
                slug=args.slug,
                fmt=args.fmt,
                kicker=args.kicker,
                line1=args.line1,
                line2=args.line2,
                bg_path=args.bg,
                prop_html_path=args.prop_html,
                skip_cutout=args.skip_cutout,
                config=config,
            )
            for out in outputs:
                print(f"Saved cover -> {out}")
            return 0

        if args.command == "clean":
            summary = clean_project(
                slug=args.slug,
                all_scratch=args.all_scratch,
                dry_run=args.dry_run,
                config=config,
            )
            prefix = "[DRY-RUN] Would remove" if summary.dry_run else "Removed"
            if summary.removed:
                print(f"{prefix} {summary.target} ({summary.freed_mb:.2f} MB)")
            else:
                print(f"Already clean: {summary.target}")
            if summary.preserved_deliverables:
                print("Preserved deliverables:")
                for name, mb in summary.preserved_deliverables:
                    print(f"  - {name} ({mb:.2f} MB)")
            if summary.failed_removals:
                print(
                    f"video-studio: error: cleanup incomplete ({summary.remaining_mb:.2f} MB remaining):",
                    file=sys.stderr,
                )
                for err in summary.failed_removals:
                    print(f"  - {err}", file=sys.stderr)
                return 1
            return 0

    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"video-studio: error: {exc}", file=sys.stderr)
        return 1

    return 0
