---
name: local-video-studio
description: >-
  Run a deterministic local video editing pipeline for YouTube (16:9) and
  Shorts/TikTok (9:16): Whisper word-level transcription, RMS-valley clip-proof
  silence cutting, HLG HDR tone-mapping, burned-in ASS captions, freezedetect
  and LUFS QC gating, dual-mask Chromium covers, and post-approval scratch
  cleanup. Use when editing raw talking-head footage, cutting retakes and dead
  air, building captions, or generating covers locally with FFmpeg.
---

# Local Video Studio — Deterministic Pipeline

Edit raw talking-head recordings into platform-ready 16:9 and 9:16 exports locally without cloud editors, voice-altering audio DSP, or generative pixels inside the video stream.

## Non-Negotiable Production Rules

- **Zero voice-altering DSP:** Never apply noise suppression, EQ, compression, or AI voice enhancers. Use linear loudness leveling (`loudnorm=linear=true` to `-14 LUFS`) only when raw audio measures below `-17 LUFS`.
- **Clip-proof silence cuts:** Cut pauses at word-level RMS audio valleys (`>= 280 ms` tail pad) so stop consonants never clip, with an instant `0.06s` Frame-0 head start on clip 0.
- **No static freeze holds:** Keep live camera frames moving; every final export must pass `freezedetect` with zero `>= 1.0s` freeze segments.
- **Confirm before cleanup:** Never delete `work_dir/<slug>` until the user explicitly approves the rendered deliverables.

## Standard Pipeline

1. **Initialize configuration (once per workspace):**
   ```bash
   video-studio init
   ```
   Customize `studio.json` with your palette, fonts, vocabulary replacements, and output folders.

2. **Transcribe raw footage (GPU or CPU):**
   ```bash
   video-studio transcribe --input raw_recording.mov --slug my-video
   ```
   Read `work/my-video/transcript_readable.txt` completely to identify retakes, coughs, and false starts to drop.

3. **Build clip-proof edit plan, filler flags, and ASS captions:**
   ```bash
   video-studio plan --slug my-video --mode 16x9 --drop "2,3,14" --flag-fillers
   ```
   Use `--mode 9x16` for vertical Shorts/TikTok (`max_gap` defaults to `1.35s` for 16:9 and `0.45s` for 9:16). Optionally export exact post-cut YouTube chapters with `video-studio chapters --slug my-video --markers "0:Intro,12:Demo"`.

4. **Render video (auto HLG HDR tone-map, NVENC/x264, optional 108% punch-ins, captions, linear LUFS):**
   ```bash
   video-studio render --slug my-video --mode 16x9 --punch-ins "15.0-18.5"
   ```

5. **Run mandatory technical QC gate:**
   ```bash
   video-studio qc --input deliverables/my-video/my-video_16x9.mp4
   ```
   Confirm `0` freeze segments, `< 70 ms` A/V drift, healthy integrated LUFS, and visually inspect the generated 5x4 contact sheet.

6. **Generate dual-mask Chromium cover (+ auto TikTok 3:4 crop on 9x16):**
   ```bash
   video-studio cover --hero hero_frame.jpg --slug my-video --format 16x9 \
     --kicker "OPEN SOURCE" --line1 "LOCAL VIDEO" --line2 "PIPELINE"
   ```

7. **Clean temporary scratch after user approval:**
   ```bash
   video-studio clean --slug my-video
   ```

## Proof of Done

- Final `.mp4` passes `video-studio qc` (`[PASS] All QC gates passed`) with zero freezes and tight A/V sync.
- Cover images are visually inspected for clean cutout edges and readable headline hierarchy.
- Working scratch directory is cleaned only after explicit user sign-off.
