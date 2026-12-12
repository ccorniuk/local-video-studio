# local-video-studio

**A deterministic, local-first Python + FFmpeg video editing, captioning, QC, and thumbnail pipeline for YouTube (16:9) and Shorts/TikTok (9:16).**

Built to replace fragile cloud AI video editors with reproducible local scripts—designed to run directly from your terminal or through any coding agent (Antigravity, Claude Code, Codex).

---

## What It Solves

Cloud AI video editors chop off word endings, wash out iPhone HDR footage, distort your voice with aggressive DSP, or slap static slides over your footage that trigger Shorts/TikTok suppression.

`local-video-studio` encodes the hard-won production guardrails directly into deterministic code:

- **Word-level RMS-valley silence cutting:** Cuts dead air *inside* Whisper segments (not just between them), searching a 40 ms RMS energy valley `[+280 ms, +550 ms]` after each word so voiceless stop consonants (`-pt`, `-kt`, `-s`) never clip.
- **Instant Frame-0 hook start:** Starts Clip 0 at `60 ms` before the first spoken word—zero awkward opening pause.
- **Balanced binary-tree FFmpeg expressions:** Builds `((a+b)+(c+d))` frame-exact `select`/`aselect` graphs (`gte(n,fs)*lt(n,fe)`) so long videos with 100+ jump cuts stay in exact A/V sync without hitting FFmpeg's parser depth limits.
- **Automatic iPhone HLG HDR → Rec.709 tone-mapping:** Detects `arib-std-b67` / `smpte2084` via `ffprobe` and applies a clean Hable Rec.709 chain automatically.
- **Zero voice-altering DSP:** Never applies noise reduction, EQ, or compression. Measures integrated loudness (`LUFS`) and applies a clean linear boost (`loudnorm=linear=true` to `-14 LUFS / -1.5 dBTP`) *only* when raw audio measures quieter than `-17 LUFS`.
- **Automated QC gate (`video-studio qc`):** Checks resolution, FPS, A/V duration drift (`< 70 ms`), runs `freezedetect` (`0` static freeze segments >= 1.0 s), checks LUFS, and builds a 5×4 visual contact sheet.
- **Dual-mask cutout + headless Chromium covers:** Blends `birefnet-portrait` (crisp face/hair) + `u2net_human_seg` (intact shoulders on dark shirts) over deterministic HTML/CSS/SVG layouts themed via `studio.json`, and automatically exports a **TikTok 3:4 (`1080×1440`)** profile crop from every 9:16 cover.

---

## Requirements

- **Python 3.10+**
- **FFmpeg & FFprobe** on `PATH` (with `libass` / `libzimg` for captions and HDR tone-mapping; NVIDIA `h264_nvenc` is used automatically when available, with clean fallback to `libx264`).
- Optional ML extras only when using `transcribe` or `cover`:
  - `[transcribe]`: `faster-whisper`, `numpy`
  - `[covers]`: `rembg`, `playwright`, `pillow`, `opencv-python`, `numpy`

---

## Installation

```bash
# Core pipeline (plan, render, qc, clean — zero third-party Python dependencies)
pip install git+https://github.com/ccorniuk/local-video-studio.git

# With local Whisper transcription + dual-mask Chromium covers
pip install "local-video-studio[all] @ git+https://github.com/ccorniuk/local-video-studio.git"
```

> **Windows tip:** If your Python `Scripts` folder isn't on `PATH`, run `python -m local_video_studio` instead of `video-studio`.

---

## Quickstart

### 1. Initialize your studio theme & paths

```bash
video-studio init
```

This writes a `studio.json` file where you control:
- `work_dir` (fast temporary scratch) and `deliverables_dir` (clean final exports only)
- `theme` (hex palette + typography — automatically converted to both CSS and `.ass` `&HAABBGGRR` caption colors)
- `vocabulary_replacements` and `two_word_merges` (custom brand/jargon spellings enforced on Whisper captions)
- `audio` (`target_lufs`, `trigger_below_lufs`, `aac_bitrate`) and `edit` (`fps`, `max_gap_16x9`, `max_gap_9x16`)

### 2. Run the pipeline

```bash
# 1. Transcribe raw footage locally (CUDA GPU auto-detected, CPU fallback)
video-studio transcribe --input raw_clip.mov --slug launch-demo

# 2. Review work/launch-demo/transcript_readable.txt, then build edit plan + ASS captions (with filler flags)
video-studio plan --slug launch-demo --mode 16x9 --drop "2,3,11" --flag-fillers

# 3. Export exact post-cut YouTube chapter timestamps from raw segment indices
video-studio chapters --slug launch-demo --markers "0:Intro,12:Live Demo,28:Wrap"

# 4. Render (auto HLG tone-map, NVENC/x264, captions, optional 108% punch-ins, linear -14 LUFS boost if quiet)
video-studio render --slug launch-demo --mode 16x9 --punch-ins "15.0-18.5,42.0-46.0"

# 4. Run technical QC gate + generate 5x4 contact sheet
video-studio qc --input deliverables/launch-demo/launch-demo_16x9.mp4

# 5. Generate dual-mask Chromium cover (9x16 also exports TikTok 3:4 automatically)
video-studio cover --hero hero_frame.jpg --slug launch-demo --format 16x9 \
  --kicker "OPEN SOURCE" --line1 "LOCAL VIDEO" --line2 "PIPELINE"

# 6. Clean temporary scratch once approved (keeps final deliverables intact)
video-studio clean --slug launch-demo
```

---

## Using With AI Agents (Antigravity, Claude Code, Codex)

This repo uses a **3-layer cross-agent structure** (validated in CI with [`skill-lint`](https://github.com/ccorniuk/skill-lint)):

1. **Deterministic Core (`src/local_video_studio/`):** Plain Python CLI that works with or without an agent.
2. **Portable Skill (`skills/local-video-studio/SKILL.md`):** Drop into `~/.gemini/config/skills/`, `~/.claude/skills/`, `~/.codex/skills/`, or `~/.agents/skills/`.
3. **Thin Repo Adapters (`AGENTS.md`, `CLAUDE.md`):** Minimal contributor instructions.

---

## Development

```bash
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](./LICENSE).
