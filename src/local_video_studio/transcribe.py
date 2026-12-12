"""Local Whisper transcription (CUDA GPU or CPU) + 16kHz mono WAV extraction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

from local_video_studio.config import StudioConfig


def _register_windows_nvidia_dlls() -> None:
    """Ensure pip-installed NVIDIA CUDA DLLs inside a virtualenv are discoverable on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not venv_site.is_dir():
        return
    for root, _, files in os.walk(venv_site):
        if any(f.lower().endswith(".dll") for f in files):
            os.add_dll_directory(root)
            os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")


def transcribe_video(
    input_video: Path,
    slug: str,
    *,
    model_size: str | None = None,
    device: str | None = None,
    language: str | None = None,
    config: StudioConfig,
) -> tuple[Path, Path, dict[str, Any]]:
    """Extract 16kHz WAV and run faster-whisper with word-level timestamps."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found on PATH.")

    _register_windows_nvidia_dlls()

    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Transcription requires optional extras. Install with: pip install 'local-video-studio[transcribe]'"
        ) from exc

    work = config.work_dir / slug
    work.mkdir(parents=True, exist_ok=True)
    wav_path = work / "audio_16k.wav"
    json_path = work / "transcript.json"
    txt_path = work / "transcript_readable.txt"

    t0 = time.time()
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(input_video),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_path), "-loglevel", "error",
        ],
        check=True,
    )

    with wave.open(str(wav_path), "rb") as wf:
        audio_f32 = (
            np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
            / 32768.0
        )

    chosen_model = model_size or config.whisper_model
    chosen_device = (device or config.whisper_device).lower()
    chosen_lang = language or config.language

    if chosen_device == "auto":
        try:
            model = WhisperModel(chosen_model, device="cuda", compute_type="float16")
            used_device = "cuda"
        except Exception:
            model = WhisperModel(chosen_model, device="cpu", compute_type="int8")
            used_device = "cpu"
    else:
        compute = "float16" if chosen_device == "cuda" else "int8"
        model = WhisperModel(chosen_model, device=chosen_device, compute_type=compute)
        used_device = chosen_device

    segments, _ = model.transcribe(
        audio_f32,
        word_timestamps=True,
        vad_filter=False,
        language=chosen_lang,
    )

    data: dict[str, Any] = {
        "input": str(input_video.resolve()),
        "device": used_device,
        "model": chosen_model,
        "duration": round(len(audio_f32) / 16000.0, 3),
        "segments": [],
    }
    readable_lines: list[str] = []
    prev_end = 0.0

    for i, seg in enumerate(segments):
        text = seg.text.strip()
        gap = seg.start - prev_end if i > 0 else seg.start
        prev_end = seg.end
        data["segments"].append(
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": text,
                "words": [
                    {
                        "word": w.word.strip(),
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                        "prob": round(w.probability, 3),
                    }
                    for w in (seg.words or [])
                ],
            }
        )
        readable_lines.append(f"[{i:03d}] {seg.start:7.2f}-{seg.end:7.2f} (gap {gap:5.2f}s): {text}")

    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    txt_path.write_text("\n".join(readable_lines) + "\n", encoding="utf-8")
    elapsed = time.time() - t0
    data["elapsed_sec"] = round(elapsed, 2)
    return json_path, txt_path, data
