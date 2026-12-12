"""Unit tests for pure-stdlib RMS-valley edit planning, word normalization, and ASS captions."""

from __future__ import annotations

import array
import math
import tempfile
import unittest
import wave
from pathlib import Path

from local_video_studio.config import StudioConfig
from local_video_studio.edit_plan import (
    build_youtube_chapters,
    create_edit_plan,
    detect_filler_words,
    find_safe_head_cut,
    find_safe_tail_cut,
    fmt_ass_time,
    load_wav_rms,
    normalize_words,
)


def _write_synthetic_wav(path: Path, duration_sec: float = 6.0, sr: int = 16000) -> None:
    """Create a 16kHz 16-bit PCM WAV with quiet valleys and speech bursts."""
    total_samples = int(duration_sec * sr)
    samples = array.array("h", [0] * total_samples)
    # Loud tone at [0.5, 1.5] and [4.0, 5.0]; quiet valley around 1.85s
    for i in range(total_samples):
        t = i / sr
        if (0.5 <= t <= 1.5) or (4.0 <= t <= 5.0):
            amp = 14000
        elif 1.82 <= t <= 1.92:
            amp = 20  # deepest valley inside tail window [1.78, 2.05]
        else:
            amp = 600
        samples[i] = int(amp * math.sin(2.0 * math.pi * 440.0 * t))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


class TestEditPlan(unittest.TestCase):
    def test_load_wav_rms_and_valley_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            _write_synthetic_wav(wav_path, duration_sec=6.0)
            rms, bin_sec, dur = load_wav_rms(wav_path, win_ms=20)
            self.assertAlmostEqual(dur, 6.0, places=2)
            self.assertAlmostEqual(bin_sec, 0.02, places=4)
            self.assertEqual(len(rms), 300)

            # Tail cut after 1.50s should land inside the quietest valley ~1.82-1.92s
            tail = find_safe_tail_cut(1.50, 4.00, rms, bin_sec)
            self.assertGreaterEqual(tail, 1.80)
            self.assertLessEqual(tail, 1.96)

            # Clip 0 instant start should be 0.06s before word start
            head0 = find_safe_head_cut(0.50, 0.0, rms, bin_sec, is_first=True)
            self.assertAlmostEqual(head0, 0.44, places=3)

    def test_word_normalization_hyphen_merge_and_two_word_merge(self) -> None:
        raw = [
            {"word": "anti", "start": 0.5, "end": 0.7},
            {"word": "-gravity", "start": 0.7, "end": 1.0},
            {"word": "and", "start": 1.05, "end": 1.2},
            {"word": "chat", "start": 1.25, "end": 1.4},
            {"word": "gpt.", "start": 1.4, "end": 1.6},
        ]
        norm = normalize_words(
            raw,
            seg_idx=0,
            vocabulary_replacements={r"anti-?gravity": "Antigravity"},
            two_word_merges={"chat gpt": "ChatGPT"},
        )
        self.assertEqual([w["word"] for w in norm], ["Antigravity", "and", "ChatGPT."])

    def test_create_edit_plan_splits_intra_segment_silence_and_builds_ass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "audio_16k.wav"
            _write_synthetic_wav(wav_path, duration_sec=6.0)
            rms, bin_sec, dur = load_wav_rms(wav_path)

            transcript = {
                "input": "raw.mov",
                "segments": [
                    {
                        "start": 0.5,
                        "end": 5.0,
                        "text": "Hello world ... big pause ... second thought.",
                        "words": [
                            {"word": "Hello", "start": 0.5, "end": 0.9},
                            {"word": "world.", "start": 0.95, "end": 1.5},
                            # 2.5s mid-segment pause must split into 2 clips!
                            {"word": "Second", "start": 4.0, "end": 4.4},
                            {"word": "thought.", "start": 4.45, "end": 5.0},
                        ],
                    },
                    {
                        "start": 5.1,
                        "end": 5.5,
                        "text": "Retake dropped",
                        "words": [{"word": "Retake", "start": 5.1, "end": 5.5}],
                    },
                ],
            }
            cfg = StudioConfig()
            plan, ass_text = create_edit_plan(
                transcript,
                rms,
                bin_sec,
                dur,
                mode="9x16",
                drop_segs={1},
                config=cfg,
            )
            self.assertEqual(plan["num_clips"], 2)
            self.assertEqual(plan["dropped_segs"], [1])
            self.assertLess(plan["out_duration"], 3.5)
            self.assertIn("PlayResX: 1080", ass_text)
            self.assertIn("PlayResY: 1920", ass_text)
            self.assertIn("HELLO", ass_text)
            self.assertIn("THOUGHT.", ass_text)
            self.assertNotIn("RETAKE", ass_text)

    def test_fmt_ass_time_rollover(self) -> None:
        self.assertEqual(fmt_ass_time(0.0), "0:00:00.00")
        self.assertEqual(fmt_ass_time(59.999), "0:01:00.00")
        self.assertEqual(fmt_ass_time(3661.25), "1:01:01.25")

    def test_filler_word_detection_and_post_cut_youtube_chapters(self) -> None:
        clips = [
            {
                "words": [
                    {"word": "Um,", "start": 0.1, "end": 0.3, "raw_seg": 0},
                    {"word": "you", "start": 0.4, "end": 0.5, "raw_seg": 0},
                    {"word": "know,", "start": 0.5, "end": 0.8, "raw_seg": 0},
                    {"word": "it", "start": 0.9, "end": 1.0, "raw_seg": 0},
                    {"word": "works.", "start": 1.0, "end": 1.3, "raw_seg": 0},
                ]
            }
        ]
        flags = detect_filler_words(clips, ["um", "you know"])
        self.assertEqual([f["filler"] for f in flags], ["um", "you know"])

        plan = {
            "seg_time_map": {
                "0": {"start": 0.06, "end": 12.0},
                "5": {"start": 65.4, "end": 90.0},
                "12": {"start": 140.0, "end": 180.0},
            }
        }
        # Segment 4 was dropped; chapter marker on 4 snaps cleanly to kept segment 5 (01:05)
        chapters = build_youtube_chapters(plan, [(0, "Intro"), (4, "Live Demo"), (12, "Wrap")])
        self.assertEqual(chapters.splitlines(), ["00:00 Intro", "01:05 Live Demo", "02:20 Wrap"])


if __name__ == "__main__":
    unittest.main()
