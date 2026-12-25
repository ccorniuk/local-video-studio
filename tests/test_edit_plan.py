"""Unit tests for pure-stdlib RMS-valley edit planning, word normalization, and ASS captions."""

from __future__ import annotations

import array
import json
import math
import tempfile
import unittest
import wave
from pathlib import Path

from local_video_studio.config import BrandTheme, StudioConfig
from local_video_studio.edit_plan import (
    _parse_ass_time,
    _refine_word_onset,
    adjust_ass_speed,
    build_ass_subtitles,
    build_youtube_chapters,
    create_edit_plan,
    detect_filler_words,
    find_safe_head_cut,
    find_safe_tail_cut,
    fmt_ass_time,
    load_edit_plan,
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

    def test_fault_18_recovers_252_early_whisper_onsets_without_clipping(self) -> None:
        sr = 16000
        n_pauses = 252
        word_dur = 0.40
        true_pause = 0.80
        early_bias = 0.48
        step_sec = word_dur + true_pause
        total_dur = 0.5 + (n_pauses + 1) * step_sec

        samples = array.array("h", [0] * int(total_dur * sr))
        words = []
        true_starts = []
        for i in range(n_pauses + 1):
            t0 = 0.5 + i * step_sec
            t1 = t0 + word_dur
            true_starts.append(t0)
            s0, s1 = int(t0 * sr), int(t1 * sr)
            for s in range(s0, min(s1, len(samples))):
                samples[s] = int(12000 * math.sin(2.0 * math.pi * 440.0 * (s / sr)))
            w_start = t0 - early_bias if i > 0 else t0
            words.append({"word": f"word{i}", "start": round(w_start, 3), "end": round(t1, 3)})

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "pauses.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            rms, bin_sec, dur = load_wav_rms(wav_path, win_ms=20)
            transcript = {
                "input": "dummy.mp4",
                "segments": [{"start": 0.5, "end": total_dur, "text": "sim", "words": words}],
            }
            plan, _ = create_edit_plan(transcript, rms, bin_sec, dur, mode="9x16", config=StudioConfig())
            self.assertEqual(plan["num_clips"], n_pauses + 1)
            for idx, clip in enumerate(plan["clips"]):
                # Clip head must never clip past actual speech onset
                self.assertLessEqual(clip["fs"] / 30.0, true_starts[idx] + 0.001)

        # Direct find_safe_head_cut with t_word_end also refines early onset
        rms_flat = [0.001] * 25 + [0.3] * 25  # silence 0.0..0.50s, speech 0.50..1.00s
        refined = _refine_word_onset(0.02, 0.90, rms_flat, 0.02, noise_floor=0.001)
        self.assertGreaterEqual(refined, 0.45)
        self.assertLessEqual(refined, 0.50)
        head_cut = find_safe_head_cut(0.02, 0.0, rms_flat, 0.02, t_word_end=0.90)
        self.assertGreaterEqual(head_cut, 0.25)

    def test_refine_word_onset_preserves_short_and_unvoiced_starts(self) -> None:
        # Short word <= 0.25s untouched
        rms = [0.001] * 50
        self.assertEqual(_refine_word_onset(0.10, 0.30, rms, 0.02, noise_floor=0.001), 0.10)
        # Completely silent word untouched
        self.assertEqual(_refine_word_onset(0.10, 0.80, rms, 0.02, noise_floor=0.001), 0.10)
        # Soft unvoiced consonant (0.18 of peak) kept intact
        rms_soft = [0.054] * 4 + [0.30] * 16  # 0.08s soft onset + 0.32s vowel
        self.assertEqual(_refine_word_onset(0.0, 0.40, rms_soft, 0.02, noise_floor=0.001), 0.0)

    def test_find_safe_tail_cut_is_last_preserves_final_word(self) -> None:
        rms = [0.01] * 300
        # Final word ends at 5.95s in a 6.00s file: must NOT clip back to 5.92s
        tail_last = find_safe_tail_cut(5.95, 6.00, rms, 0.02, is_last=True)
        self.assertGreaterEqual(tail_last, 5.95)
        self.assertLessEqual(tail_last, 6.00)

    def test_overlapping_clips_and_out_words_clamped_and_zero_clips_error(self) -> None:
        rms = [0.2] * 100
        with self.assertRaises(ValueError):
            load_wav_rms(Path("unused.wav"), win_ms=0)

        # Force empty clips via total_dur = 0.0 -> max_frame = 0
        transcript = {
            "input": "raw.mp4",
            "segments": [{"start": 0.0, "end": 0.5, "text": "hi", "words": [{"word": "hi", "start": 0.0, "end": 0.5}]}],
        }
        with self.assertRaisesRegex(ValueError, "0 clips"):
            create_edit_plan(transcript, rms, 0.02, 0.0, mode="16x9", config=StudioConfig())

        # Word extending past clip end is clamped strictly inside [out_start, out_end]
        transcript_long = {
            "input": "raw.mp4",
            "segments": [{"start": 0.5, "end": 1.0, "text": "hi", "words": [{"word": "hi", "start": 0.5, "end": 5.0}]}],
        }
        plan, _ = create_edit_plan(transcript_long, rms, 0.02, 1.0, mode="16x9", config=StudioConfig())
        for c in plan["clips"]:
            for w in c["words"]:
                self.assertGreaterEqual(w["start"], c["out_start"])
                self.assertLessEqual(w["end"], c["out_end"])
                self.assertLessEqual(w["start"], w["end"])

    def test_ass_escaping_overlap_capping_and_speed_adjustment(self) -> None:
        theme = BrandTheme(caption_font="My,Font\r\nName")
        clips = [
            {
                "words": [
                    {"word": "hello\\Nworld\r\n", "start": 0.0, "end": 0.02, "raw_seg": 0},
                    {"word": "{tag}next", "start": 0.02, "end": 0.5, "raw_seg": 0},
                ]
            }
        ]
        ass = build_ass_subtitles(clips, 0.40, "16x9", theme)
        self.assertIn("Style: Cap,My Font Name,", ass)
        dialogues = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]
        self.assertEqual(len(dialogues), 2)
        self.assertNotIn("\\N", dialogues[0])
        self.assertNotIn("{tag}", dialogues[1].upper())
        # First dialogue must not end after second dialogue starts
        end0 = _parse_ass_time(dialogues[0].split(",", 9)[2])
        start1 = _parse_ass_time(dialogues[1].split(",", 9)[1])
        self.assertLessEqual(end0, start1)

        spd_ass = adjust_ass_speed(ass, 2.0)
        spd_dialogues = [ln for ln in spd_ass.splitlines() if ln.startswith("Dialogue:")]
        self.assertAlmostEqual(_parse_ass_time(spd_dialogues[1].split(",", 9)[1]), start1 / 2.0, places=2)
        with self.assertRaises(ValueError):
            adjust_ass_speed(ass, 0.0)
        with self.assertRaises(ValueError):
            adjust_ass_speed(ass, math.nan)

    def test_load_edit_plan_mode_scoping_and_legacy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_edit_plan(work, "16x9")

            # Legacy edit_plan.json with matching mode works; mismatched mode raises ValueError
            (work / "edit_plan.json").write_text(json.dumps({"mode": "9x16", "clips": []}), encoding="utf-8")
            self.assertEqual(load_edit_plan(work, "9x16")["mode"], "9x16")
            with self.assertRaises(ValueError):
                load_edit_plan(work, "16x9")

            # Mode-scoped file takes precedence
            (work / "edit_plan_16x9.json").write_text(json.dumps({"mode": "16x9", "clips": [{"fs": 0, "fe": 1}]}), encoding="utf-8")
            self.assertEqual(load_edit_plan(work, "16x9")["mode"], "16x9")


if __name__ == "__main__":
    unittest.main()
