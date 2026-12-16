"""Unit tests for Wave 14 Mega Automation Pack."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
for _p in (str(ROOT_DIR), str(CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline
import smart_declip
import smart_grader
import smart_hum
import smart_lrc_sync
import smart_organizer
import smart_podcast
import smart_profiles
import smart_triggers


def _write_wave_segments(
    path: Path,
    segments: list[tuple[float, float, float]],
    *,
    sr: int = 44100,
    clamp_val: int = 32767,
) -> None:
    """Write stereo 16-bit WAV from list of (duration_sec, freq_hz, amp)."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for dur_s, freq_hz, amp in segments:
            n = int(sr * dur_s)
            for i in range(n):
                if amp == 0.0:
                    v = 0
                else:
                    v = int(amp * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
                v = max(-clamp_val, min(clamp_val, v))
                frames += struct.pack("<hh", v, v)
        wf.writeframes(bytes(frames))


class Wave14AutomationTests(unittest.TestCase):
    def test_smart_podcast_pause_analysis_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "podcast.wav"
            _write_wave_segments(wav_p, [(0.6, 300.0, 12000.0), (1.5, 0.0, 0.0), (0.6, 300.0, 12000.0)])
            info = smart_podcast.analyze_speech_pauses(wav_p, min_pause_sec=1.0)
            self.assertGreaterEqual(info["pause_count"], 1)
            self.assertGreater(info["total_pause_sec"], 1.0)
            self.assertGreater(info["estimated_saved_sec"], 0.5)

        flts = smart_podcast.build_podcast_polish_filters()
        joined = ",".join(flts)
        self.assertIn("highpass=f=75", joined)
        self.assertIn("silenceremove=", joined)
        self.assertIn("speechnorm=", joined)

    def test_smart_hum_detect_50hz_and_notch_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "hum50.wav"
            _write_wave_segments(wav_p, [(1.5, 50.0, 18000.0)])
            res = smart_hum.detect_mains_hum(wav_p)
            self.assertTrue(res["has_hum"])
            self.assertEqual(res["hum_hz"], 50)
            self.assertEqual(res["harmonics"], [50, 100, 150])

            flts = smart_hum.build_hum_notch_filters(res)
            self.assertEqual(len(flts), 3)
            self.assertIn("equalizer=f=50:", flts[0])

    def test_smart_declip_detect_hard_clipping_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clipped_p = root / "clipped.wav"
            clean_p = root / "clean.wav"
            # Large amplitude clamped at 32767 creates sustained flat-top runs
            _write_wave_segments(clipped_p, [(0.6, 200.0, 65000.0)])
            _write_wave_segments(clean_p, [(0.6, 200.0, 10000.0)])

            c_info = smart_declip.detect_hard_clipping(clipped_p)
            self.assertTrue(c_info["needs_declip"])
            self.assertGreater(c_info["clipped_runs"], 10)
            self.assertEqual(c_info["severity"], "HEAVY")

            ok_info = smart_declip.detect_hard_clipping(clean_p)
            self.assertFalse(ok_info["needs_declip"])
            self.assertEqual(ok_info["severity"], "NONE")

            self.assertEqual(smart_declip.build_declip_filters(c_info), ["volume=-2.5dB", "adeclip"])
            self.assertEqual(smart_declip.build_declip_filters(ok_info), [])

    def test_smart_grader_scores_and_batch_report(self) -> None:
        hi = smart_grader.grade_audio_quality(
            Path("master.flac"),
            metrics={"true_peak_dbtp": -1.2, "dr14": 12.0, "lra_lu": 8.0, "sample_rate": 96000, "codec": "flac"},
        )
        self.assertGreaterEqual(hi["score"], 92)
        self.assertEqual(hi["grade"], "A+")

        lo = smart_grader.grade_audio_quality(
            Path("crushed.mp3"),
            metrics={
                "true_peak_dbtp": 0.4,
                "dr14": 3.0,
                "lra_lu": 1.5,
                "needs_declip": True,
                "is_inverted": True,
                "sample_rate": 44100,
                "codec": "mp3",
                "bit_rate": 128000,
            },
        )
        self.assertLess(lo["score"], 50)
        self.assertEqual(lo["grade"], "F")
        self.assertGreaterEqual(len(lo["recommendations"]), 3)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "test.wav"
            _write_wave_segments(wav_p, [(0.6, 440.0, 12000.0)])
            items, rep = smart_grader.grade_batch_report([wav_p])
            self.assertEqual(len(items), 1)
            self.assertIn("Chấm điểm chất lượng Master", rep)

    def test_smart_organizer_plan_apply_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "Artist A - Song 1.wav"
            f2 = root / "Artist B - Song 2.wav"
            f1.write_bytes(b"wav1")
            f2.write_bytes(b"wav2")

            plan = smart_organizer.plan_library_organization(root, root, template="flat_clean")
            self.assertEqual(len(plan), 0)  # already "Artist A - Song 1.wav"

            sub = root / "messy"
            sub.mkdir()
            m1 = sub / "Artist A - Song 1.wav"
            m2 = sub / "Artist B - Song 2.wav"
            m1.write_bytes(b"wav1")
            m2.write_bytes(b"wav2")

            plan2 = smart_organizer.plan_library_organization(sub, root / "clean", template="flat_clean")
            self.assertEqual(len(plan2), 2)
            journal_p = root / "organize_undo.json"
            res = smart_organizer.apply_library_organization(plan2, dry_run=False, journal_path=journal_p)
            self.assertEqual(res["moved"], 2)
            self.assertFalse(m1.exists())
            self.assertTrue((root / "clean" / "Artist A - Song 1.wav").is_file())

            undo_res = smart_organizer.undo_library_organization(journal_p)
            self.assertEqual(undo_res["restored"], 2)
            self.assertTrue(m1.is_file())
            self.assertTrue(m2.is_file())

    def test_smart_triggers_evaluate_predicates(self) -> None:
        m_qa = smart_triggers.evaluate_triggers("track_done", {"qa_status": "FAIL", "duration_sec": 1200})
        actions = {t["action"] for t in m_qa}
        self.assertIn("quarantine", actions)
        self.assertIn("auto_chapters", actions)

        m_grade = smart_triggers.evaluate_triggers("track_done", {"grade": "D"})
        self.assertEqual([t["action"] for t in m_grade], ["flag_review"])

        m_batch = smart_triggers.evaluate_triggers("batch_done", {"err_count": 2})
        self.assertEqual([t["action"] for t in m_batch], ["webhook"])

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "triggers.json"
            smart_triggers.save_triggers(smart_triggers.DEFAULT_TRIGGERS, tp)
            loaded = smart_triggers.load_triggers(tp)
            self.assertEqual(len(loaded), len(smart_triggers.DEFAULT_TRIGGERS))

    def test_smart_lrc_sync_shift_and_leading_silence(self) -> None:
        sample = "[ti:Test]\n[00:02.00][00:10.50]Chorus line\n[00:01.00]Early line\n"
        fwd = smart_lrc_sync.shift_lrc_timestamps(sample, 2.5)
        self.assertIn("[ti:Test]", fwd)
        self.assertIn("[00:04.50][00:13.00]Chorus line", fwd)
        self.assertIn("[00:03.50]Early line", fwd)

        bwd = smart_lrc_sync.shift_lrc_timestamps(sample, -5.0)
        self.assertIn("[00:00.00][00:05.50]Chorus line", bwd)
        self.assertIn("[00:00.00]Early line", bwd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lrc_p = root / "song.lrc"
            lrc_p.write_text(sample, encoding="utf-8")
            mods = smart_lrc_sync.batch_shift_lrc_folder(root, 1.0)
            self.assertEqual(len(mods), 1)
            self.assertIn("[00:03.00]", lrc_p.read_text(encoding="utf-8"))

            sil_wav = root / "lead_sil.wav"
            _write_wave_segments(sil_wav, [(1.0, 0.0, 0.0), (0.5, 440.0, 15000.0)])
            lead = smart_lrc_sync.detect_leading_silence_sec(sil_wav)
            self.assertGreaterEqual(lead, 0.9)
            self.assertLessEqual(lead, 1.15)

    def test_smart_profiles_diff_validate_synth_pipeline_and_cli(self) -> None:
        diffs = smart_profiles.diff_profiles({"qa": True, "rate": "48000 Hz"}, {"qa": False, "rate": "48000 Hz"})
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["key"], "qa")

        ok_v, errs_v = smart_profiles.validate_profile({"qa": True, "theme": "dark", "rate": "48000 Hz"})
        self.assertTrue(ok_v, errs_v)
        bad_v, _ = smart_profiles.validate_profile({"qa": "not_bool", "theme": "neon"})
        self.assertFalse(bad_v)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "clipped_hum_pod.wav"
            _write_wave_segments(wav_p, [(0.6, 50.0, 65000.0), (0.4, 300.0, 10000.0)])

            prof, reason = smart_profiles.synthesize_profile_from_folder(root)
            self.assertIn("qa", prof)
            self.assertTrue(len(reason) > 0)

            notes: list[str] = []
            dest = pipeline.upsample_to_flac(
                wav_p,
                output_dir=root / "out",
                sample_rate=48000,
                clean="off",
                output_format="flac16",
                info_out=notes,
                auto_declip=True,
                auto_dehum=True,
                podcast_polish=True,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            joined = " ".join(notes)
            self.assertIn("DeClip(", joined)
            self.assertIn("DeHum(50Hz)", joined)
            self.assertIn("PodcastPolish", joined)

            res_cli = subprocess.run(
                [sys.executable, str(ROOT_DIR / "upsample.py"), "--grade-quality", str(wav_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)
            self.assertIn("Chấm điểm chất lượng Master", res_cli.stdout)


if __name__ == "__main__":
    unittest.main()
