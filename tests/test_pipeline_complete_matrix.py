from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai_df3
import audio_metrics
import pipeline


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _synth_wav(path: Path, expr: str, *, duration: float = 2.0, sr: int = 48000, codec: str = "pcm_s24le") -> None:
    subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", f"aevalsrc='{expr}':s={sr}:c=stereo:d={duration}",
            "-c:a", codec, str(path),
        ],
        check=True,
        capture_output=True,
    )


class TestPipelineCompleteMatrix(unittest.TestCase):
    def test_audio_metrics_full_suite_and_corrupt_flac(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wav = td_p / "dynamic_24.wav"
            _synth_wav(
                wav,
                "between(t,0.4,1.6)*(0.45*sin(2*PI*440*t)+0.15*sin(2*PI*1200*t))",
                duration=2.0,
                codec="pcm_s24le",
            )
            info = audio_metrics.inspect_audio(wav)
            self.assertEqual(info["sample_rate"], 48000)
            self.assertEqual(info["channels"], 2)
            self.assertAlmostEqual(float(info["duration"]), 2.0, delta=0.1)

            sig = audio_metrics.analyze_signal(wav, duration=info["duration"], channels=2)
            self.assertIn("integrated_lufs", sig)
            self.assertIn("true_peak_db", sig)

            eff_bits, eff_desc = audio_metrics.detect_effective_bit_depth(wav, 24, duration=2.0)
            self.assertIsInstance(eff_bits, int)
            self.assertGreaterEqual(eff_bits, 8)
            self.assertIsInstance(eff_desc, str)

            dr_val, dr_lbl = audio_metrics.compute_dr14(wav, duration=2.0)
            self.assertGreaterEqual(dr_val, 0)
            self.assertIn("DR", dr_lbl)

            fmt_text = audio_metrics.format_audio_inspection(wav)
            self.assertIn("dynamic_24.wav", fmt_text)
            self.assertIn("48000", fmt_text)

            flac_ok = pipeline.upsample_to_flac(wav, output_dir=td_p / "out", sample_rate=48000, clean="off", output_format="flac16")
            self.assertIsNotNone(flac_ok)
            assert flac_ok is not None
            self.assertTrue(audio_metrics.verify_flac_integrity(flac_ok)[0])

            corrupt = td_p / "corrupt.flac"
            corrupt.write_bytes(b"not a real flac stream at all 1234567890")
            self.assertFalse(audio_metrics.verify_flac_integrity(corrupt)[0])

    def test_pipeline_collection_and_runtime_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sub = td_p / "album"
            sub.mkdir()
            wav = sub / "01.wav"
            _synth_wav(wav, "0.2*sin(2*PI*440*t)", duration=0.5)
            (sub / "notes.txt").write_text("ignore", encoding="utf-8")
            (sub / "cover.jpg").write_bytes(b"\xff\xd8\xff")

            files = pipeline.collect_audio_files([td_p])
            self.assertEqual(files, [wav.resolve()])

            entries = pipeline.collect_audio_entries([td_p])
            self.assertEqual(entries, [(wav.resolve(), td_p.resolve())])

            with self.assertRaises(FileNotFoundError):
                pipeline.collect_audio_files([td_p / "does_not_exist"])

            self.assertIsInstance(pipeline.detect_soxr_support(), bool)
            ai_flt = pipeline.build_ai_denoise_filter(0.85)
            self.assertTrue(ai_flt is None or "arnndn=" in ai_flt)
            summary = pipeline.get_ai_runtime_summary()
            self.assertIsInstance(summary, str)
            self.assertGreater(len(summary), 0)

    def test_pipeline_all_dsp_clean_modes_real_ffmpeg(self) -> None:
        modes = ("off", "music", "dj", "master", "enhance", "hiss", "voice", "vinyl", "ai", "deep", "ultra_clean")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "noisy_hum.wav"
            _synth_wav(
                src,
                "between(t,0.3,1.7)*(0.35*sin(2*PI*440*t))+0.04*sin(2*PI*50*t)+0.05*(random(0)-0.5)",
                duration=2.0,
            )
            with patch.object(ai_df3, "is_available", return_value=False):
                for mode in modes:
                    out_dir = td_p / f"out_{mode}"
                    notes: list[str] = []
                    dest = pipeline.upsample_to_flac(
                        src,
                        output_dir=out_dir,
                        sample_rate=48000,
                        clean=mode,
                        output_format="flac16",
                        info_out=notes,
                    )
                    self.assertIsNotNone(dest, f"mode={mode} returned None")
                    assert dest is not None
                    self.assertTrue(dest.is_file(), f"mode={mode} missing output")
                    self.assertTrue(audio_metrics.verify_flac_integrity(dest)[0], f"mode={mode} failed flac integrity")
                    info = audio_metrics.inspect_audio(dest)
                    self.assertGreater(float(info["duration"]), 1.2, f"mode={mode} truncated")
                    sig = audio_metrics.analyze_signal(dest, duration=info["duration"], channels=info["channels"])
                    if mode in ("ultra_clean", "deep", "hiss"):
                        self.assertLessEqual(float(sig["true_peak_db"]), -0.3, f"mode={mode} peak too high")

    def test_pipeline_flags_resume_overwrite_cancel_trim_reference_and_combo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wav = td_p / "padded.wav"
            ref = td_p / "ref.wav"
            _synth_wav(wav, "between(t,0.8,1.6)*0.3*sin(2*PI*440*t)", duration=2.4)
            _synth_wav(ref, "0.25*sin(2*PI*440*t)+0.15*sin(2*PI*3000*t)", duration=2.4)
            out_dir = td_p / "out"

            dest1 = pipeline.upsample_to_flac(wav, output_dir=out_dir, sample_rate=48000, clean="off")
            self.assertIsNotNone(dest1)

            with self.assertRaises(FileExistsError):
                pipeline.upsample_to_flac(wav, output_dir=out_dir, sample_rate=48000, clean="off", overwrite=False, skip_existing=False)

            skipped = pipeline.upsample_to_flac(wav, output_dir=out_dir, sample_rate=48000, clean="off", skip_existing=True)
            self.assertIsNone(skipped)

            overwritten = pipeline.upsample_to_flac(wav, output_dir=out_dir, sample_rate=48000, clean="off", overwrite=True)
            self.assertIsNotNone(overwritten)

            ev = threading.Event()
            ev.set()
            with self.assertRaises(InterruptedError):
                pipeline.upsample_to_flac(wav, output_dir=out_dir, cancel_event=ev, overwrite=True)

            with self.assertRaises(ValueError):
                pipeline.upsample_to_flac(wav, output_dir=out_dir, clean="invalid_mode")
            with self.assertRaises(ValueError):
                pipeline.upsample_to_flac(wav, output_dir=out_dir, output_format="bad_fmt")
            bad_ext = td_p / "not_audio.txt"
            bad_ext.write_text("hi", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.upsample_to_flac(bad_ext, output_dir=out_dir)
            with self.assertRaises(FileNotFoundError):
                pipeline.upsample_to_flac(td_p / "missing.wav", output_dir=out_dir)

            # Trim silence test
            trim_dir = td_p / "trim"
            dest_trim = pipeline.upsample_to_flac(wav, output_dir=trim_dir, sample_rate=48000, clean="off", trim_silence=True)
            self.assertIsNotNone(dest_trim)
            assert dest_trim is not None
            self.assertLess(float(audio_metrics.inspect_audio(dest_trim)["duration"]), 1.8)

            # Reference + combined smart automation options
            combo_dir = td_p / "combo"
            combo_notes: list[str] = []
            dest_combo = pipeline.upsample_to_flac(
                wav,
                output_dir=combo_dir,
                sample_rate=48000,
                clean="music",
                output_format="flac24",
                normalize=True,
                target_lufs=-14.0,
                reference=ref,
                auto_fade=True,
                auto_declip=True,
                auto_dehum=True,
                auto_stereo_fix=True,
                auto_monobass=True,
                podcast_polish=True,
                analog_warmth="subtle",
                ultra_smooth=True,
                info_out=combo_notes,
            )
            self.assertIsNotNone(dest_combo)
            assert dest_combo is not None
            self.assertTrue(audio_metrics.verify_flac_integrity(dest_combo)[0])
            self.assertTrue(any("UltraSmooth" in n for n in combo_notes))


if __name__ == "__main__":
    unittest.main()
