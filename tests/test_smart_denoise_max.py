from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import audio_metrics
import pipeline
import smart_denoise_max
import smart_recipes


def _make_wav(path: Path, *, noisy: bool = False, duration: float = 2.5) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("ffmpeg not available")
    # Signal has quiet intro/tail (0..0.6s and 1.6..2.5s) + 440Hz tone in 0.6..1.6s
    # so 10th-percentile frame RMS measures the true noise floor.
    tone = f"between(t,0.6,1.6)*0.35*sin(2*PI*440*t)"
    if noisy:
        src_expr = f"aevalsrc='{tone}+0.06*(random(0)-0.5)':s=48000:c=stereo:d={duration}"
    else:
        src_expr = f"aevalsrc='{tone}':s=48000:c=stereo:d={duration}"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-y", "-f", "lavfi", "-i", src_expr, str(path)],
        check=True,
        capture_output=True,
    )


class TestSmartDenoiseMax(unittest.TestCase):
    def test_analyze_noise_profile_clean_vs_noisy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_wav = Path(td) / "clean.wav"
            noisy_wav = Path(td) / "noisy.wav"
            _make_wav(clean_wav, noisy=False, duration=2.0)
            _make_wav(noisy_wav, noisy=True, duration=2.0)

            p_clean = smart_denoise_max.analyze_noise_profile(clean_wav)
            p_noisy = smart_denoise_max.analyze_noise_profile(noisy_wav)

            self.assertGreater(p_noisy["noise_floor_db"], p_clean["noise_floor_db"] + 15.0)
            self.assertIn(p_noisy["tier"], ("HEAVY", "EXTREME"))
            self.assertGreater(p_noisy["recommended_df3_atten_db"], p_clean["recommended_df3_atten_db"])

    def test_build_ultra_smooth_denoise_filters_all_tiers(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not available")
        for tier in ("CLEAN", "LIGHT", "MODERATE", "HEAVY", "EXTREME"):
            flts = smart_denoise_max.build_ultra_smooth_denoise_filters(
                {"tier": tier, "hiss_db": -35.0},
                strength="max",
                preserve_air=True,
                skip_primary_ai=False,
            )
            self.assertTrue(len(flts) >= 3)
            r = subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", "-af", ",".join(flts), "-f", "null", "-"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, f"tier={tier} failed: {r.stderr}")

        flts_ai = smart_denoise_max.build_ultra_smooth_denoise_filters(
            {"tier": "HEAVY", "hiss_db": -32.0},
            strength="max",
            skip_primary_ai=True,
        )
        self.assertTrue(any("soft-knee=6" in f for f in flts_ai))
        r_ai = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", "-af", ",".join(flts_ai), "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_ai.returncode, 0, r_ai.stderr)

    def test_build_ultra_smooth_resample_filter_soxr_and_swr(self) -> None:
        f_soxr16 = smart_denoise_max.build_ultra_smooth_resample_filter(48000, "flac16", True, ultra_smooth=True)
        self.assertIn("resampler=soxr:precision=33", f_soxr16)
        self.assertIn("dither_method=shibata", f_soxr16)

        f_swr96 = smart_denoise_max.build_ultra_smooth_resample_filter(96000, "flac16", False, ultra_smooth=True)
        self.assertIn("filter_size=128", f_swr96)
        self.assertIn("kaiser_beta=14", f_swr96)
        self.assertIn("dither_method=triangular_hp", f_swr96)

        f_swr24 = smart_denoise_max.build_ultra_smooth_resample_filter(48000, "flac24", False, ultra_smooth=True)
        self.assertNotIn("osf=s16", f_swr24)

    def test_smooth_crossfade_arrays_unity_and_endpoints(self) -> None:
        ones_a = np.ones((2, 64), dtype=np.float32)
        ones_b = np.ones((2, 64), dtype=np.float32)
        blended_ones = smart_denoise_max.smooth_crossfade_arrays(ones_a, ones_b)
        self.assertEqual(blended_ones.shape, (2, 64))
        self.assertTrue(np.allclose(blended_ones, 1.0, atol=1e-5))

        a = np.zeros(32, dtype=np.float32)
        b = np.ones(32, dtype=np.float32)
        blended_ramp = smart_denoise_max.smooth_crossfade_arrays(a, b)
        self.assertAlmostEqual(float(blended_ramp[0]), 0.0, places=5)
        self.assertAlmostEqual(float(blended_ramp[-1]), 1.0, places=5)
        self.assertTrue(np.all(np.diff(blended_ramp) >= -1e-6))

    def test_pipeline_ultra_clean_and_ultra_smooth_real_ffmpeg(self) -> None:
        import ai_df3

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            noisy_wav = td_p / "noisy_input.wav"
            _make_wav(noisy_wav, noisy=True, duration=2.5)
            in_prof = smart_denoise_max.analyze_noise_profile(noisy_wav)

            out_uc_dir = td_p / "out_uc"
            notes_uc: list[str] = []
            with patch.object(ai_df3, "is_available", return_value=False):
                dest_uc = pipeline.upsample_to_flac(
                    noisy_wav,
                    output_dir=out_uc_dir,
                    sample_rate=48000,
                    clean="ultra_clean",
                    output_format="flac24",
                    info_out=notes_uc,
                )
            self.assertIsNotNone(dest_uc)
            assert dest_uc is not None
            self.assertTrue(dest_uc.is_file())
            self.assertTrue(audio_metrics.verify_flac_integrity(dest_uc))
            self.assertTrue(any("UltraClean(" in n for n in notes_uc))

            out_prof = smart_denoise_max.analyze_noise_profile(dest_uc)
            self.assertLess(out_prof["noise_floor_db"], in_prof["noise_floor_db"] - 4.0)
            stats_uc = audio_metrics.analyze_signal(dest_uc)
            self.assertLessEqual(float(stats_uc["true_peak_db"]), -0.5)

            out_us_dir = td_p / "out_us"
            notes_us: list[str] = []
            dest_us = pipeline.upsample_to_flac(
                noisy_wav,
                output_dir=out_us_dir,
                sample_rate=48000,
                clean="music",
                output_format="flac16",
                ultra_smooth=True,
                info_out=notes_us,
            )
            self.assertIsNotNone(dest_us)
            assert dest_us is not None
            self.assertTrue(audio_metrics.verify_flac_integrity(dest_us))
            self.assertTrue(any("UltraSmooth" in n for n in notes_us))

    def test_cli_ultra_smooth_and_recipe_wiring(self) -> None:
        r = subprocess.run(
            [sys.executable, str(ROOT / "upsample.py"), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("--ultra-smooth", r.stdout)
        self.assertIn("ultra_clean", r.stdout)

        payload, _ = smart_recipes.get_recipe_payload("overnight_hires_master")
        self.assertTrue(payload["ultra_smooth"])
        cmd = smart_recipes.build_cli_command_from_settings(payload, ["song.mp3"])
        self.assertIn("--ultra-smooth", cmd)

    def test_gui_ultra_smooth_and_async_loader(self) -> None:
        import tkinter as tk
        from ui.app import UpsampleApp

        try:
            app = UpsampleApp()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        try:
            app.withdraw()
            app._apply_quick_preset("mp3_restore")
            self.assertTrue(app.ultra_smooth_var.get())
            app._apply_quick_preset("album_hifi")
            self.assertFalse(app.ultra_smooth_var.get())

            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / "async_sample.wav"
                _make_wav(wav, noisy=False, duration=0.5)
                app._clear()
                app._add_paths_async([wav])
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not app.files:
                    app.update()
                    time.sleep(0.02)
                self.assertEqual(len(app.files), 1)
                self.assertEqual(app.files[0].name, "async_sample.wav")
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main()
