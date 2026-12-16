from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai_apollo
import ai_cover_sr
import ai_df3
import ai_matchref
import ai_musical
import ai_quality
import ai_sr
import ai_stem
import ai_tagger
import ai_whisper
import audio_metrics
import spectrum_view
import verify_models


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _synth_wav(path: Path, expr: str, *, duration: float = 2.5, sr: int = 48000) -> None:
    subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi", "-i", f"aevalsrc='{expr}':s={sr}:c=stereo:d={duration}", str(path)],
        check=True,
        capture_output=True,
    )


class TestUncoveredAIAndViews(unittest.TestCase):
    def test_ai_matchref_real_fir_and_ffmpeg_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "src_warm.wav"
            ref = td_p / "ref_bright.wav"
            _synth_wav(src, "0.35*sin(2*PI*300*t)", duration=3.0)
            _synth_wav(ref, "0.25*sin(2*PI*300*t)+0.25*sin(2*PI*6000*t)", duration=3.0)

            res = ai_matchref.compute_reference_match(src, ref, duration_sec=3.0)
            self.assertIn("fir_filter", res)
            self.assertIn("slev", res)
            self.assertIn("gain_db", res)
            self.assertIn("note", res)

            proc = subprocess.run(
                [_ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.3", "-af", res["fir_filter"], "-f", "null", "-"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            with self.assertRaises(FileNotFoundError):
                ai_matchref.compute_reference_match(src, td_p / "missing_ref.wav", duration_sec=3.0)

    def test_ai_musical_ir_generation_and_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plate_wav = ai_musical.generate_vocal_plate_ir(td_p / "plate.wav")
            room_wav = ai_musical.generate_room_ambience_ir(td_p / "room.wav")

            for ir_path in (plate_wav, room_wav):
                self.assertTrue(ir_path.is_file())
                info = audio_metrics.inspect_audio(ir_path)
                self.assertEqual(info["sample_rate"], 48000)
                self.assertEqual(info["channels"], 2)
                sig = audio_metrics.analyze_signal(ir_path)
                self.assertLessEqual(float(sig["true_peak_db"]), 0.1)

            prof_ballad = ai_musical.compute_musical_profile(
                {"is_classical_tag": False, "is_speech_tag": False, "is_edm_tag": False, "crest_db": 10.0, "phase_corr": 0.8},
                channels=2,
                duration_sec=180.0,
                has_stem_ai=True,
                auto_plan={"genre": "pop"},
            )
            self.assertIn("enabled", prof_ballad)
            self.assertTrue(prof_ballad["enabled"])

            prof_speech = ai_musical.compute_musical_profile(
                {"is_classical_tag": False, "is_speech_tag": True, "is_edm_tag": False},
                channels=1,
                duration_sec=60.0,
                has_stem_ai=False,
                auto_plan={"genre": "speech"},
            )
            self.assertFalse(prof_speech["enabled"])

    def test_spectrum_view_compute_and_ppm_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "spec_test.wav"
            _synth_wav(wav, "0.4*sin(2*PI*440*t)+0.2*sin(2*PI*4000*t)", duration=2.0)

            res = spectrum_view.compute_spectrum(wav, n_fft=4096)
            self.assertEqual(res["sr"], 48000)
            self.assertEqual(res["name"], "spec_test.wav")
            freqs = np.asarray(res["freqs"])
            db = np.asarray(res["db"])
            self.assertEqual(freqs.shape, db.shape)
            e_440 = float(np.max(db[(freqs >= 380) & (freqs <= 500)]))
            e_12k = float(np.mean(db[(freqs >= 11000) & (freqs <= 13000)]))
            self.assertGreater(e_440, e_12k + 20.0)

            ppm = spectrum_view._render_magma_ppm(np.full((16, 16), -40.0, dtype=np.float32), 32, 16)
            self.assertTrue(ppm.startswith(b"P6 32 16 255\n"))
            self.assertTrue(callable(spectrum_view.open_spectrum_window))

    def test_verify_models_pass_nan_and_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dummy_onnx = Path(td) / "dummy.onnx"
            dummy_onnx.write_bytes(b"ONNX")
            feed = {"x": np.zeros((1, 4), dtype=np.float32)}

            sess_ok = MagicMock()
            sess_ok.get_providers.return_value = ["CPUExecutionProvider"]
            sess_ok.run.return_value = [np.zeros((1, 4), dtype=np.float32)]
            with patch.object(verify_models, "create_ort_session", return_value=sess_ok):
                accel, size_mb, dt_ms = verify_models.verify_single_model(dummy_onnx, feed, [(1, 4)])
            self.assertTrue(isinstance(accel, str) and len(accel) > 0)
            self.assertGreaterEqual(size_mb, 0.0)
            self.assertGreaterEqual(dt_ms, 0.0)

            sess_nan = MagicMock()
            sess_nan.get_providers.return_value = ["CPUExecutionProvider"]
            sess_nan.run.return_value = [np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32)]
            with patch.object(verify_models, "create_ort_session", return_value=sess_nan):
                with self.assertRaisesRegex(RuntimeError, "NaN/Inf"):
                    verify_models.verify_single_model(dummy_onnx, feed, [(1, 4)])

            sess_bad_shape = MagicMock()
            sess_bad_shape.get_providers.return_value = ["CPUExecutionProvider"]
            sess_bad_shape.run.return_value = [np.zeros((1, 8), dtype=np.float32)]
            with patch.object(verify_models, "create_ort_session", return_value=sess_bad_shape):
                with self.assertRaisesRegex(RuntimeError, "shape"):
                    verify_models.verify_single_model(dummy_onnx, feed, [(1, 4)])

    def test_ai_cover_sr_availability_cache_and_fallback(self) -> None:
        self.assertIsInstance(ai_cover_sr.is_available(), bool)
        ai_cover_sr.clear_cache()
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "missing.jpg"
            dst = Path(td) / "out.jpg"
            with patch.object(ai_cover_sr, "is_available", return_value=False):
                self.assertFalse(ai_cover_sr.upscale_cover_4x(src, dst))

    def test_ai_quality_and_ai_tagger_unavailable_and_poly(self) -> None:
        self.assertIsInstance(ai_quality.is_available(), bool)
        self.assertEqual(ai_quality._poly2((0.0, 2.0, 1.0), 3.0), 7.0)
        with patch.object(ai_quality, "is_available", return_value=False):
            self.assertEqual(ai_quality.score_audio(Path("dummy.wav")), {})

        self.assertIsInstance(ai_tagger.is_available(), bool)
        with patch.object(ai_tagger, "is_available", return_value=False):
            self.assertEqual(ai_tagger.classify_audio(Path("dummy.wav")), {})

    def test_ai_whisper_helpers_and_unavailable_guard(self) -> None:
        self.assertEqual(ai_whisper._format_lrc_time(65.25), "[01:05.25]")
        self.assertEqual(ai_whisper._format_lrc_time(0.0), "[00:00.00]")
        self.assertTrue(ai_whisper._is_hallucinated_lyric(""))
        self.assertTrue(ai_whisper._is_hallucinated_lyric("Thanks for watching!"))
        self.assertTrue(ai_whisper._is_hallucinated_lyric("la la la la la la"))
        self.assertFalse(ai_whisper._is_hallucinated_lyric("Hello midnight stars"))

        self.assertEqual(ai_whisper._hann_400().shape, (400,))
        self.assertEqual(ai_whisper._mel_filterbank().shape, (80, 201))
        ai_whisper.clear_cache()
        with patch.object(ai_whisper, "is_available", return_value=False):
            self.assertEqual(ai_whisper.transcribe_to_lrc(Path("dummy.wav")), "")

    def test_ai_stem_sr_df3_apollo_availability_and_cache_release(self) -> None:
        self.assertIsInstance(ai_stem.is_available(), bool)
        self.assertIsInstance(ai_stem.is_voc_ft_available(), bool)
        self.assertIsInstance(ai_stem.is_dereverb_available(), bool)
        self.assertIsInstance(ai_stem.is_demucs_available(), bool)
        self.assertIsInstance(ai_stem.is_roformer_available(), bool)
        ai_stem.release_mdx_session()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy = td_p / "in.wav"
            with patch.object(ai_stem, "is_available", return_value=False):
                with self.assertRaises(RuntimeError):
                    ai_stem.separate_stems(dummy, td_p / "v.wav", td_p / "i.wav")
            with patch.object(ai_stem, "is_dereverb_available", return_value=False):
                with self.assertRaises(RuntimeError):
                    ai_stem.run_dereverb(dummy, td_p / "dry.wav")
            with patch.object(ai_stem, "is_demucs_available", return_value=False):
                with self.assertRaises(RuntimeError):
                    ai_stem.separate_stems_demucs(dummy, td_p)
            with patch.object(ai_stem, "is_roformer_available", return_value=False):
                with self.assertRaises(RuntimeError):
                    ai_stem.separate_stems_roformer(dummy, td_p / "v.wav", td_p / "i.wav")

        self.assertIsInstance(ai_sr.is_gtcrn_available(), bool)
        self.assertEqual(ai_sr._OVERLAP_IN, 4000)
        self.assertEqual(ai_sr._STEP_IN, ai_sr._CHUNK_IN - ai_sr._OVERLAP_IN)
        ai_sr.release_sessions()
        ai_df3.release_sessions()
        ai_apollo.clear_apollo_cache()


if __name__ == "__main__":
    unittest.main()
