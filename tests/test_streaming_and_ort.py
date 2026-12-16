"""Tests for StreamingPcmReader exactness, IOBinding ONNX execution, and streaming AI SR/Apollo."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

import ai_apollo
import ai_ort
import ai_sr
from pcm_stream import StreamingPcmReader


def _make_stereo_wav(path: Path, dur_sec: float = 2.5, sr: int = 44100) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("FFmpeg not found in PATH")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate={sr}:duration={dur_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate={sr}:duration={dur_sec}",
        "-filter_complex", "[0:a][1:a]amerge=inputs=2,volume=0.3",
        "-c:a", "pcm_s16le", str(path),
    ]
    subprocess.run(cmd, check=True)


class TestStreamingAndORT(unittest.TestCase):
    def test_streaming_pcm_matches_full_decode(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_pcm_") as td:
            wav = Path(td) / "stereo.wav"
            _make_stereo_wav(wav, dur_sec=3.2, sr=44100)

            res = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
                    "-i", str(wav), "-map", "0:a:0", "-vn", "-ar", "16000", "-ac", "2", "-f", "f32le", "pipe:1",
                ],
                capture_output=True, check=True,
            )
            full_pcm = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2)

            chunk_frames = 12000
            overlap_frames = 1200
            parts: list[np.ndarray] = []
            with StreamingPcmReader(wav, sample_rate=16000, channels=2) as reader:
                for start_pos, chunk, is_last in reader.iter_chunks(chunk_frames, overlap_frames):
                    if start_pos == 0:
                        parts.append(chunk)
                    else:
                        parts.append(chunk[overlap_frames:])
                    if is_last:
                        break
            streamed = np.concatenate(parts, axis=0)
            self.assertEqual(streamed.shape, full_pcm.shape)
            self.assertEqual(float(np.max(np.abs(streamed - full_pcm))), 0.0)

    def test_iobinding_safe_and_streaming_ai_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_ai_") as td:
            td_p = Path(td)
            wav = td_p / "in.wav"
            _make_stereo_wav(wav, dur_sec=2.0, sr=44100)

            if ai_sr.is_novasr_available():
                sess = ai_sr._get_novasr_session()
                in_n = sess.get_inputs()[0].name
                out_n = sess.get_outputs()[0].name
                x = np.zeros((2, 1, 16000), dtype=np.float32)
                outs = ai_ort.run_with_iobinding_safe(sess, {in_n: x}, [out_n])
                self.assertEqual(outs[0].shape, (2, 1, 47996))
                self.assertTrue(np.all(np.isfinite(outs[0])))

                out_nova = td_p / "nova_out.wav"
                ai_sr.run_novasr(wav, out_nova, channels=2)
                self.assertTrue(out_nova.is_file() and out_nova.stat().st_size > 8000)

            if ai_sr.is_apbwe_available():
                out_ap = td_p / "apbwe_out.wav"
                ai_sr.run_apbwe(wav, out_ap, channels=2)
                self.assertTrue(out_ap.is_file() and out_ap.stat().st_size > 8000)

            if ai_apollo.is_available():
                out_apollo = td_p / "apollo_out.wav"
                ai_apollo.run_apollo(wav, out_apollo, channels=2, shifts=1)
                self.assertTrue(out_apollo.is_file() and out_apollo.stat().st_size > 8000)


if __name__ == "__main__":
    unittest.main()
