"""Tests for core.pipeline, core.audio_metrics, formats, sidecar cover embedding, and CLI."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

import upsample


def _make_test_wav(path: Path, dur_sec: float = 3.0, sr: int = 44100) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("FFmpeg not found in PATH")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}:duration={dur_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=5500:sample_rate={sr}:duration={dur_sec}",
        "-filter_complex", "[0:a][1:a]amix=inputs=2:normalize=0,volume=0.35,pan=stereo|c0=c0|c1=c0,afade=t=in:d=0.05,afade=t=out:st=2.8:d=0.2",
        "-c:a", "pcm_s16le",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _make_test_jpg(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("FFmpeg not found in PATH")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=320x320:d=1",
        "-frames:v", "1", "-q:v", "2", str(path),
    ]
    subprocess.run(cmd, check=True)


class TestPipelineDSP(unittest.TestCase):
    def test_public_reexports(self) -> None:
        for sym in (
            "OUTPUT_FORMATS",
            "QUICK_PRESETS",
            "SUPPORTED_EXTENSIONS",
            "upsample_to_flac",
            "inspect_audio",
            "analyze_signal",
            "verify_flac_integrity",
            "UpsampleApp",
        ):
            self.assertTrue(hasattr(upsample, sym), f"Missing {sym} on upsample")
        self.assertIn("alac", upsample.OUTPUT_FORMATS)
        self.assertIn("wav24", upsample.OUTPUT_FORMATS)
        self.assertIn(".webm", upsample.SUPPORTED_EXTENSIONS)

    def test_quick_presets_schema(self) -> None:
        self.assertEqual(len(upsample.QUICK_PRESETS), 8)
        for key, cfg in upsample.QUICK_PRESETS.items():
            self.assertIn(cfg["clean"], upsample.CLEAN_PRESETS, key)
            self.assertIn(cfg["format"], upsample.OUTPUT_FORMATS, key)
            self.assertIn(cfg["lufs"], upsample.LUFS_PRESETS, key)
            self.assertIn(
                cfg["rate"],
                ("Tự động (Tối ưu)", "Giữ nguyên", "48000 Hz", "88200 Hz", "96000 Hz", "176400 Hz", "192000 Hz"),
                key,
            )
            for req_k in (
                "smart_organize", "smart_sort", "auto_cover", "auto_bpm_key",
                "companion_format", "resume", "auto_rules", "auto_lyrics",
                "smart_retry", "auto_quarantine", "auto_manifest", "auto_fade",
                "fix_tags", "export_previews", "auto_chapters", "auto_stereo_fix",
                "auto_mood_tag", "podcast_polish", "auto_dehum", "auto_declip",
                "auto_monobass", "analog_warmth", "name_template",
            ):
                self.assertIn(req_k, cfg, key)
            self.assertIn(cfg["analog_warmth"], ("", "subtle", "warm", "tape"), key)
        # Ensure purist album_hifi has zero DSP/coloring bleed
        hifi = upsample.QUICK_PRESETS["album_hifi"]
        self.assertFalse(hifi["normalize"])
        self.assertTrue(hifi["album_rg"])
        self.assertFalse(hifi["auto_fade"])
        self.assertFalse(hifi["auto_declip"])
        self.assertEqual(hifi["analog_warmth"], "")

    def test_cli_help(self) -> None:
        res = subprocess.run(
            [sys.executable, str(_ROOT / "upsample.py"), "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("--yt-cookies", res.stdout)
        self.assertIn("--preset", res.stdout)
        self.assertIn("--recipe", res.stdout)
        self.assertIn("alac", res.stdout)
        self.assertIn("wav24", res.stdout)

    def test_all_output_formats_and_sidecar_cover(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_pipe_") as td:
            td_p = Path(td)
            src = td_p / "tone.wav"
            _make_test_wav(src, dur_sec=3.0, sr=44100)
            _make_test_jpg(td_p / "tone.jpg")

            out_dir = td_p / "out"
            for fmt in ("flac16", "flac24", "alac", "wav24", "m4a", "opus"):
                notes: list[str] = []
                dest = upsample.upsample_to_flac(
                    src,
                    output_dir=out_dir,
                    sample_rate=48000,
                    overwrite=True,
                    clean="off",
                    normalize=False,
                    info_out=notes,
                    output_format=fmt,
                    package_rar=False,
                )
                self.assertIsNotNone(dest)
                assert dest is not None
                self.assertTrue(dest.is_file() and dest.stat().st_size > 1024, f"Empty output for {fmt}")
                info = upsample.inspect_audio(dest)
                self.assertEqual(info["sample_rate"], 48000)
                if fmt in ("flac16", "flac24"):
                    ok, msg = upsample.verify_flac_integrity(dest)
                    self.assertTrue(ok, msg)
                if fmt in ("flac16", "alac"):
                    self.assertTrue(info["has_cover"], f"Expected sidecar cover embedded for {fmt}")

    def test_auto_normalize_no_clipping(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_norm_") as td:
            td_p = Path(td)
            src = td_p / "tone_auto.wav"
            _make_test_wav(src, dur_sec=3.0, sr=44100)
            notes: list[str] = []
            dest = upsample.upsample_to_flac(
                src,
                output_dir=td_p / "out",
                sample_rate=48000,
                overwrite=True,
                clean="auto",
                normalize=True,
                info_out=notes,
                output_format="flac16",
                package_rar=False,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            stats = upsample.analyze_signal(dest, duration=3.0, channels=2)
            self.assertLessEqual(float(stats["true_peak_db"]), -0.9)
            self.assertEqual(int(stats.get("clipped_samples", 0)), 0)


if __name__ == "__main__":
    unittest.main()
