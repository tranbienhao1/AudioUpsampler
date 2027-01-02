from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "core") not in sys.path:
    sys.path.insert(0, str(ROOT / "core"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mp3_to_flac
import audio_metrics
import audio_qa
import auto_router
import pipeline
import smart_schedule


class TestScheduleAndMp3Upgrade(unittest.TestCase):
    def test_transparent_master_only_repairs_measured_faults(self) -> None:
        clean_stats = {
            "dc_offset": 0.0,
            "phase_inverted": False,
            "hum_50": False,
            "hum_60": False,
            "rms_left_db": -20.0,
            "rms_right_db": -20.0,
            "lr_diff_db": 0.0,
            "flat_factor": 0.0,
            "true_peak_db": -3.0,
            "peak_db": -3.0,
        }
        filters, note, limiter = pipeline.build_transparent_filters(clean_stats, channels=2)
        self.assertEqual(filters, [])
        self.assertIn("Transparent(clean)", note)
        self.assertFalse(limiter)

        faulty = {**clean_stats, "phase_inverted": True, "hum_50": True, "true_peak_db": 0.2}
        faulty_filters, faulty_note, faulty_limiter = pipeline.build_transparent_filters(faulty, channels=2)
        self.assertIn("aeval='val(0)|-val(1)'", faulty_filters)
        self.assertTrue(any(item.startswith("bandreject=f=50") for item in faulty_filters))
        self.assertIn("TruePeakGuard", faulty_note)
        self.assertTrue(faulty_limiter)

    def test_spectral_comparison_and_auto_processing_level(self) -> None:
        before = {"rms_low_db": -20.0, "rms_mid_db": -18.0, "rms_high_db": -26.0, "hf_cutoff": False}
        after = {"rms_low_db": -12.0, "rms_mid_db": -18.0, "rms_high_db": -14.0, "hf_cutoff": False}
        spectral = audio_metrics.compare_spectral_profiles(before, after)
        self.assertTrue(spectral["overprocessed"])
        self.assertEqual(spectral["severity"], "strong")

        clean_plan = auto_router.compute_auto_plan(
            {"codec": "flac", "bit_rate": 0, "sample_rate": 48000},
            {"hf_cutoff": False, "hf_cliff_db": 0.0, "true_peak_db": -1.5, "noise_hi_db": -56.0, "clipped_samples": 0},
            120.0,
            2,
        )
        self.assertEqual(clean_plan["processing_level"], "light")

    def test_windows_task_command_is_one_shot_and_resumable(self) -> None:
        command = smart_schedule.build_windows_task_command(
            python_exe=Path(r"C:\Python\python.exe"),
            script_path=ROOT / "upsample.py",
            inputs=[Path(r"C:\Music\Incoming")],
            output_dir=Path(r"C:\Music\Upgraded"),
            clean="auto",
            output_format="flac24",
            sample_rate=48000,
            normalize=True,
            target_lufs=-14.0,
            run_qa=True,
        )
        self.assertIn("upsample.py", command)
        self.assertIn("--resume", command)
        self.assertIn("--no-package-rar", command)
        self.assertIn("--schedule-minutes", command)
        self.assertIn("--qa", command)

    def test_windows_task_launcher_persists_long_command(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_task_launcher_") as td:
            launcher = smart_schedule.write_windows_task_launcher(Path(td) / "task.cmd", "python upsample.py --qa")
            self.assertTrue(launcher.is_file())
            self.assertIn("python upsample.py --qa", launcher.read_text(encoding="utf-8"))

    def test_windows_task_install_and_remove_call_schtasks(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout="SUCCESS", stderr="")
        with patch.object(smart_schedule.os, "name", "nt"), patch.object(
            smart_schedule.subprocess, "run", return_value=completed
        ) as run_mock:
            result = smart_schedule.install_windows_task(
                task_name="AudioUpsampler-30min",
                command="python upsample.py --resume",
                interval_minutes=30,
            )
            self.assertEqual(result, "SUCCESS")
            self.assertEqual(run_mock.call_args.args[0][:4], ["schtasks", "/Create", "/TN", "AudioUpsampler-30min"])
            smart_schedule.uninstall_windows_task("AudioUpsampler-30min")
            self.assertEqual(run_mock.call_args.args[0][:4], ["schtasks", "/Delete", "/TN", "AudioUpsampler-30min"])

    def test_chained_schedule_runs_immediately_after_overdue_batch(self) -> None:
        starts: list[float] = []

        def run_once(_run_no: int) -> int:
            starts.append(time.monotonic())
            time.sleep(0.07)
            return 0

        code = smart_schedule.run_chained_schedule(run_once, interval_minutes=0.001, max_runs=2)
        self.assertEqual(code, 0)
        self.assertEqual(len(starts), 2)
        self.assertLess(starts[1] - starts[0], 0.12)

    def test_chained_schedule_wakes_when_new_work_appears(self) -> None:
        starts: list[float] = []
        new_work = [False]

        def run_once(run_no: int) -> int:
            starts.append(time.monotonic())
            if run_no == 1:
                new_work[0] = True
            return 0

        started = time.monotonic()
        code = smart_schedule.run_chained_schedule(
            run_once,
            interval_minutes=0.5,
            max_runs=2,
            wake_cb=lambda: new_work[0],
            poll_seconds=0.01,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(starts), 2)
        self.assertLess(time.monotonic() - started, 1.0)

    def test_collect_and_dry_run_are_recursive_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_mp3_upgrade_") as td:
            root = Path(td)
            (root / "b.MP3").write_bytes(b"placeholder")
            nested = root / "nested"
            nested.mkdir()
            (nested / "a.mp3").write_bytes(b"placeholder")
            self.assertEqual([p.name for p in mp3_to_flac.collect_mp3_files([root])], ["b.MP3"])
            recursive = mp3_to_flac.collect_mp3_files([root], recursive=True)
            self.assertEqual([p.name for p in recursive], ["b.MP3", "a.mp3"])

            output = io.StringIO()
            with redirect_stdout(output):
                code = mp3_to_flac.main([str(root), "--recursive", "--dry-run", "--json"])
            self.assertEqual(code, 0)
            self.assertIn('"ok": true', output.getvalue())
            self.assertIn("a.flac", output.getvalue())

    def test_real_conversion_preserves_tags_and_cleans_temp_file(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_mp3_upgrade_real_") as td:
            root = Path(td)
            source = root / "tagged.mp3"
            output_dir = root / "out"
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.2",
                    "-metadata",
                    "artist=Upgrade Test",
                    str(source),
                ],
                check=True,
            )
            destination = mp3_to_flac.convert_file(source, output_dir)
            self.assertTrue(destination.is_file())
            self.assertFalse(list(output_dir.glob("*.tmp")))
            probe = subprocess.run(
                [
                    shutil.which("ffprobe") or "ffprobe",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-show_entries",
                    "format_tags=artist",
                    "-of",
                    "default=nw=1",
                    str(destination),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Upgrade Test", probe.stdout)
            with self.assertRaises(FileExistsError):
                mp3_to_flac.convert_file(source, output_dir)

    def test_auto_preserves_clean_studio_audio_without_extra_filters(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_studio_bypass_") as td:
            root = Path(td)
            source = root / "studio.wav"
            output_dir = root / "out"
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=0.2",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s24le",
                    str(source),
                ],
                check=True,
            )
            notes: list[str] = []
            output = pipeline.upsample_to_flac(
                source,
                output_dir,
                sample_rate=48000,
                clean="auto",
                normalize=False,
                info_out=notes,
                output_format="flac24",
            )
            self.assertIsNotNone(output)
            self.assertTrue(output is not None and output.is_file())
            self.assertIn("StudioBypass(bit-preserving)", " ".join(notes))

    def test_auto_spectral_guard_falls_back_to_transparent(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_spectral_fallback_") as td:
            root = Path(td)
            source = root / "song.mp3"
            output_dir = root / "out"
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.2",
                    "-b:a",
                    "128k",
                    str(source),
                ],
                check=True,
            )
            after = {
                "clipped_samples": 0,
                "true_peak_db": -2.0,
                "phase_corr": 1.0,
                "has_cover": False,
                "verdict": "PASS",
                "dr14": 10,
            }
            over = {
                "before": {},
                "after": after,
                "diff": {"spectral": {"overprocessed": True, "severity": "strong", "max_abs_db": 9.0}},
            }
            clean = {
                "before": {},
                "after": after,
                "diff": {"spectral": {"overprocessed": False, "severity": "light", "max_abs_db": 1.0}},
            }
            notes: list[str] = []
            with patch.object(audio_qa, "audit_upsample_pair", side_effect=[over, clean]):
                output = pipeline.upsample_to_flac(
                    source,
                    output_dir,
                    sample_rate=44100,
                    clean="auto",
                    info_out=notes,
                    output_format="flac24",
                    run_qa=True,
                )
            self.assertIsNotNone(output)
            self.assertTrue(output is not None and output.name.endswith("_transparent.flac"))
            self.assertIn("QualityFallback(auto->transparent)", " ".join(notes))


if __name__ == "__main__":
    unittest.main()
