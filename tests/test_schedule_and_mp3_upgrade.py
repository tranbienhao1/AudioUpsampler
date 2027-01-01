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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "core") not in sys.path:
    sys.path.insert(0, str(ROOT / "core"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mp3_to_flac
import pipeline
import smart_schedule


class TestScheduleAndMp3Upgrade(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
