"""Unit tests for Wave 13 Mega Automation Pack."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
for _p in (str(ROOT_DIR), str(CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline
import smart_backup
import smart_cleaner
import smart_cover_opt
import smart_jobs
import smart_mood
import smart_playlists
import smart_stats
import smart_stereo


def _write_stereo_wav(
    path: Path,
    duration_sec: float = 0.6,
    amp_l: float = 14000.0,
    amp_r: float = 14000.0,
    invert_r: bool = False,
    dc_l: float = 0.0,
    sr: int = 44100,
) -> None:
    n = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            s = math.sin(2.0 * math.pi * 440.0 * (i / sr))
            vl = int(max(-32767, min(32767, amp_l * s + dc_l)))
            vr = int(max(-32767, min(32767, (-amp_r if invert_r else amp_r) * s)))
            frames += struct.pack("<hh", vl, vr)
        wf.writeframes(bytes(frames))


class Wave13AutomationTests(unittest.TestCase):
    def test_smart_stereo_detect_inverted_imbalance_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inv_wav = root / "inverted.wav"
            imb_wav = root / "imbalanced.wav"
            _write_stereo_wav(inv_wav, invert_r=True)
            _write_stereo_wav(imb_wav, amp_l=18000.0, amp_r=2000.0)

            h_inv = smart_stereo.analyze_stereo_health(inv_wav)
            self.assertTrue(h_inv["is_inverted"])
            self.assertLess(h_inv["phase_correlation"], -0.8)
            flts_inv = smart_stereo.build_stereo_fix_filters(h_inv)
            self.assertTrue(any("aeval=" in f for f in flts_inv))

            h_imb = smart_stereo.analyze_stereo_health(imb_wav)
            self.assertTrue(h_imb["has_imbalance"])
            self.assertGreater(h_imb["lr_imbalance_db"], 2.5)
            flts_imb = smart_stereo.build_stereo_fix_filters(h_imb)
            self.assertTrue(any(f.startswith("pan=stereo|") for f in flts_imb))

            rep = smart_stereo.format_stereo_report([h_inv, h_imb])
            self.assertIn("Kiểm tra sức khỏe Stereo", rep)

    def test_smart_mood_classify_and_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            edm_wav = root / "Club_EDM_Drop.wav"
            chill_wav = root / "Quiet_Ambient.wav"
            _write_stereo_wav(edm_wav, duration_sec=0.8, amp_l=24000.0, amp_r=24000.0)
            _write_stereo_wav(chill_wav, duration_sec=0.8, amp_l=1500.0, amp_r=1500.0)

            r1 = smart_mood.classify_track_mood(edm_wav)
            r2 = smart_mood.classify_track_mood(chill_wav)
            self.assertEqual(r1["genre"], "Electronic/EDM")
            self.assertEqual(r2["mood"], "Chill")
            self.assertGreater(r1["energy_score"], r2["energy_score"])

            res_list, summary = smart_mood.classify_queue_mood([edm_wav, chill_wav])
            self.assertEqual(len(res_list), 2)
            self.assertIn("Phân loại 2 bài", summary)

    def test_smart_playlists_build_buckets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            tracks = [
                {"path": out_dir / "01_dj.flac", "mood": "High-Energy", "genre": "Electronic/EDM", "bpm": 128.0, "duration": 240.0, "sample_rate": 48000},
                {"path": out_dir / "02_chill.flac", "mood": "Chill", "genre": "Ambient/Lo-Fi", "bpm": 80.0, "duration": 180.0, "sample_rate": 48000},
                {"path": out_dir / "03_hires.flac", "mood": "Dynamic", "genre": "Acoustic/Classical", "bpm": 0.0, "duration": 1200.0, "sample_rate": 96000},
            ]
            pls = smart_playlists.build_smart_playlists(tracks, out_dir)
            self.assertIn("High_Energy_Workout.m3u8", pls)
            self.assertIn("Chill_LoFi_Focus.m3u8", pls)
            self.assertIn("DJ_Club_Ready.m3u8", pls)
            self.assertIn("Long_Mixsets.m3u8", pls)
            self.assertIn("HiRes_Audiophile.m3u8", pls)
            txt = pls["DJ_Club_Ready.m3u8"].read_text(encoding="utf-8")
            self.assertIn("#EXTM3U", txt)
            self.assertIn("01_dj.flac", txt)

    def test_smart_cleaner_scan_dry_run_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_sub = root / "empty_album"
            empty_sub.mkdir()
            part_f = root / "song.part.flac"
            zero_mp3 = root / "broken.mp3"
            thumbs = root / "Thumbs.db"
            valid_flac = root / "good.flac"
            part_f.write_bytes(b"tmp")
            zero_mp3.write_bytes(b"")
            thumbs.write_bytes(b"junk")
            valid_flac.write_bytes(b"valid-flac-data")

            scan = smart_cleaner.scan_library_junk(root)
            self.assertEqual(len(scan["temp_files"]), 1)
            self.assertEqual(len(scan["zero_byte_audio"]), 1)
            self.assertEqual(len(scan["os_junk"]), 1)
            self.assertEqual(len(scan["empty_dirs"]), 1)

            dry = smart_cleaner.clean_library_junk(scan, dry_run=True)
            self.assertEqual(dry["files_removed"], 3)
            self.assertEqual(dry["dirs_removed"], 1)
            self.assertTrue(part_f.exists())

            applied = smart_cleaner.clean_library_junk(scan, dry_run=False)
            self.assertEqual(applied["files_removed"], 3)
            self.assertEqual(applied["dirs_removed"], 1)
            self.assertFalse(part_f.exists())
            self.assertFalse(zero_mp3.exists())
            self.assertFalse(thumbs.exists())
            self.assertFalse(empty_sub.exists())
            self.assertTrue(valid_flac.is_file())

    def test_smart_backup_export_restore_and_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "upsample_settings.json").write_text('{"rate": "48000 Hz"}', encoding="utf-8")
            (root / "upsample_rules.json").write_text("[]", encoding="utf-8")

            zp, inc = smart_backup.export_config_backup(root)
            self.assertEqual(sorted(inc), ["upsample_rules.json", "upsample_settings.json"])
            self.assertTrue(zp.is_file())

            # Inject malicious entries into ZIP
            with zipfile.ZipFile(zp, "a") as zf:
                zf.writestr("evil.txt", b"hack")
                zf.writestr("../../escape.json", b"escape")

            (root / "upsample_settings.json").unlink()
            (root / "upsample_rules.json").unlink()

            restored = smart_backup.restore_config_backup(zp, root)
            self.assertEqual(sorted(restored), ["upsample_rules.json", "upsample_settings.json"])
            self.assertTrue((root / "upsample_settings.json").is_file())
            self.assertFalse((root / "evil.txt").exists())
            self.assertFalse((root.parent / "escape.json").exists())

    def test_smart_jobs_manifest_and_isolated_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_p = root / "jobs.json"
            spec = [
                {"name": "job_ok", "enabled": True, "inputs": ["a.mp3"]},
                {"name": "job_skip", "enabled": False, "inputs": ["b.mp3"]},
                {"name": "job_fail", "enabled": True, "inputs": ["c.mp3"]},
            ]
            smart_jobs.save_job_manifest(spec, jobs_p)
            loaded = smart_jobs.load_job_manifest(jobs_p)
            self.assertEqual(len(loaded), 3)

            def _mock_run(j: dict) -> dict:
                if j["name"] == "job_fail":
                    raise RuntimeError("boom")
                return {"processed": 1}

            res = smart_jobs.execute_job_manifest(loaded, runner_fn=_mock_run)
            self.assertEqual(res["total_jobs"], 3)
            self.assertEqual(res["ok_jobs"], 1)
            self.assertEqual(res["skipped_jobs"], 1)
            self.assertEqual(res["failed_jobs"], 1)

    def test_smart_cover_opt_square_crop(self) -> None:
        ff = shutil.which("ffmpeg")
        fp = shutil.which("ffprobe")
        self.assertIsNotNone(ff)
        self.assertIsNotNone(fp)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_png = root / "wide_cover.png"
            subprocess.run(
                [ff, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x180", "-frames:v", "1", str(src_png)],
                check=True,
            )
            out_jpg = smart_cover_opt.optimize_cover_image(src_png, size=200)
            self.assertTrue(out_jpg.is_file())

            probe = subprocess.run(
                [fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(out_jpg)],
                capture_output=True,
                text=True,
                check=True,
            )
            dims = json.loads(probe.stdout)["streams"][0]
            self.assertEqual(dims["width"], 180)
            self.assertEqual(dims["height"], 180)

    def test_smart_stats_pipeline_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            wav_p = root / "Club_EDM_Inverted.wav"
            _write_stereo_wav(wav_p, duration_sec=0.6, amp_l=20000.0, amp_r=20000.0, invert_r=True)

            notes: list[str] = []
            dest = pipeline.upsample_to_flac(
                wav_p,
                output_dir=out_dir,
                sample_rate=48000,
                clean="off",
                output_format="flac16",
                info_out=notes,
                auto_stereo_fix=True,
                auto_mood_tag=True,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            joined = " ".join(notes)
            self.assertIn("StereoFix(", joined)
            self.assertIn("Mood(", joined)

            hist_p = root / "hist.json"
            hist_p.write_text(
                json.dumps({"yt": {}, "fp": {"abc": {"output": str(dest), "mode": "auto", "qa": "QA:PASS", "ts": 1.0}}}),
                encoding="utf-8",
            )
            st = smart_stats.collect_library_stats(out_dir, history_path=hist_p)
            self.assertEqual(st["total_files"], 1)
            self.assertEqual(st["qa_counts"]["PASS"], 1)
            dash = smart_stats.write_stats_html_dashboard(st, out_dir / "library_dashboard.html")
            self.assertTrue(dash.is_file())
            self.assertIn("Audio Upsampler", dash.read_text(encoding="utf-8"))

            res_cli = subprocess.run(
                [sys.executable, str(ROOT_DIR / "upsample.py"), "--stats", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)
            self.assertIn("Thống kê thư viện", res_cli.stdout)


if __name__ == "__main__":
    unittest.main()
