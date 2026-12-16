"""Unit tests for Wave 12 Mega Automation Pack."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import wave

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
for _p in (str(ROOT_DIR), str(CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline
import smart_autochapter
import smart_bench
import smart_fade
import smart_loudness
import smart_preview
import smart_sync
import smart_tagfix
import smart_watch_profiles


def _write_wav_segments(
    path: Path,
    segments: list[tuple[float, float]],
    freq_hz: float = 440.0,
    sr: int = 44100,
    constant_edges: bool = False,
) -> None:
    """Write stereo 16-bit WAV with given (duration_sec, amp_0_to_32767) segments."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for dur_s, amp in segments:
            n = int(sr * dur_s)
            for i in range(n):
                if constant_edges:
                    val = int(amp)
                else:
                    val = int(amp * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
                val = max(-32767, min(32767, val))
                frames += struct.pack("<hh", val, val)
        wf.writeframes(bytes(frames))


class Wave12AutomationTests(unittest.TestCase):
    def test_smart_loudness_measure_and_album_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "tone.wav"
            _write_wav_segments(wav_p, [(0.8, 12000.0)])
            m = smart_loudness.measure_track_loudness(wav_p)
            self.assertLess(m["integrated_lufs"], 0.0)
            self.assertLess(m["true_peak_dbtp"], 0.0)

        fake_stats = {
            Path("01.flac"): {"integrated_lufs": -14.0, "true_peak_dbtp": -1.5, "lra_lu": 5.0},
            Path("02.flac"): {"integrated_lufs": -14.2, "true_peak_dbtp": -2.0, "lra_lu": 4.8},
            Path("03.flac"): {"integrated_lufs": -23.0, "true_peak_dbtp": -8.0, "lra_lu": 9.0},
        }
        plan = smart_loudness.compute_album_gain_plan(
            list(fake_stats.keys()),
            target_lufs=-14.0,
            max_true_peak_dbtp=-1.0,
            measure_fn=lambda p: fake_stats[p],
        )
        # Headroom cap = -1.0 - (-1.5) = +0.5 dB, raw_gain > 0.5 -> clamped to +0.5 dB
        self.assertAlmostEqual(plan["recommended_gain_db"], 0.5, places=2)
        self.assertEqual(plan["outliers"], ["03.flac"])
        rep = smart_loudness.format_loudness_report(plan)
        self.assertIn("Kiểm toán EBU R128", rep)
        self.assertIn("03.flac", rep)

    def test_smart_fade_edge_detect_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            click_wav = root / "click.wav"
            clean_wav = root / "clean.wav"
            _write_wav_segments(click_wav, [(0.3, 18000.0)], constant_edges=True)
            _write_wav_segments(clean_wav, [(0.1, 0.0), (0.2, 16000.0), (0.1, 0.0)])

            click_info = smart_fade.detect_edge_clicks(click_wav)
            self.assertTrue(click_info["start_click"])
            self.assertTrue(click_info["end_click"])

            clean_info = smart_fade.detect_edge_clicks(clean_wav)
            self.assertFalse(clean_info["start_click"])
            self.assertFalse(clean_info["end_click"])

            flts_all = smart_fade.build_smart_fade_filters(10.0)
            self.assertEqual(len(flts_all), 2)
            self.assertEqual(
                smart_fade.build_smart_fade_filters(10.0, only_if_needed=True, edge_info=clean_info),
                [],
            )

    def test_smart_sync_diff_and_orphan_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            dst_dir = root / "dst"
            src_dir.mkdir()
            dst_dir.mkdir()

            f_new = src_dir / "new_song.mp3"
            f_same = src_dir / "synced_song.mp3"
            f_upd = src_dir / "updated_song.mp3"
            for f in (f_new, f_same, f_upd):
                f.write_bytes(b"mp3")

            o_same = dst_dir / "synced_song_48000Hz_auto.flac"
            o_upd = dst_dir / "updated_song_48000Hz.flac"
            o_orphan = dst_dir / "deleted_source_48000Hz.flac"
            for o in (o_same, o_upd, o_orphan):
                o.write_bytes(b"flac")

            now = time.time()
            os.utime(f_same, (now - 100, now - 100))
            os.utime(o_same, (now - 50, now - 50))
            os.utime(o_upd, (now - 200, now - 200))
            os.utime(f_upd, (now - 10, now - 10))

            res = smart_sync.scan_library_sync(src_dir, dst_dir)
            self.assertEqual([p.name for p in res["new_sources"]], ["new_song.mp3"])
            self.assertEqual([p.name for p in res["updated_sources"]], ["updated_song.mp3"])
            self.assertEqual([p.name for p in res["up_to_date"]], ["synced_song.mp3"])
            self.assertEqual([p.name for p in res["orphaned_outputs"]], ["deleted_source_48000Hz.flac"])

            dry = smart_sync.prune_orphaned_outputs(res["orphaned_outputs"], dry_run=True, quarantine_root=dst_dir)
            self.assertEqual(len(dry), 1)
            self.assertTrue(o_orphan.is_file())

            moved = smart_sync.prune_orphaned_outputs(res["orphaned_outputs"], dry_run=False, quarantine_root=dst_dir)
            self.assertEqual(len(moved), 1)
            self.assertFalse(o_orphan.exists())
            self.assertTrue(moved[0].is_file())
            self.assertEqual(moved[0].parent.name, "_quarantine")

    def test_smart_tagfix_mojibake_and_title_case(self) -> None:
        orig_vn = "Sơn Tùng M-TP"
        garbled = orig_vn.encode("utf-8").decode("latin-1")
        self.assertEqual(smart_tagfix.fix_mojibake(garbled), orig_vn)
        self.assertEqual(smart_tagfix.fix_mojibake(orig_vn), orig_vn)

        tc = smart_tagfix.smart_title_case("ALAN WALKER - FADED (VIP REMIX) FT. DJ")
        self.assertEqual(tc, "Alan Walker - Faded (VIP Remix) ft. DJ")

        meta = smart_tagfix.normalize_track_metadata(
            Path("artist - song.mp3"),
            raw_tags={"title": garbled, "artist": "MISTHY FT. DJ"},
        )
        self.assertEqual(meta["title"], orig_vn)
        self.assertEqual(meta["artist"], "Misthy ft. DJ")

    def test_smart_autochapter_boundaries_cue_and_ffmeta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mix_p = root / "long_mix.flac"
            mix_p.write_bytes(b"placeholder")

            chaps = smart_autochapter.detect_chapter_boundaries(
                mix_p,
                min_chapter_sec=45.0,
                total_duration_sec=240.0,
                silence_points=[60.0, 130.0, 190.0],
            )
            self.assertEqual(len(chaps), 4)
            self.assertEqual(chaps[0]["start_sec"], 0.0)
            self.assertEqual(chaps[1]["start_sec"], 60.0)

            # Fallback interval when no silence points
            fallback_chaps = smart_autochapter.detect_chapter_boundaries(
                mix_p,
                fallback_interval_sec=100.0,
                total_duration_sec=260.0,
                silence_points=[],
            )
            self.assertEqual(len(fallback_chaps), 3)

            cue_p = smart_autochapter.write_cue_from_chapters(mix_p, chaps)
            meta_p = smart_autochapter.write_ffmetadata_chapters(chaps, mix_p.with_suffix(".ffmeta"))
            cue_txt = cue_p.read_text(encoding="utf-8")
            meta_txt = meta_p.read_text(encoding="utf-8")
            self.assertIn("TRACK 02 AUDIO", cue_txt)
            self.assertIn("INDEX 01 01:00:00", cue_txt)
            self.assertIn(";FFMETADATA1", meta_txt)
            self.assertIn("START=60000", meta_txt)

    def test_smart_preview_highlight_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "highlight_test.wav"
            # Quiet 0..2s, loud 2..4s, quiet 4..6s
            _write_wav_segments(wav_p, [(2.0, 500.0), (2.0, 22000.0), (2.0, 500.0)])

            start_s, dur_s = smart_preview.find_highlight_window(wav_p, clip_sec=2.0)
            self.assertGreaterEqual(start_s, 1.0)
            self.assertLessEqual(start_s, 3.0)
            self.assertAlmostEqual(dur_s, 2.0, places=1)

            prev_p = smart_preview.export_preview_clip(wav_p, clip_sec=2.0, fmt="mp3")
            self.assertTrue(prev_p.is_file())
            self.assertEqual(prev_p.parent.name, "_previews")
            self.assertGreater(prev_p.stat().st_size, 1000)

    def test_smart_watch_profiles_deepest_match_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            dj_inbox = inbox / "dj"
            inbox.mkdir()
            dj_inbox.mkdir()
            cfg_path = root / "watch_profiles.json"

            profiles = [
                {"name": "general", "watch_dir": str(inbox), "clean": "auto", "enabled": True},
                {"name": "dj_deep", "watch_dir": str(dj_inbox), "clean": "dj", "enabled": True},
                {"name": "disabled", "watch_dir": str(dj_inbox / "off"), "clean": "off", "enabled": False},
            ]
            smart_watch_profiles.save_watch_profiles(profiles, cfg_path)
            loaded = smart_watch_profiles.load_watch_profiles(cfg_path)
            self.assertEqual(len(loaded), 3)

            matched = smart_watch_profiles.match_watch_profile(dj_inbox / "track.mp3", loaded)
            self.assertIsNotNone(matched)
            assert matched is not None
            self.assertEqual(matched["name"], "dj_deep")

            watcher = smart_watch_profiles.MultiFolderWatcher(loaded, [".mp3"], lambda _p, _c: None)
            self.assertEqual(watcher.start_all(), 2)
            self.assertEqual(watcher.active_count(), 2)
            watcher.stop_all()
            self.assertEqual(watcher.active_count(), 0)

    def test_smart_bench_and_cli_flags(self) -> None:
        bench = smart_bench.run_local_benchmark(include_ai=False)
        self.assertGreater(bench["ffmpeg_xrt"], 0.0)
        self.assertGreaterEqual(bench["recommended_workers"], 1)
        self.assertIn("Benchmark", bench["report"])

        res_cli = subprocess.run(
            [sys.executable, str(ROOT_DIR / "upsample.py"), "--benchmark"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)
        self.assertIn("Benchmark", res_cli.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "ALAN WALKER - FADED.wav"
            _write_wav_segments(wav_p, [(0.5, 14000.0)])
            notes: list[str] = []
            dest = pipeline.upsample_to_flac(
                wav_p,
                output_dir=root / "out",
                sample_rate=48000,
                clean="off",
                output_format="flac16",
                info_out=notes,
                auto_fade=True,
                fix_tags=True,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            joined = " ".join(notes)
            self.assertIn("AutoFade", joined)
            self.assertIn("FixTags", joined)


if __name__ == "__main__":
    unittest.main()
