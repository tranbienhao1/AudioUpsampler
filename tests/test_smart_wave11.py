"""Unit tests for Wave 11 Mega Automation Pack."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import wave
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
for _p in (str(ROOT_DIR), str(CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline
import smart_harmonic
import smart_manifest
import smart_notify
import smart_quarantine
import smart_rename
import smart_schedule
import smart_throttle
import smart_unpack


def _write_test_wav(path: Path, freq_hz: float = 440.0, duration_sec: float = 0.4, sr: int = 44100) -> None:
    n_frames = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(16000 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
            frames += struct.pack("<hh", val, val)
        wf.writeframes(bytes(frames))


class Wave11AutomationTests(unittest.TestCase):
    def test_smart_quarantine_moves_and_lists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "bad_track.flac"
            f2 = root / "bad_track.flac"
            f1.write_bytes(b"corrupt1")
            q1 = smart_quarantine.quarantine_failed_output(f1, "QA:FAIL(Clipped)")
            self.assertFalse(f1.exists())
            self.assertTrue(q1.is_file())
            self.assertEqual(q1.parent.name, "_quarantine")
            self.assertTrue(q1.with_name(f"{q1.name}.reason.txt").is_file())

            f2.write_bytes(b"corrupt2")
            q2 = smart_quarantine.quarantine_bad_source(f2, "unreadable")
            self.assertNotEqual(q1, q2)
            listed = smart_quarantine.list_quarantined(root)
            self.assertEqual(len(listed), 2)
            self.assertTrue(any("SOURCE_ERROR" in it["reason"] for it in listed))

    def test_smart_manifest_write_and_verify_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            a = out_dir / "track_a.flac"
            b = out_dir / "sub" / "track_b.flac"
            b.parent.mkdir(parents=True, exist_ok=True)
            a.write_bytes(b"audio-data-A")
            b.write_bytes(b"audio-data-B")

            res_files = smart_manifest.write_batch_manifest(
                out_dir,
                [
                    {"path": a, "source": "a.mp3", "output": a.name, "size_mb": 0.1, "qa": "QA:PASS"},
                    {"path": b, "source": "b.mp3", "output": b.name, "size_mb": 0.2, "qa": "QA:PASS"},
                ],
            )
            self.assertTrue(res_files["json"].is_file())
            self.assertTrue(res_files["sha256"].is_file())
            self.assertTrue(res_files["csv"].is_file())

            data = json.loads(res_files["json"].read_text(encoding="utf-8"))
            self.assertEqual(data["count"], 2)

            ver_ok = smart_manifest.verify_sha256_manifest(res_files["sha256"])
            self.assertTrue(ver_ok["ok"])
            self.assertEqual(len(ver_ok["matched"]), 2)

            # Tamper file A
            a.write_bytes(b"audio-data-TAMPERED")
            ver_bad = smart_manifest.verify_sha256_manifest(res_files["sha256"])
            self.assertFalse(ver_bad["ok"])
            self.assertEqual(ver_bad["mismatched"], ["track_a.flac"])

            # Delete file B
            b.unlink()
            ver_miss = smart_manifest.verify_sha256_manifest(res_files["sha256"])
            self.assertFalse(ver_miss["ok"])
            self.assertIn("sub/track_b.flac", ver_miss["missing"])

    def test_smart_harmonic_camelot_distance_and_sort(self) -> None:
        self.assertEqual(smart_harmonic.camelot_distance("8A", "8A"), 0)
        self.assertEqual(smart_harmonic.camelot_distance("8A", "9A"), 1)
        self.assertEqual(smart_harmonic.camelot_distance("8A", "8B"), 1)
        self.assertEqual(smart_harmonic.camelot_distance("12A", "1A"), 1)
        self.assertEqual(smart_harmonic.camelot_distance("invalid", "8A"), 99)

        tracks = [
            {"path": Path("t_unkeyed.mp3"), "key": "", "bpm": 130.0},
            {"path": Path("t_9A.mp3"), "key": "9A", "bpm": 124.0},
            {"path": Path("t_8A.mp3"), "key": "8A", "bpm": 122.0},
            {"path": Path("t_10A.mp3"), "key": "10A", "bpm": 125.0},
        ]
        ordered = smart_harmonic.sort_tracks_harmonically(tracks)
        names = [t["path"].name for t in ordered]
        self.assertEqual(names, ["t_8A.mp3", "t_9A.mp3", "t_10A.mp3", "t_unkeyed.mp3"])

        paths = [Path("x_10A.mp3"), Path("x_8A.mp3"), Path("x_9A.mp3")]
        probe_map = {
            Path("x_10A.mp3"): (126.0, "10A"),
            Path("x_8A.mp3"): (120.0, "8A"),
            Path("x_9A.mp3"): (123.0, "9A"),
        }
        reordered, msg = smart_harmonic.reorder_paths_harmonically(paths, probe_fn=lambda p: probe_map[p])
        self.assertEqual([p.name for p in reordered], ["x_8A.mp3", "x_9A.mp3", "x_10A.mp3"])
        self.assertIn("2 chuyển tiếp mượt", msg)

    def test_smart_rename_templates_and_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            src = base / "Alan Walker - Faded (Official Video).mp3"
            tokens = smart_rename.extract_track_tokens(
                src,
                sample_rate=96000,
                output_format="flac24",
                tags={"album": "Different World", "track": "3/15", "date": "2018-12-14", "bpm": "90", "initialkey": "6A"},
            )
            self.assertEqual(tokens["artist"], "Alan Walker")
            self.assertEqual(tokens["title"], "Faded")
            self.assertEqual(tokens["track"], "03")
            self.assertEqual(tokens["year"], "2018")
            self.assertEqual(tokens["sr"], "96kHz")
            self.assertEqual(tokens["key"], "6A")

            out1 = smart_rename.render_output_path("artist_album_track", tokens, base, "flac")
            self.assertEqual(out1, (base / "Alan Walker" / "Different World" / "03 - Faded.flac").resolve())

            out_dj = smart_rename.render_output_path("dj_bpm_key", tokens, base, "flac")
            self.assertEqual(out_dj.name, "6A - 90BPM - Alan Walker - Faded.flac")

            # Traversal guard
            out_evil = smart_rename.render_output_path("../../evil/{title}", tokens, base, "flac")
            self.assertTrue(out_evil.is_relative_to(base))

    def test_smart_notify_payload_webhook_validation_and_post_cmd(self) -> None:
        payload = smart_notify.build_batch_payload(
            "Done 3", ok=3, skip=0, err=0, total_mb=42.5, elapsed_sec=12.3, output_dir="C:/Out"
        )
        self.assertEqual(payload["stats"]["ok"], 3)
        self.assertIn("Done 3", payload["content"])

        bad_ok, bad_msg = smart_notify.send_webhook_notification("file:///tmp/x", payload)
        self.assertFalse(bad_ok)
        self.assertIn("không hợp lệ", bad_msg)

        fake_resp = mock.MagicMock()
        fake_resp.status = 204
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False
        with mock.patch("smart_notify.urllib_request.urlopen", return_value=fake_resp) as m_open:
            wh_ok, wh_msg = smart_notify.send_webhook_notification("https://example.com/hook", payload)
            self.assertTrue(wh_ok)
            self.assertEqual(wh_msg, "HTTP 204")
            m_open.assert_called_once()

        cmd_ok, cmd_out = smart_notify.run_post_hook_command(
            f'"{sys.executable}" -c "import os; print(os.environ.get(\'UPSAMPLE_OK\'))"',
            env_extra={"UPSAMPLE_OK": "7"},
        )
        self.assertTrue(cmd_ok)
        self.assertEqual(cmd_out.strip(), "7")

    def test_smart_throttle_batch_gate_and_ram_guard(self) -> None:
        gate = smart_throttle.BatchGate()
        gate.pause()
        self.assertTrue(gate.is_paused())
        results: list[bool] = []

        def _worker() -> None:
            results.append(gate.wait_if_paused(poll_sec=0.02))

        t = threading.Thread(target=_worker)
        t.start()
        time.sleep(0.06)
        self.assertEqual(results, [])
        gate.resume()
        t.join(timeout=1.0)
        self.assertEqual(results, [True])

        # Cancel unblocks paused gate
        gate.pause()
        cancel_ev = threading.Event()
        cancel_ev.set()
        self.assertFalse(gate.wait_if_paused(cancel_event=cancel_ev, poll_sec=0.02))

        called = []
        low = smart_throttle.check_memory_pressure(1.5, avail_gb_override=0.8, release_fn=lambda: called.append(1))
        self.assertTrue(low["reclaimed"])
        self.assertEqual(len(called), 1)

        high = smart_throttle.check_memory_pressure(1.5, avail_gb_override=8.0, release_fn=lambda: called.append(2))
        self.assertFalse(high["reclaimed"])
        self.assertEqual(len(called), 1)

        self.assertEqual(smart_throttle.recommend_safe_workers("master_ai", avail_ram_gb=3.0, base_workers=2), 1)
        self.assertEqual(smart_throttle.recommend_safe_workers("off", avail_ram_gb=8.0, base_workers=2), 2)

    def test_smart_schedule_delay_and_hhmm_rollover(self) -> None:
        self.assertAlmostEqual(smart_schedule.compute_delay_seconds(delay_minutes=2.5), 150.0)
        now_dt = datetime(2026, 12, 17, 10, 0, 0)
        now_ts = now_dt.timestamp()
        # Same day future
        self.assertAlmostEqual(smart_schedule.compute_delay_seconds(run_at_hhmm="10:30", now_ts=now_ts), 1800.0)
        # Past HH:MM rolls +24h
        self.assertAlmostEqual(
            smart_schedule.compute_delay_seconds(run_at_hhmm="09:00", now_ts=now_ts),
            23 * 3600.0,
        )
        with self.assertRaises(ValueError):
            smart_schedule.compute_delay_seconds(run_at_hhmm="25:99")

        self.assertEqual(smart_schedule.format_countdown(65), "01:05")
        self.assertEqual(smart_schedule.format_countdown(3661), "01:01:01")

        cancel_ev = threading.Event()
        cancel_ev.set()
        self.assertFalse(smart_schedule.wait_until_ready(5.0, cancel_event=cancel_ev))

    def test_smart_unpack_zip_and_zipslip_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arc = root / "album.zip"
            with zipfile.ZipFile(arc, "w") as zf:
                zf.writestr("01 - Song.mp3", b"mp3data")
                zf.writestr("Album.cue", b"CUE")
                zf.writestr("cover.jpg", b"JPG")
                zf.writestr("__MACOSX/._01 - Song.mp3", b"junk")
                zf.writestr("../../escape.mp3", b"evil")

            out_dir = root / "unpacked"
            extracted = smart_unpack.unpack_audio_archive(arc, out_dir)
            names = [p.name for p in extracted]
            self.assertEqual(sorted(names), ["01 - Song.mp3", "Album.cue"])
            self.assertTrue((out_dir / "cover.jpg").is_file())
            self.assertFalse((root / "escape.mp3").exists())
            self.assertFalse((out_dir / "__MACOSX").exists())

    def test_pipeline_name_template_and_cli_verify_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "Demo Artist - Sky Song.wav"
            _write_test_wav(wav_p)
            out_dir = root / "out"
            notes: list[str] = []
            dest = pipeline.upsample_to_flac(
                wav_p,
                output_dir=out_dir,
                sample_rate=48000,
                clean="off",
                output_format="flac16",
                info_out=notes,
                name_template="{artist}/{title}",
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertEqual(dest, (out_dir / "Demo Artist" / "Sky Song.flac").resolve())
            self.assertTrue(dest.is_file())

            mf = smart_manifest.write_batch_manifest(
                out_dir, [{"path": dest, "source": wav_p.name, "output": dest.name, "size_mb": 0.1}]
            )
            res_ok = subprocess.run(
                [sys.executable, str(ROOT_DIR / "upsample.py"), "--verify-manifest", str(mf["sha256"])],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)

            # Tamper and expect exit code 1
            dest.write_bytes(b"corrupted")
            res_bad = subprocess.run(
                [sys.executable, str(ROOT_DIR / "upsample.py"), "--verify-manifest", str(mf["sha256"])],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1)


if __name__ == "__main__":
    unittest.main()
