"""Tests for Smart Auto-Router, YAMNet routing rules, musical profile, and preset advisor."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

import ai_musical
import audio_metrics
import auto_router
import pipeline
import smart_archive
import smart_cover
import smart_cue
import smart_dedup
import smart_dj
import smart_doctor
import smart_estimator
import smart_export
import smart_history
import smart_meta
import smart_mix
import smart_playlist_in
import smart_report
import smart_rules
import smart_session
import smart_specsheet
import smart_split
import smart_system
import smart_triage
import watch_folder
import yt_download


def _base_stats() -> dict[str, object]:
    return {
        "hf_cutoff": False,
        "hf_cliff_db": 8.0,
        "true_peak_db": -1.5,
        "noise_hi_db": -56.0,
        "clipped_samples": 0,
        "plr_db": 10.0,
        "lra_lu": 6.0,
        "phase_corr": 0.85,
        "integrated_lufs": -14.0,
        "side_mid_db": -9.0,
        "rms_low_db": -26.0,
        "rms_mid_db": -24.0,
        "rms_high_db": -29.0,
        "is_noisy_speech": False,
        "is_speech_tag": False,
        "is_classical_tag": False,
        "is_instrumental_only": False,
        "is_live_recording": False,
        "genre_hint": "music",
    }


class TestAutoRouter(unittest.TestCase):
    def test_studio_clean_bypass(self) -> None:
        info = {"codec": "flac", "bit_rate": 0, "sample_rate": 48000}
        plan = auto_router.compute_auto_plan(info, _base_stats(), duration_sec=200.0, channels=2)
        self.assertTrue(plan["is_studio_clean"])
        self.assertFalse(plan["use_apollo"])
        self.assertTrue(plan["skip_vocal_stems"])
        prof = ai_musical.compute_musical_profile(_base_stats(), 2, 200.0, True, auto_plan=plan)
        self.assertFalse(prof["enabled"])

    def test_low_bitrate_mp3_vs_youtube_opus(self) -> None:
        st = {**_base_stats(), "hf_cutoff": True, "hf_cliff_db": 35.0}
        p_mp3 = auto_router.compute_auto_plan({"codec": "mp3", "bit_rate": 128000, "sample_rate": 44100}, st, 210.0, 2)
        self.assertTrue(p_mp3["use_apollo"])
        self.assertFalse(p_mp3["is_studio_clean"])

        p_opus = auto_router.compute_auto_plan({"codec": "opus", "bit_rate": 140000, "sample_rate": 48000}, st, 210.0, 2)
        self.assertFalse(p_opus["use_apollo"])

    def test_instrumental_edm_skips_vocal_stems(self) -> None:
        st = {**_base_stats(), "hf_cutoff": True, "is_instrumental_only": True, "genre_hint": "electronic"}
        plan = auto_router.compute_auto_plan({"codec": "aac", "bit_rate": 192000, "sample_rate": 44100}, st, 180.0, 2)
        self.assertTrue(plan["skip_vocal_stems"])
        self.assertTrue(len(plan["genre_eq_filters"]) > 0)
        prof = ai_musical.compute_musical_profile(st, 2, 180.0, True, auto_plan=plan)
        self.assertTrue(prof["enabled"])
        self.assertFalse(prof["use_stems"])

    def test_live_and_classical_rules(self) -> None:
        st_live = {**_base_stats(), "is_live_recording": True, "genre_hint": "rock"}
        p_live = auto_router.compute_auto_plan({"codec": "mp3", "bit_rate": 320000, "sample_rate": 44100}, st_live, 240.0, 2)
        self.assertTrue(p_live["use_dereverb"])

        st_cls = {**_base_stats(), "is_classical_tag": True, "is_live_recording": True, "genre_hint": "classical_acoustic"}
        p_cls = auto_router.compute_auto_plan({"codec": "mp3", "bit_rate": 128000, "sample_rate": 44100}, st_cls, 240.0, 2)
        self.assertFalse(p_cls["use_apollo"])
        self.assertFalse(p_cls["use_dereverb"])
        self.assertEqual(p_cls["genre_eq_filters"], [])

    def test_recommend_preset_for_files(self) -> None:
        key_empty, _ = auto_router.recommend_preset_for_files([], has_yt_urls=False)
        self.assertEqual(key_empty, "smart_auto")

        key_yt, _ = auto_router.recommend_preset_for_files([], has_yt_urls=True)
        self.assertEqual(key_yt, "yt_single")

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_rec_") as td:
            wav = Path(td) / "a.wav"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-ac", "2", str(wav)],
                check=True,
            )
            key_wav, reason = auto_router.recommend_preset_for_files([wav], has_yt_urls=False)
            self.assertIn(
                key_wav,
                ("smart_auto", "yt_single", "master_studio", "album_hifi", "mp3_restore", "dj_mixset", "apple_alac", "podcast_voice"),
            )
            self.assertTrue(len(reason) > 10)

    def test_smart_lufs_and_sample_rate(self) -> None:
        lufs_speech, tag_speech = auto_router.resolve_smart_lufs({"is_speech_tag": True, "plr_db": 9.0}, None, 60.0)
        self.assertEqual(lufs_speech, -16.0)
        self.assertIn("speech", tag_speech)

        lufs_cls, _ = auto_router.resolve_smart_lufs({"is_classical_tag": True, "plr_db": 15.0}, None, 200.0)
        self.assertEqual(lufs_cls, -18.0)

        lufs_club, _ = auto_router.resolve_smart_lufs({"genre_hint": "electronic", "plr_db": 8.0}, {"genre_hint": "electronic"}, 180.0)
        self.assertEqual(lufs_club, -12.0)

        lufs_std, _ = auto_router.resolve_smart_lufs({"genre_hint": "pop", "plr_db": 10.0}, {"genre_hint": "pop"}, 180.0)
        self.assertEqual(lufs_std, -14.0)

        self.assertIsNone(
            auto_router.resolve_smart_sample_rate(44100, "auto", "flac16", None, False, False, is_studio_clean=True)
        )
        self.assertEqual(
            auto_router.resolve_smart_sample_rate(44100, "auto", "opus", None, False, False, is_studio_clean=True),
            48000,
        )
        self.assertEqual(
            auto_router.resolve_smart_sample_rate(44100, "auto", "flac24", Path("sr.wav"), False, False, is_studio_clean=False),
            48000,
        )

    def test_smart_meta_clean_and_dedup(self) -> None:
        self.assertEqual(
            smart_meta.clean_media_title("Sơn Tùng M-TP - Lạc Trôi (Official Music Video) [4K]"),
            "Sơn Tùng M-TP - Lạc Trôi",
        )
        self.assertEqual(
            smart_meta.clean_media_title("Artist - Song (feat. Guest) (Official Audio) | NCS"),
            "Artist - Song (feat. Guest)",
        )
        tags = smart_meta.infer_clean_tags(Path("Alan Walker - Faded (Official Video).mp3"))
        self.assertEqual(tags.get("artist"), "Alan Walker")
        self.assertEqual(tags.get("title"), "Faded")

        with tempfile.TemporaryDirectory(prefix="test_dedup_") as td:
            p1 = Path(td) / "track_a.bin"
            p2 = Path(td) / "track_b.bin"
            p3 = Path(td) / "track_c.bin"
            payload = b"RIFF" + b"X" * 70000 + b"TAIL"
            p1.write_bytes(payload)
            p2.write_bytes(payload)
            p3.write_bytes(b"RIFF" + b"Y" * 70000 + b"TAIL")
            self.assertEqual(smart_meta.quick_content_fingerprint(p1), smart_meta.quick_content_fingerprint(p2))
            self.assertNotEqual(smart_meta.quick_content_fingerprint(p1), smart_meta.quick_content_fingerprint(p3))

    def test_pipeline_smart_rate_and_auto_lufs(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_smart_pipe_") as td:
            src = Path(td) / "Artist - Test Song (Official Audio).wav"
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=22050:duration=2", "-ac", "2", str(src)],
                check=True,
            )
            infos: list[str] = []
            out_path = pipeline.upsample_to_flac(
                source=src,
                output_dir=out_dir,
                sample_rate=-1,
                overwrite=True,
                clean="auto",
                normalize=True,
                info_out=infos,
                target_lufs=0.0,
                output_format="flac16",
                run_qa=True,
            )
            self.assertIsNotNone(out_path)
            assert out_path is not None
            self.assertTrue(out_path.exists())
            joined = " ".join(infos)
            self.assertIn("AutoLUFS(", joined)
            self.assertIn("SmartRate(", joined)

    def test_smart_system_helpers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sys_") as td:
            ok_low, free_mb = smart_system.check_disk_space_mb(Path(td) / "nonexistent_sub", required_mb=1.0)
            self.assertTrue(ok_low)
            self.assertGreater(free_mb, 1.0)
            ok_huge, _ = smart_system.check_disk_space_mb(Path(td), required_mb=1e12)
            self.assertFalse(ok_huge)

        ram_gb = smart_system.get_available_ram_gb()
        if ram_gb is not None:
            self.assertGreater(ram_gb, 0.0)
        smart_system.prevent_sleep(True)
        smart_system.prevent_sleep(False)

        with mock.patch("smart_system.get_available_ram_gb", return_value=2.0):
            self.assertEqual(pipeline._batch_max_workers("off"), 1)

    def test_smart_meta_organize_helpers(self) -> None:
        dirty = "Artist\u200b - Track <Live> (Official Music Video) [4K]"
        self.assertEqual(smart_meta.clean_output_stem(dirty), "Artist - Track Live")
        self.assertEqual(
            smart_meta.infer_artist_folder(Path("Alan Walker feat. Iselin Solheim - Faded (Official Video).mp3")),
            "Alan Walker",
        )

    def test_auto_filters_dead_channel_and_dual_mono(self) -> None:
        base_f = {**_base_stats(), "dc_offset": 0.0, "peak_db": -1.5, "flat_factor": 0.0}
        st_r_dead = {**base_f, "rms_left_db": -16.0, "rms_right_db": -80.0, "lr_diff_db": 64.0}
        pre_r, note_r = pipeline.build_auto_filters(st_r_dead, normalize=False, channels=2, skip_denoise=True)
        self.assertIn("pan=stereo|c0=c0|c1=c0", pre_r)
        self.assertIn("mono_channel_rescue(L->LR)", note_r)

        st_l_dead = {**base_f, "rms_left_db": -82.0, "rms_right_db": -18.0, "lr_diff_db": -64.0}
        pre_l, note_l = pipeline.build_auto_filters(st_l_dead, normalize=False, channels=2, skip_denoise=True)
        self.assertIn("pan=stereo|c0=c1|c1=c1", pre_l)
        self.assertIn("mono_channel_rescue(R->LR)", note_l)

        st_dual = {**base_f, "side_mid_db": -55.0, "phase_corr": 0.999}
        _, note_dual = pipeline.build_auto_filters(st_dual, normalize=False, channels=2, skip_denoise=True)
        self.assertIn("dual_mono", note_dual)

    def test_pipeline_smart_organize_end_to_end(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_smart_org_") as td:
            src = Path(td) / "Alan Walker feat. Guest - Faded (Official Video) [4K].wav"
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-ac", "2", str(src)],
                check=True,
            )
            infos: list[str] = []
            out_path = pipeline.upsample_to_flac(
                source=src,
                output_dir=out_dir,
                sample_rate=48000,
                overwrite=True,
                clean="off",
                normalize=False,
                info_out=infos,
                output_format="flac16",
                smart_organize=True,
            )
            self.assertIsNotNone(out_path)
            assert out_path is not None
            self.assertTrue(out_path.exists())
            self.assertEqual(out_path.parent.name, "Alan Walker")
            self.assertTrue(out_path.stem.startswith("Alan Walker feat. Guest - Faded_"))
            self.assertIn("SmartOrg", " ".join(infos))

    def test_smart_history_yt_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_hist_") as td:
            td_p = Path(td)
            hist_path = td_p / "hist.json"
            out_file = td_p / "song_48000Hz.flac"
            out_file.write_bytes(b"fLaC_dummy_payload")

            h = smart_history.SmartHistory(path=hist_path)
            h.record(
                out_file,
                yt_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
                fingerprint="abc123fp",
                mode="auto",
                qa_badge="QA:PASS",
            )

            self.assertIsNotNone(h.is_yt_done("https://youtu.be/dQw4w9WgXcQ"))
            self.assertIsNotNone(h.is_fingerprint_done("abc123fp"))
            self.assertIsNone(h.is_yt_done("https://www.youtube.com/playlist?list=PL123456"))

            h2 = smart_history.SmartHistory(path=hist_path)
            self.assertEqual(h2.count(), 2)
            self.assertEqual(h2.is_yt_done("https://music.youtube.com/watch?v=dQw4w9WgXcQ")["qa"], "QA:PASS")

            out_file.unlink()
            self.assertIsNone(h2.is_yt_done("https://youtu.be/dQw4w9WgXcQ"))
            self.assertIsNone(h2.is_fingerprint_done("abc123fp"))

    def test_yt_canonicalize_and_video_id(self) -> None:
        self.assertEqual(yt_download.extract_yt_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12s"), "dQw4w9WgXcQ")
        self.assertEqual(yt_download.extract_yt_video_id("https://youtu.be/dQw4w9WgXcQ?si=xyz999"), "dQw4w9WgXcQ")
        self.assertEqual(yt_download.extract_yt_video_id("https://www.youtube.com/shorts/AbCdEf12345"), "AbCdEf12345")
        self.assertEqual(yt_download.extract_yt_video_id("https://www.youtube.com/playlist?list=PL123456"), "")

        raw = "\n".join([
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=5401s&si=aaa",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s&pp=bbb",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ&si=ccc",
        ])
        valid, invalid = yt_download.parse_youtube_urls(raw)
        self.assertEqual(invalid, [])
        self.assertEqual(len(valid), 2)
        self.assertEqual(valid[0], "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertEqual(valid[1], "https://music.youtube.com/watch?v=dQw4w9WgXcQ")

    def test_smart_report_html_and_m3u8(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rep_") as td:
            out_dir = Path(td)
            sub = out_dir / "Artist"
            sub.mkdir()
            t1 = sub / "track1.flac"
            t2 = out_dir / "track2.flac"
            t1.write_bytes(b"a" * 1024)
            t2.write_bytes(b"b" * 2048)

            m3u = smart_report.write_m3u8_playlist(out_dir, [t1, t2])
            self.assertIsNotNone(m3u)
            assert m3u is not None
            m3u_txt = m3u.read_text(encoding="utf-8")
            self.assertIn("#EXTM3U", m3u_txt)
            self.assertIn("Artist/track1.flac", m3u_txt)
            self.assertIn("track2.flac", m3u_txt)

            html_p = smart_report.write_html_batch_report(
                out_dir,
                "Done 2 tracks",
                [{"source": "<script>xss</script>.mp3", "output": "track1.flac", "size_mb": 1.25, "elapsed": "3.0s", "notes": "Auto", "qa": "QA:PASS"}],
                ["skip1"],
                [],
            )
            html_txt = html_p.read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;xss&lt;/script&gt;.mp3", html_txt)
            self.assertIn("badge-pass", html_txt)
            self.assertIn("QA:PASS", html_txt)

    def test_smart_sort_entries_shortest_first(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sjf_") as td:
            td_p = Path(td)
            p_big = td_p / "big.wav"
            p_small = td_p / "small.wav"
            p_mid = td_p / "mid.wav"
            p_big.write_bytes(b"x" * 5000)
            p_small.write_bytes(b"x" * 100)
            p_mid.write_bytes(b"x" * 1500)
            indexed = [(0, (p_big, None)), (1, (p_small, None)), (2, (p_mid, None))]
            ordered = smart_system.sort_entries_shortest_first(indexed)
            self.assertEqual([idx for idx, _ in ordered], [1, 2, 0])

    def test_smart_triage_authenticity(self) -> None:
        fake_flac = smart_triage.classify_authenticity(
            {"codec": "flac", "sample_rate": 44100, "bits_per_sample": 16},
            {**_base_stats(), "hf_cutoff": True, "hf_cutoff_hz": 16000, "hf_cliff_db": 25.0},
            effective_bits=16,
        )
        self.assertEqual(fake_flac["verdict"], "FAKE_LOSSLESS")
        self.assertTrue(fake_flac["needs_ai_bwe"])

        fake_24 = smart_triage.classify_authenticity(
            {"codec": "flac", "sample_rate": 44100, "bits_per_sample": 24},
            _base_stats(),
            effective_bits=16,
        )
        self.assertEqual(fake_24["verdict"], "FAKE_24BIT")

        true_hr = smart_triage.classify_authenticity(
            {"codec": "flac", "sample_rate": 96000, "bits_per_sample": 24},
            _base_stats(),
            effective_bits=24,
        )
        self.assertEqual(true_hr["verdict"], "TRUE_HIRES")

        plan = auto_router.compute_auto_plan(
            {"codec": "flac", "sample_rate": 44100, "bit_rate": 900000},
            {**_base_stats(), "hf_cutoff": True, "hf_cutoff_hz": 16000, "hf_cliff_db": 24.0},
            200.0,
            2,
        )
        self.assertTrue(plan["is_fake_lossless"])
        self.assertIn("FakeLossless->AI", plan["summary_tag"])

    def test_smart_cue_parse_and_split(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_cue_") as td:
            td_p = Path(td)
            img_wav = td_p / "album.wav"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4", "-ac", "2", str(img_wav)],
                check=True,
            )
            cue_p = td_p / "album.cue"
            cue_p.write_text(
                'PERFORMER "Test Artist"\n'
                'TITLE "Test Album"\n'
                'FILE "album.wav" WAVE\n'
                '  TRACK 01 AUDIO\n'
                '    TITLE "Intro Track"\n'
                '    INDEX 01 00:00:00\n'
                '  TRACK 02 AUDIO\n'
                '    TITLE "Second Track"\n'
                '    INDEX 01 00:02:00\n',
                encoding="utf-8",
            )
            parsed = smart_cue.parse_cue_sheet(cue_p)
            self.assertEqual(len(parsed["tracks"]), 2)
            self.assertAlmostEqual(parsed["tracks"][0]["end_sec"], 2.0, places=3)
            self.assertEqual(parsed["tracks"][1]["performer"], "Test Artist")

            split_out = td_p / "tracks"
            created = smart_cue.split_cue_tracks(cue_p, split_out, ffmpeg=ffmpeg)
            self.assertEqual(len(created), 2)
            self.assertTrue(all(p.is_file() and p.stat().st_size > 0 for p in created))
            self.assertEqual(created[0].name, "01 - Intro Track.flac")
            self.assertEqual(created[1].name, "02 - Second Track.flac")

    def test_smart_cover_url_and_mock_fetch(self) -> None:
        self.assertEqual(
            smart_cover.upgrade_itunes_artwork_url("https://is1-ssl.mzstatic.com/image/thumb/100x100bb.jpg", 1200),
            "https://is1-ssl.mzstatic.com/image/thumb/1200x1200bb.jpg",
        )

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_a: object) -> None:
                return None

        api_json = b'{"results":[{"artworkUrl100":"https://example.com/100x100bb.jpg"}]}'
        fake_jpg = b"\xff\xd8\xff\xe0" + b"JFIF" + (b"\x00" * 600)

        with tempfile.TemporaryDirectory(prefix="test_cov_") as td:
            dest = Path(td) / "cov.jpg"
            with mock.patch("urllib.request.urlopen", side_effect=[_FakeResp(api_json), _FakeResp(fake_jpg)]):
                got = smart_cover.fetch_itunes_cover("Artist", "Song", dest)
                self.assertEqual(got, dest)
                self.assertTrue(dest.is_file())
                self.assertTrue(dest.read_bytes().startswith(b"\xff\xd8\xff"))

            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
                self.assertIsNone(smart_cover.fetch_itunes_cover("Artist", "Song", Path(td) / "miss.jpg"))

    def test_smart_session_save_load_and_missing_filter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sess_") as td:
            td_p = Path(td)
            sess_p = td_p / "sess.json"
            f1 = td_p / "a.wav"
            f2 = td_p / "b.flac"
            f_missing = td_p / "gone.mp3"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")

            smart_session.save_queue_session(
                [f1, f_missing, f2],
                ["https://youtu.be/dQw4w9WgXcQ", "https://www.youtube.com/watch?v=abcdefghijk"],
                path=sess_p,
            )
            self.assertTrue(sess_p.is_file())
            files_out, yt_out = smart_session.load_queue_session(path=sess_p)
            self.assertEqual([p.name for p in files_out], ["a.wav", "b.flac"])
            self.assertEqual(len(yt_out), 2)

            smart_session.clear_queue_session(path=sess_p)
            self.assertFalse(sess_p.exists())

    def test_smart_split_silence_parse_and_audio(self) -> None:
        log = (
            "[silencedetect @ 0x1] silence_start: 2.000\n"
            "[silencedetect @ 0x1] silence_end: 3.200 | silence_duration: 1.200\n"
        )
        segs = smart_split.parse_silencedetect_log(log, total_duration=5.0, min_track_sec=1.0)
        self.assertEqual(segs, [(0.0, 2.0), (3.2, 5.0)])

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_split_") as td:
            td_p = Path(td)
            src = td_p / "long.wav"
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100:d=1.2",
                    "-f", "lavfi", "-i", "sine=frequency=554:sample_rate=44100:duration=1.8",
                    "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[out]",
                    "-map", "[out]", "-c:a", "pcm_s16le", str(src),
                ],
                check=True,
            )
            parts = smart_split.split_audio_by_silence(
                src, td_p / "parts", min_silence_sec=0.8, min_track_sec=1.0, ffmpeg=ffmpeg
            )
            self.assertEqual(len(parts), 2)
            self.assertTrue(all(p.is_file() and p.stat().st_size > 0 for p in parts))

    def test_smart_estimator_and_orphan_cleanup(self) -> None:
        mb_16 = smart_estimator.estimate_output_mb(60.0, "flac16", 48000)
        mb_24 = smart_estimator.estimate_output_mb(60.0, "flac24", 96000)
        self.assertGreater(mb_24, mb_16)

        t_gpu = smart_estimator.estimate_processing_sec(120.0, "auto", has_gpu=True)
        t_cpu = smart_estimator.estimate_processing_sec(120.0, "auto", has_gpu=False)
        self.assertGreater(t_cpu, t_gpu)

        with tempfile.TemporaryDirectory(prefix="test_est_") as td:
            td_p = Path(td)
            wav = td_p / "song.wav"
            wav.write_bytes(b"0" * 176400)
            part = td_p / "song.part.flac"
            heal = td_p / "._heal_song.flac"
            real = td_p / "song_48000Hz.flac"
            part.write_bytes(b"stale")
            heal.write_bytes(b"stale")
            real.write_bytes(b"keep")

            summary = smart_estimator.summarize_queue_estimate([wav], "flac16", 48000, "auto", has_gpu=True)
            self.assertEqual(summary["count"], 1)
            self.assertIn("Ước tính xuất:", summary["label"])

            removed = smart_system.cleanup_orphan_part_files(td_p)
            self.assertEqual(removed, 2)
            self.assertFalse(part.exists())
            self.assertFalse(heal.exists())
            self.assertTrue(real.is_file())

    def test_smart_dj_bpm_and_key(self) -> None:
        sr = 11025
        # 120 BPM = 2 beats/sec -> 24 beats over 12s, each with a sharp percussive envelope
        n_samp = sr * 12
        t = np.arange(n_samp, dtype=np.float32) / float(sr)
        beat_phase = np.mod(t, 0.5)
        env = np.exp(-beat_phase * 28.0) * (beat_phase < 0.15)
        pcm_bpm = (env * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        bpm = smart_dj.estimate_bpm_from_pcm(pcm_bpm, sr=sr)
        self.assertGreaterEqual(bpm, 116.0)
        self.assertLessEqual(bpm, 124.0)

        # C major triad (C4 + E4 + G4) over 6 seconds
        t_k = np.arange(sr * 6, dtype=np.float32) / float(sr)
        pcm_key = (
            0.4 * np.sin(2.0 * np.pi * 261.63 * t_k)
            + 0.35 * np.sin(2.0 * np.pi * 329.63 * t_k)
            + 0.35 * np.sin(2.0 * np.pi * 392.00 * t_k)
        ).astype(np.float32)
        key_name, camelot, conf = smart_dj.estimate_key_from_pcm(pcm_key, sr=sr)
        self.assertEqual(key_name, "C major")
        self.assertEqual(camelot, "8B")
        self.assertGreater(conf, 0.5)

    def test_watch_folder_recursive_and_loop_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_watch_") as td:
            root = Path(td)
            nested = root / "album_a"
            ignored_sub = root / "album_tracks"
            nested.mkdir()
            ignored_sub.mkdir()
            (root / "existing_48000Hz_auto.flac").write_bytes(b"old")

            seen: list[Path] = []
            watcher = watch_folder.FolderWatcher(
                root, (".wav", ".flac"), lambda p: seen.append(p), poll_sec=0.5, recursive=True
            )
            watcher.start()
            try:
                (ignored_sub / "01 - Track.flac").write_bytes(b"ignored_sub")
                (nested / "song_48000Hz.flac").write_bytes(b"ignored_out")
                target = nested / "new_song.wav"
                target.write_bytes(b"new_audio_bytes")

                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and not seen:
                    time.sleep(0.15)
            finally:
                watcher.stop()

            self.assertEqual([p.name for p in seen], ["new_song.wav"])

    def test_pipeline_phase_self_heal_and_bpm_tag(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_heal_phase_") as td:
            td_p = Path(td)
            src = td_p / "inv_phase.wav"
            out_dir = td_p / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
                    "-ac", "2", "-af", "volume=0.3,aeval='val(0)|-val(1)'",
                    "-c:a", "pcm_s16le", str(src),
                ],
                check=True,
            )
            infos: list[str] = []
            dest = pipeline.upsample_to_flac(
                source=src,
                output_dir=out_dir,
                sample_rate=48000,
                overwrite=True,
                clean="off",
                normalize=False,
                info_out=infos,
                output_format="flac16",
                run_qa=True,
                auto_bpm_key=True,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            self.assertIn("SelfHeal(PhaseInv)", " ".join(infos))
            sig = audio_metrics.analyze_signal(dest, duration=2.0, channels=2)
            self.assertGreater(float(sig.get("phase_corr", 0.0)), 0.5)

    def test_smart_export_companion_and_archive(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_exp_arch_") as td:
            td_p = Path(td)
            master = td_p / "track_48000Hz.flac"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2", "-ac", "2", "-c:a", "flac", str(master)],
                check=True,
            )
            m4a_p = smart_export.transcode_companion_copy(master, "m4a", ffmpeg=ffmpeg)
            opus_p = smart_export.transcode_companion_copy(master, "opus", ffmpeg=ffmpeg)
            self.assertIsNotNone(m4a_p)
            self.assertIsNotNone(opus_p)
            assert m4a_p is not None and opus_p is not None
            self.assertTrue(m4a_p.is_file() and m4a_p.stat().st_size > 0)
            self.assertEqual(m4a_p.parent.name, "Portable_M4A")
            self.assertTrue(opus_p.is_file() and opus_p.stat().st_size > 0)
            self.assertEqual(opus_p.parent.name, "Portable_OPUS")

            orig1 = td_p / "orig.mp3"
            orig2 = td_p / "orig.mp3"
            orig1.write_bytes(b"mp3_1")
            moved1 = smart_archive.archive_processed_source(orig1)
            self.assertEqual(moved1.parent.name, "_originals_done")
            self.assertEqual(moved1.name, "orig.mp3")
            self.assertFalse(orig1.exists())

            orig2.write_bytes(b"mp3_2")
            moved2 = smart_archive.archive_processed_source(orig2)
            self.assertEqual(moved2.name, "orig (2).mp3")
            self.assertTrue(moved1.is_file() and moved2.is_file())

    def test_smart_doctor_diagnostics(self) -> None:
        res = smart_doctor.run_system_diagnostics()
        self.assertTrue(isinstance(res["checks"], list) and len(res["checks"]) >= 5)
        self.assertIn("FFmpeg", res["report"])
        self.assertIn("RAM", res["report"])
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            self.assertTrue(res["ok"])

    def test_pipeline_companion_export_end_to_end(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_pipe_comp_") as td:
            td_p = Path(td)
            src = td_p / "in.wav"
            out_dir = td_p / "out"
            out_dir.mkdir()
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-ac", "2", str(src)],
                check=True,
            )
            infos: list[str] = []
            dest = pipeline.upsample_to_flac(
                source=src,
                output_dir=out_dir,
                sample_rate=48000,
                overwrite=True,
                clean="off",
                normalize=False,
                info_out=infos,
                output_format="flac16",
                companion_format="opus",
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            comp = out_dir / "Portable_OPUS" / f"{dest.stem}.opus"
            self.assertTrue(comp.is_file() and comp.stat().st_size > 0)
            self.assertIn("+OPUS", " ".join(infos))

    def test_smart_dedup_acoustic_near_duplicates(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_dedup_ac_") as td:
            td_p = Path(td)
            hq_wav = td_p / "song_hq.wav"
            lq_m4a = td_p / "song_lq.m4a"
            other_wav = td_p / "other.wav"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4", "-ac", "2", "-c:a", "pcm_s16le", str(hq_wav)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", str(hq_wav), "-c:a", "aac", "-b:a", "128k", str(lq_m4a)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=1320:sample_rate=44100:duration=4", "-ac", "2", "-c:a", "pcm_s16le", str(other_wav)],
                check=True,
            )
            groups = smart_dedup.find_near_duplicates([lq_m4a, other_wav, hq_wav])
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["keep"].resolve(), hq_wav.resolve())
            self.assertEqual([p.resolve() for p in groups[0]["duplicates"]], [lq_m4a.resolve()])

    def test_smart_mix_crossfade_and_cue(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_mix_") as td:
            td_p = Path(td)
            a_wav = td_p / "Track A.wav"
            b_wav = td_p / "Track B.wav"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3", "-ac", "2", str(a_wav)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=554:sample_rate=48000:duration=3", "-ac", "2", str(b_wav)],
                check=True,
            )
            mix_p, cue_p = smart_mix.build_crossfade_mix([a_wav, b_wav], td_p / "mix.flac", crossfade_sec=1.0, ffmpeg=ffmpeg)
            self.assertTrue(mix_p.is_file() and mix_p.stat().st_size > 0)
            self.assertTrue(cue_p.is_file())
            dur = float(audio_metrics.inspect_audio(mix_p)["duration"])
            self.assertGreaterEqual(dur, 4.5)
            self.assertLessEqual(dur, 5.5)

            parsed = smart_cue.parse_cue_sheet(cue_p)
            self.assertEqual(len(parsed["tracks"]), 2)
            self.assertAlmostEqual(parsed["tracks"][0]["start_sec"], 0.0, places=2)
            self.assertAlmostEqual(parsed["tracks"][1]["start_sec"], 2.0, places=1)

    def test_smart_specsheet_png_render(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("FFmpeg not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_specpng_") as td:
            td_p = Path(td)
            a_wav = td_p / "before.wav"
            b_wav = td_p / "after.wav"
            out_png = td_p / "cmp.png"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-ac", "2", str(a_wav)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=2", "-ac", "2", str(b_wav)],
                check=True,
            )
            res_p = smart_specsheet.render_before_after_spectrum_png(a_wav, b_wav, out_png, ffmpeg=ffmpeg)
            self.assertEqual(res_p, out_png.resolve())
            self.assertTrue(res_p.is_file())
            self.assertTrue(res_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_smart_rules_per_file_routing(self) -> None:
        ov_pod, r_pod = smart_rules.resolve_file_overrides(Path("D:/Audio/Daily Podcast Ep1.wav"))
        self.assertEqual(r_pod, "podcast_speech")
        self.assertEqual(ov_pod.get("clean"), "restore_pro")

        ov_dj, r_dj = smart_rules.resolve_file_overrides(Path("Set_Mixset_2026.flac"), duration_sec=1200.0)
        self.assertEqual(r_dj, "dj_mixset")
        self.assertTrue(ov_dj.get("auto_bpm_key"))

        ov_vin, r_vin = smart_rules.resolve_file_overrides(Path("Vinyl_Rip_SideA.wav"))
        self.assertEqual(r_vin, "vinyl_tape")
        self.assertEqual(ov_vin.get("clean"), "vinyl")

        ov_cls, r_cls = smart_rules.resolve_file_overrides(Path("Beethoven_Piano_Sonata.flac"))
        self.assertEqual(r_cls, "classical_acoustic")
        self.assertFalse(ov_cls.get("normalize"))

        ov_mp3, r_mp3 = smart_rules.resolve_file_overrides(Path("track.mp3"))
        self.assertEqual(r_mp3, "legacy_lossy")
        self.assertEqual(ov_mp3.get("clean"), "ai_apollo")

        ov_none, r_none = smart_rules.resolve_file_overrides(Path("clean_studio_track.flac"))
        self.assertEqual(r_none, "")
        self.assertEqual(ov_none, {})

    def test_smart_playlist_in_m3u8_and_pls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_plin_") as td:
            td_p = Path(td)
            t1 = td_p / "one.wav"
            t2 = td_p / "two.flac"
            t1.write_bytes(b"1")
            t2.write_bytes(b"2")

            m3u8 = td_p / "list.m3u8"
            m3u8.write_text(
                "#EXTM3U\n"
                "#EXTINF:120,Track One\n"
                "one.wav\n"
                "http://example.com/stream.mp3\n"
                "missing_file.mp3\n"
                f"{t2.as_uri()}\n",
                encoding="utf-8",
            )
            res_m3u = smart_playlist_in.parse_playlist_file(m3u8)
            self.assertEqual(res_m3u, [t1.resolve(), t2.resolve()])

            pls = td_p / "list.pls"
            pls.write_text(
                "[playlist]\n"
                "File2=two.flac\n"
                "File1=one.wav\n"
                "NumberOfEntries=2\n",
                encoding="utf-8",
            )
            res_pls = smart_playlist_in.parse_playlist_file(pls)
            self.assertEqual(res_pls, [t1.resolve(), t2.resolve()])

    def test_upsample_with_smart_retry_and_auto_lyrics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_retry_") as td:
            td_p = Path(td)
            src = td_p / "in.wav"
            out_fake = td_p / "out.flac"
            src.write_bytes(b"src")

            calls: list[str] = []

            def _fake_upsample(source, output_dir, sample_rate, overwrite, clean, normalize, info_out, output_format, **_kw):
                calls.append(clean)
                if clean == "master_ai":
                    raise RuntimeError("DirectML OOM simulated")
                out_fake.write_bytes(b"ok")
                if info_out is not None:
                    info_out.append("Smart[ok]")
                return out_fake

            infos: list[str] = []
            with mock.patch.object(pipeline, "upsample_to_flac", side_effect=_fake_upsample):
                got = pipeline.upsample_with_smart_retry(
                    src, td_p, 48000, True, "master_ai", False, infos, "flac16", smart_retry=True
                )
            self.assertEqual(got, out_fake)
            self.assertEqual(calls, ["master_ai", "auto"])
            self.assertIn("AutoRetryFallback(auto)", " ".join(infos))

            with mock.patch.object(pipeline, "upsample_to_flac", side_effect=InterruptedError("cancel")):
                with self.assertRaises(InterruptedError):
                    pipeline.upsample_with_smart_retry(src, td_p, 48000, True, "master_ai", False, [], "flac16")

        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            raise unittest.SkipTest("FFmpeg/ffprobe not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_autolrc_") as td:
            td_p = Path(td)
            src = td_p / "Artist - Song.wav"
            out_dir = td_p / "out"
            out_dir.mkdir()
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-ac", "2", str(src)],
                check=True,
            )
            infos_lrc: list[str] = []
            with mock.patch("lrc_packager.prefetch_track_lyrics", return_value=({}, "[00:01.00] Hello world", None, None)):
                dest = pipeline.upsample_to_flac(
                    source=src,
                    output_dir=out_dir,
                    sample_rate=48000,
                    overwrite=True,
                    clean="off",
                    normalize=False,
                    info_out=infos_lrc,
                    output_format="flac16",
                    auto_lyrics=True,
                )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertIn("AutoLyrics", " ".join(infos_lrc))
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(dest)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
            )
            self.assertIn("Hello world", probe.stdout)


if __name__ == "__main__":
    unittest.main()
