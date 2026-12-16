"""Unit tests for Wave 15 Mega Automation Pack."""

from __future__ import annotations

import json
import math
from pathlib import Path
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
import smart_album_seq
import smart_catalog
import smart_deliver
import smart_gallery
import smart_monobass
import smart_recipes
import smart_upgrade_finder
import smart_warmth


def _write_stereo_sine(
    path: Path,
    *,
    freq_hz: float = 80.0,
    duration_sec: float = 0.6,
    amp: float = 16000.0,
    invert_r: bool = False,
    sr: int = 44100,
) -> None:
    n = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(amp * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
            vl = max(-32767, min(32767, v))
            vr = max(-32767, min(32767, -v if invert_r else v))
            frames += struct.pack("<hh", vl, vr)
        wf.writeframes(bytes(frames))


class Wave15AutomationTests(unittest.TestCase):
    def test_smart_monobass_detect_collapse_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_wav = root / "oop_bass.wav"
            good_wav = root / "inphase_bass.wav"
            _write_stereo_sine(bad_wav, freq_hz=80.0, invert_r=True)
            _write_stereo_sine(good_wav, freq_hz=80.0, invert_r=False)

            res_bad = smart_monobass.analyze_bass_mono_compat(bad_wav)
            self.assertEqual(res_bad["verdict"], "COLLAPSE")
            self.assertTrue(res_bad["needs_mono_bass"])
            self.assertEqual(smart_monobass.build_linear_mono_guard_filter(res_bad), ["stereotools=mlev=1:slev=0.55"])

            res_good = smart_monobass.analyze_bass_mono_compat(good_wav)
            self.assertEqual(res_good["verdict"], "SAFE")
            self.assertEqual(smart_monobass.build_linear_mono_guard_filter(res_good), [])

            graph = smart_monobass.build_mono_bass_graph(120.0)
            self.assertIn("acrossover=split=120", graph)

    def test_smart_warmth_harshness_and_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harsh_wav = root / "harsh_4500.wav"
            warm_wav = root / "warm_180.wav"
            _write_stereo_sine(harsh_wav, freq_hz=4500.0, amp=16000.0)
            _write_stereo_sine(warm_wav, freq_hz=180.0, amp=16000.0)

            h_res = smart_warmth.detect_digital_harshness(harsh_wav)
            self.assertTrue(h_res["is_harsh"])
            self.assertGreater(h_res["suggested_cut_db"], 0.0)

            w_res = smart_warmth.detect_digital_harshness(warm_wav)
            self.assertFalse(w_res["is_harsh"])

            self.assertTrue(any("equalizer=f=180" in f for f in smart_warmth.build_warmth_filters(strength="subtle")))
            self.assertTrue(any("treble=" in f for f in smart_warmth.build_warmth_filters(strength="warm")))
            self.assertTrue(any("asoftclip=" in f for f in smart_warmth.build_warmth_filters(strength="tape", harsh_cut_db=1.5)))

    def test_smart_album_seq_detect_missing_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            alb = Path(tmp)
            for name in ("01 - Intro.flac", "02 - Track.flac", "02 - Dup.flac", "04 - Finale.flac"):
                (alb / name).write_bytes(b"flac")
            seq = smart_album_seq.inspect_album_sequence(alb)
            self.assertEqual(seq["missing_numbers"], [3])
            self.assertEqual(seq["duplicates"], [2])
            self.assertFalse(seq["is_complete"])
            self.assertIn("thiếu số [3]", seq["summary"])

    def test_smart_gallery_generates_self_contained_html5_player(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "01_Alpha.flac").write_bytes(b"audio1")
            (root / "02_Beta.flac").write_bytes(b"audio2")
            (root / "cover.jpg").write_bytes(b"jpg")

            html_p, cnt = smart_gallery.build_audio_gallery_html(root)
            self.assertEqual(cnt, 2)
            self.assertTrue(html_p.is_file())
            txt = html_p.read_text(encoding="utf-8")
            self.assertIn("<audio", txt)
            self.assertIn("01_Alpha", txt)
            self.assertIn("02_Beta", txt)
            self.assertIn("cover.jpg", txt)

    def test_smart_catalog_exports_csv_md_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "Artist X - Song Y.flac"
            f1.write_bytes(b"flac-bytes")
            items = smart_catalog.scan_music_catalog(
                root,
                probe_fn=lambda _p: {
                    "codec": "flac",
                    "sample_rate": 96000,
                    "duration": 210.0,
                    "bit_rate": 2500000,
                    "tags": {"artist": "Artist X", "title": "Song Y", "album": "Test Alb"},
                },
            )
            self.assertEqual(len(items), 1)
            written = smart_catalog.export_music_catalog(items, root)
            self.assertTrue(written["csv"].is_file())
            self.assertTrue(written["md"].is_file())
            self.assertTrue(written["json"].is_file())
            self.assertIn("Artist X", written["md"].read_text(encoding="utf-8"))
            js = json.loads(written["json"].read_text(encoding="utf-8"))
            self.assertEqual(js["count"], 1)

    def test_smart_upgrade_finder_priorities_and_m3u8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f_hi = root / "low128.mp3"
            f_med = root / "med192.m4a"
            f_lo = root / "hi320.mp3"
            f_ok = root / "clean.flac"
            for f in (f_hi, f_med, f_lo, f_ok):
                f.write_bytes(b"data")

            meta = {
                f_hi: {"bit_rate": 128000, "sample_rate": 44100, "channels": 2},
                f_med: {"bit_rate": 192000, "sample_rate": 44100, "channels": 2},
                f_lo: {"bit_rate": 320000, "sample_rate": 44100, "channels": 2},
                f_ok: {"bit_rate": 1411000, "sample_rate": 48000, "channels": 2},
            }
            res = smart_upgrade_finder.scan_upgrade_candidates(root, probe_fn=lambda p: meta[p])
            self.assertEqual([c["name"] for c in res["high"]], ["low128.mp3"])
            self.assertEqual([c["name"] for c in res["medium"]], ["med192.m4a"])
            self.assertEqual([c["name"] for c in res["low"]], ["hi320.mp3"])

            pl = smart_upgrade_finder.write_upgrade_playlist(res["all_candidates"], root / "up.m3u8")
            self.assertTrue(pl.is_file())
            self.assertIn("low128.mp3", pl.read_text(encoding="utf-8"))

    def test_smart_deliver_release_zip_excludes_junk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alb = root / "MyAlbum"
            q_dir = alb / "_quarantine"
            alb.mkdir()
            q_dir.mkdir()
            (alb / "01.flac").write_bytes(b"flac-audio")
            (alb / "cover.jpg").write_bytes(b"cover")
            (alb / "01.lrc").write_bytes(b"[00:01.00]Hi")
            (alb / "tmp.part.flac").write_bytes(b"part")
            (q_dir / "bad.flac").write_bytes(b"bad")

            rel = smart_deliver.build_release_package(alb)
            self.assertTrue(rel["zip_path"].is_file())
            with zipfile.ZipFile(rel["zip_path"], "r") as zf:
                names = set(zf.namelist())
            self.assertIn("01.flac", names)
            self.assertIn("cover.jpg", names)
            self.assertIn("01.lrc", names)
            self.assertIn("checksums.sha256", names)
            self.assertNotIn("tmp.part.flac", names)
            self.assertFalse(any("_quarantine" in n for n in names))

    def test_smart_recipes_cli_gen_pipeline_and_cli_flags(self) -> None:
        import smart_profiles

        for rk in smart_recipes.AUTOMATION_RECIPES:
            pl_r, d_r = smart_recipes.get_recipe_payload(rk)
            self.assertTrue(len(d_r) > 0)
            ok_v, errs_v = smart_profiles.validate_profile(pl_r)
            self.assertTrue(ok_v, f"{rk}: {errs_v}")
            self.assertIn(pl_r["format"], pipeline.FORMAT_LABEL_TO_KEY, rk)
            self.assertIn(pl_r["clean"], pipeline.CLEAN_LABEL_TO_KEY, rk)
            self.assertIn(pl_r["lufs_target"], pipeline.LUFS_PRESETS, rk)

        payload, desc = smart_recipes.get_recipe_payload("dj_crate_prep")
        self.assertTrue(payload.get("auto_monobass"))
        self.assertTrue(len(desc) > 0)
        cli_s = smart_recipes.build_cli_command_from_settings(payload, inputs=["mix.mp3"])
        self.assertIn("--auto-monobass", cli_s)
        self.assertIn("--auto-bpm-key", cli_s)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "oop_80hz.wav"
            _write_stereo_sine(wav_p, freq_hz=80.0, duration_sec=0.6, invert_r=True)
            notes: list[str] = []
            dest = pipeline.upsample_to_flac(
                wav_p,
                output_dir=root / "out",
                sample_rate=48000,
                clean="off",
                output_format="flac16",
                info_out=notes,
                auto_monobass=True,
                analog_warmth="subtle",
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(dest.is_file())
            joined = " ".join(notes)
            self.assertIn("MonoBassGuard(COLLAPSE)", joined)
            self.assertIn("Warmth(subtle)", joined)

            res_cli = subprocess.run(
                [sys.executable, str(ROOT_DIR / "upsample.py"), "--list-recipes"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)
            self.assertIn("overnight_hires_master", res_cli.stdout)

            # Verify --preset podcast_voice --clean off --no-package-rar applies PodcastPolish
            cli_out = root / "cli_preset_out"
            res_preset = subprocess.run(
                [
                    sys.executable,
                    str(ROOT_DIR / "upsample.py"),
                    "--preset", "podcast_voice",
                    "--clean", "off",
                    "--no-package-rar",
                    "-o", str(cli_out),
                    str(wav_p),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(res_preset.returncode, 0, res_preset.stdout + res_preset.stderr)
            self.assertIn("PodcastPolish", res_preset.stdout)


if __name__ == "__main__":
    unittest.main()
