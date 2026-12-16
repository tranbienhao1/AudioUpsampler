from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import yt_download


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "upsample.py"), *cli_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def _synth_wav(path: Path, freq: int = 440, duration: float = 0.8) -> None:
    subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", f"sine=frequency={freq}:sample_rate=48000:duration={duration},aformat=channel_layouts=stereo",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


class TestCliAndYtComplete(unittest.TestCase):
    def test_yt_download_url_parsing_file_loading_and_cover(self) -> None:
        valid_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ?si=abc123&t=42",
            "https://www.youtube.com/shorts/abcdefghijk",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/playlist?list=PL1234567890",
        ]
        for u in valid_urls:
            self.assertTrue(yt_download.is_youtube_url(u), f"Expected True for {u}")

        for bad in ("https://example.com/audio.mp3", "C:/Music/song.mp3", ""):
            self.assertFalse(yt_download.is_youtube_url(bad), f"Expected False for {bad}")

        canon = yt_download.canonicalize_youtube_url("https://youtu.be/dQw4w9WgXcQ?si=xyz&t=12")
        self.assertIn("dQw4w9WgXcQ", canon)
        self.assertNotIn("si=", canon)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            url_txt = td_p / "urls.txt"
            url_txt.write_text(
                "# comment\n\nhttps://youtu.be/dQw4w9WgXcQ\nnot_a_url\nhttps://www.youtube.com/watch?v=dQw4w9WgXcQ\n",
                encoding="utf-8",
            )
            urls, invalid = yt_download.load_youtube_urls_from_file(url_txt)
            self.assertEqual(len(urls), 2)
            self.assertTrue(all("dQw4w9WgXcQ" in u for u in urls))
            self.assertEqual(invalid, ["not_a_url"])

            audio_p = td_p / "track.flac"
            audio_p.write_bytes(b"fLaC")
            self.assertIsNone(yt_download.find_sidecar_cover(audio_p))
            cover_p = td_p / "track.jpg"
            cover_p.write_bytes(b"\xff\xd8\xff")
            self.assertEqual(yt_download.find_sidecar_cover(audio_p), cover_p)

        cmd = yt_download.find_ytdlp_cmd()
        self.assertTrue(cmd is None or isinstance(cmd, list))

    def test_cli_audits_recipes_and_doctor_subcommands(self) -> None:
        r_rec = _run_cli("--list-recipes")
        self.assertEqual(r_rec.returncode, 0, r_rec.stderr)
        self.assertIn("overnight_hires_master", r_rec.stdout)
        self.assertIn("audiophile_archival", r_rec.stdout)

        r_doc = _run_cli("--doctor")
        self.assertIn(r_doc.returncode, (0, 1))
        self.assertIn("FFmpeg", r_doc.stdout)

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "audit.wav"
            _synth_wav(wav, freq=440, duration=1.5)
            for flag in ("--inspect", "--loudness-audit", "--stereo-audit", "--hum-audit", "--grade-quality"):
                res = _run_cli(str(wav), flag)
                self.assertEqual(res.returncode, 0, f"{flag} failed: {res.stderr}")
                self.assertTrue(len(res.stdout.strip()) > 0, f"{flag} empty stdout")

    def test_cli_library_tools_and_real_conversion_with_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            alb = td_p / "album"
            alb.mkdir()
            w1 = alb / "01 - Track One.wav"
            w2 = alb / "02 - Track Two.wav"
            _synth_wav(w1, freq=440, duration=0.8)
            _synth_wav(w2, freq=523, duration=0.8)

            self.assertEqual(_run_cli("--album-seq", str(alb)).returncode, 0)
            self.assertEqual(_run_cli("--export-gallery", str(alb)).returncode, 0)
            self.assertTrue((alb / "gallery.html").is_file())

            cat_dir = td_p / "catalog_out"
            cat_dir.mkdir()
            self.assertEqual(_run_cli("--export-catalog", str(alb), "-o", str(cat_dir)).returncode, 0)
            self.assertTrue((cat_dir / "catalog.csv").is_file())
            self.assertTrue((cat_dir / "CATALOG.md").is_file())
            self.assertTrue((cat_dir / "catalog.json").is_file())

            self.assertEqual(_run_cli("--find-upgrades", str(alb)).returncode, 0)
            r_pkg = _run_cli("--package-release", str(alb))
            self.assertEqual(r_pkg.returncode, 0, r_pkg.stderr)
            self.assertTrue(any(alb.parent.glob("*.zip")) or any(alb.glob("*.zip")))

            out_dir = td_p / "conv_out"
            r_conv = _run_cli(str(w1), "-o", str(out_dir), "--preset", "album_hifi", "--manifest")
            self.assertEqual(r_conv.returncode, 0, r_conv.stderr)
            flacs = list(out_dir.rglob("*.flac"))
            self.assertEqual(len(flacs), 1)
            sha_files = list(out_dir.rglob("*.sha256"))
            self.assertEqual(len(sha_files), 1)

            r_ver = _run_cli("--verify-manifest", str(sha_files[0]))
            self.assertEqual(r_ver.returncode, 0, r_ver.stderr)
            self.assertIn("mismatched=0", r_ver.stdout)


if __name__ == "__main__":
    unittest.main()
