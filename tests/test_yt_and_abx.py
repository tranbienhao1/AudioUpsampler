"""Tests for yt_download helpers and ab_player ABX statistics."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

import ab_player
import yt_download


class TestYtAndAbx(unittest.TestCase):
    def test_abx_p_value_exact(self) -> None:
        self.assertAlmostEqual(ab_player.abx_p_value(10, 10), 1.0 / 1024.0, places=10)
        self.assertAlmostEqual(ab_player.abx_p_value(9, 10), 11.0 / 1024.0, places=10)
        self.assertGreater(ab_player.abx_p_value(5, 10), 0.5)

    def test_parse_youtube_urls(self) -> None:
        raw = "\n".join([
            "# comment",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://example.com/bad",
        ])
        valid, invalid = yt_download.parse_youtube_urls(raw)
        self.assertEqual(len(valid), 2)
        self.assertEqual(invalid, ["https://example.com/bad"])

    def test_sanitize_stem_and_sidecar_cover(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_yt_") as td:
            td_p = Path(td)
            old_stem = "\u3164\u200bMy Song"
            audio = td_p / f"{old_stem}.opus"
            jpg = td_p / f"{old_stem}.jpg"
            vtt = td_p / f"{old_stem}.en-orig.vtt"
            audio.write_bytes(b"opus")
            jpg.write_bytes(b"jpgdata")
            vtt.write_text("WEBVTT", encoding="utf-8")

            renamed = yt_download._sanitize_downloaded_stem(audio, "https://youtu.be/abc12345")
            self.assertEqual(renamed.name, "My Song.opus")
            self.assertTrue((td_p / "My Song.jpg").is_file())
            self.assertTrue((td_p / "My Song.en-orig.vtt").is_file())
            cover = yt_download.find_sidecar_cover(renamed)
            self.assertEqual(cover, td_p / "My Song.jpg")


if __name__ == "__main__":
    unittest.main()
