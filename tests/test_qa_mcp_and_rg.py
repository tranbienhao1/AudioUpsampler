"""Tests for Auto-QA (core.audio_qa), Album ReplayGain, CLI flags, and mcp_audio_qa stdio server."""

from __future__ import annotations

import json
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

import audio_qa
import pipeline
import upsample


def _make_wav(path: Path, freq: int = 440, dur: float = 2.5) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("FFmpeg not found in PATH")
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur}",
            "-ac", "2", "-af", "volume=0.3", "-c:a", "pcm_s16le", str(path),
        ],
        check=True,
    )


class TestQaMcpAndReplayGain(unittest.TestCase):
    def test_cli_flags_present(self) -> None:
        res = subprocess.run(
            [sys.executable, str(_ROOT / "upsample.py"), "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("--qa", res.stdout)
        self.assertIn("--album-replaygain", res.stdout)
        self.assertIn("--split-chapters", res.stdout)

    def test_audio_qa_and_mcp_stdio(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_qa_") as td:
            td_p = Path(td)
            src = td_p / "src.wav"
            _make_wav(src, freq=440, dur=2.5)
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
                run_qa=True,
            )
            self.assertIsNotNone(dest)
            assert dest is not None
            self.assertTrue(any("QA:" in n for n in notes))

            pair = audio_qa.audit_upsample_pair(src, dest)
            self.assertEqual(pair["verdict"], "PASS")
            self.assertEqual(pair["after"]["clipped_samples"], 0)
            self.assertLessEqual(pair["after"]["true_peak_db"], -0.9)
            self.assertTrue(pair["after"]["flac_ok"])

            reqs = "\n".join([
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "audit_audio", "arguments": {"path": str(dest)}}}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "audit_upsample_pair", "arguments": {"before_path": str(src), "after_path": str(dest)}}}),
                json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "triage_audio_authenticity", "arguments": {"path": str(dest)}}}),
                json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "analyze_bpm_and_key", "arguments": {"path": str(dest)}}}),
                json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "system_health_check", "arguments": {}}}),
                json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "render_spectrum_comparison", "arguments": {"before_path": str(src), "after_path": str(dest), "out_png": str(td_p / "cmp.png")}}}),
            ]) + "\n"
            mcp_res = subprocess.run(
                [sys.executable, str(_ROOT / "mcp_audio_qa.py")],
                input=reqs,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            self.assertEqual(mcp_res.returncode, 0, mcp_res.stderr)
            lines = [json.loads(ln) for ln in mcp_res.stdout.splitlines() if ln.strip()]
            by_id = {m["id"]: m for m in lines if "id" in m}
            self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "audio-upsampler-qa")
            tool_names = [t["name"] for t in by_id[2]["result"]["tools"]]
            self.assertEqual(
                tool_names,
                [
                    "audit_audio",
                    "audit_upsample_pair",
                    "run_upsample_benchmark",
                    "triage_audio_authenticity",
                    "recommend_upsample_preset",
                    "analyze_bpm_and_key",
                    "system_health_check",
                    "render_spectrum_comparison",
                ],
            )
            self.assertFalse(by_id[3]["result"].get("isError", False))
            self.assertIn("QA:PASS", by_id[3]["result"]["content"][0]["text"])
            self.assertFalse(by_id[5]["result"].get("isError", False))
            self.assertIn("LOSSLESS", by_id[5]["result"]["content"][0]["text"])
            self.assertFalse(by_id[6]["result"].get("isError", False))
            self.assertIn("camelot", by_id[6]["result"]["content"][0]["text"])
            self.assertFalse(by_id[7]["result"].get("isError", False))
            self.assertIn("FFmpeg", by_id[7]["result"]["content"][0]["text"])
            self.assertFalse(by_id[8]["result"].get("isError", False))
            self.assertTrue((td_p / "cmp.png").is_file())
            self.assertFalse(by_id[4]["result"].get("isError", False))
            self.assertIn("Verdict: PASS", by_id[4]["result"]["content"][0]["text"])

    def test_album_replaygain(self) -> None:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise unittest.SkipTest("ffprobe not found in PATH")
        with tempfile.TemporaryDirectory(prefix="test_rg_") as td:
            td_p = Path(td)
            flacs: list[Path] = []
            for idx, freq in enumerate((330, 550), 1):
                wav = td_p / f"t{idx}.wav"
                _make_wav(wav, freq=freq, dur=2.0)
                dest = upsample.upsample_to_flac(
                    wav,
                    output_dir=td_p / "out",
                    sample_rate=48000,
                    overwrite=True,
                    clean="off",
                    normalize=False,
                    output_format="flac16",
                    package_rar=False,
                )
                assert dest is not None
                flacs.append(dest)

            cnt, msg = pipeline.apply_album_replaygain(flacs)
            self.assertEqual(cnt, 2, msg)
            for f in flacs:
                probe = subprocess.run(
                    [ffprobe, "-v", "error", "-show_entries", "format_tags", "-of", "json", str(f)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
                )
                tags = {k.upper(): v for k, v in (json.loads(probe.stdout).get("format", {}).get("tags", {})).items()}
                self.assertIn("REPLAYGAIN_ALBUM_GAIN", tags)
                self.assertIn("REPLAYGAIN_ALBUM_PEAK", tags)


if __name__ == "__main__":
    unittest.main()
