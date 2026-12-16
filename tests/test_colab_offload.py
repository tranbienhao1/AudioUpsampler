from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import audio_metrics
import colab_client
import colab_server
import smart_session
import ui.app as app_mod
from ui.app import UpsampleApp


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _synth_wav(path: Path, freq: int = 440, duration: float = 1.5) -> None:
    subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", f"sine=frequency={freq}:sample_rate=48000:duration={duration},aformat=channel_layouts=stereo",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


class TestColabOffload(unittest.TestCase):
    def test_parse_connection_string_and_sync_file(self) -> None:
        u, t = colab_client.parse_connection_string("https://demo-gpu.trycloudflare.com/|secret_tok_99")
        self.assertEqual(u, "https://demo-gpu.trycloudflare.com")
        self.assertEqual(t, "secret_tok_99")

        u2, t2 = colab_client.parse_connection_string("http://127.0.0.1:8765/", "tok2")
        self.assertEqual(u2, "http://127.0.0.1:8765")
        self.assertEqual(t2, "tok2")

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "server_url.json"
            sf.write_text(json.dumps({"url": "https://abc.trycloudflare.com/", "token": "t_sync"}), encoding="utf-8")
            ru, rt = colab_client.resolve_colab_endpoint("", "", str(sf))
            self.assertEqual(ru, "https://abc.trycloudflare.com")
            self.assertEqual(rt, "t_sync")

    def test_colab_server_auth_and_health(self) -> None:
        srv = colab_server.create_server(
            "127.0.0.1",
            0,
            token="secret123",
            idle_timeout_sec=120.0,
            shutdown_callback=lambda: None,
        )
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            with self.assertRaisesRegex(RuntimeError, "401"):
                colab_client.check_health(base_url, "wrong_tok")

            info = colab_client.check_health(base_url, "secret123")
            self.assertTrue(info["ok"])
            self.assertEqual(info["idle_timeout_sec"], 120.0)
            self.assertIn("models_ready", info)
        finally:
            srv.trigger_shutdown(delay_sec=0.0, reason="test_done")
            t.join(timeout=3.0)

    def test_colab_e2e_upload_upsample_download_sha256_and_auto_shutdown(self) -> None:
        sd_event = threading.Event()
        srv = colab_server.create_server(
            "127.0.0.1",
            0,
            token="tok_e2e",
            idle_timeout_sec=120.0,
            shutdown_callback=sd_event.set,
        )
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "input_song.wav"
                out_dir = td_p / "out"
                _synth_wav(src, freq=440, duration=1.5)

                prog_events: list[tuple[float, str]] = []
                notes: list[str] = []
                dest = colab_client.offload_upsample(
                    src,
                    out_dir,
                    base_url,
                    "tok_e2e",
                    sample_rate=48000,
                    clean="music",
                    output_format="flac16",
                    ultra_smooth=True,
                    info_out=notes,
                    progress_cb=lambda p, s: prog_events.append((p, s)),
                    poll_interval=0.08,
                )
                self.assertIsNotNone(dest)
                assert dest is not None
                self.assertTrue(dest.is_file())
                self.assertTrue(audio_metrics.verify_flac_integrity(dest)[0])
                self.assertTrue(any("ColabGPU" in n for n in notes))
                self.assertTrue(len(prog_events) >= 2)
                self.assertAlmostEqual(prog_events[-1][0], 100.0, places=1)

                self.assertTrue(colab_client.request_shutdown(base_url, "tok_e2e", delay_sec=0.05))
                self.assertTrue(sd_event.wait(timeout=5.0))
        finally:
            srv.trigger_shutdown(delay_sec=0.0, reason="cleanup")
            t.join(timeout=3.0)

    def test_colab_idle_watchdog_auto_shutdown(self) -> None:
        sd_event = threading.Event()
        srv = colab_server.create_server(
            "127.0.0.1",
            0,
            token="tok_idle",
            idle_timeout_sec=0.35,
            shutdown_callback=sd_event.set,
        )
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            self.assertTrue(sd_event.wait(timeout=5.0))
        finally:
            srv.trigger_shutdown(delay_sec=0.0, reason="cleanup")
            t.join(timeout=3.0)

    def test_colab_notebook_valid_json_and_cli_gui_wiring(self) -> None:
        nb_path = ROOT / "colab" / "AudioUpsampler_GPU_Server.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        joined_src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("colab_server.py", joined_src)
        self.assertIn("cloudflared", joined_src)

        r = subprocess.run(
            [sys.executable, str(ROOT / "upsample.py"), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("--colab-url", r.stdout)
        self.assertIn("--colab-token", r.stdout)
        self.assertIn("--colab-auto-shutdown", r.stdout)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with (
                patch.object(app_mod, "_SETTINGS_PATH", td_p / "settings.json"),
                patch.object(smart_session, "DEFAULT_SESSION_PATH", td_p / "session.json"),
            ):
                try:
                    app = UpsampleApp()
                except tk.TclError as exc:
                    self.skipTest(f"Tk display unavailable: {exc}")
                try:
                    app.geometry("1280x700")
                    app.update()
                    self.assertEqual(app.winfo_height(), 700)
                    self.assertGreaterEqual(app.queue_tree.winfo_height(), 50)
                    app.colab_enabled_var.set(True)
                    app.colab_url_var.set("https://demo.trycloudflare.com")
                    app.colab_token_var.set("tok_ui")
                    app.colab_auto_shutdown_var.set(True)
                    payload = app._build_settings_payload()
                    self.assertTrue(payload["colab_enabled"])
                    self.assertEqual(payload["colab_url"], "https://demo.trycloudflare.com")
                    app.colab_enabled_var.set(False)
                    app._apply_settings_payload(payload)
                    self.assertTrue(app.colab_enabled_var.get())
                    self.assertEqual(app.colab_token_var.get(), "tok_ui")
                finally:
                    app.destroy()


if __name__ == "__main__":
    unittest.main()
