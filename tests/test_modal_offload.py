from __future__ import annotations

import base64
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
import urllib.parse

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import audio_metrics
import modal_client
import modal_server
import smart_session
import ui.app as app_mod
from ui.app import UpsampleApp


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _synth_wav(path: Path, freq: int = 440, duration: float = 1.2) -> None:
    subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", f"sine=frequency={freq}:sample_rate=48000:duration={duration},aformat=channel_layouts=stereo",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _make_mock_modal_handler(api_key: str) -> type[BaseHTTPRequestHandler]:
    class _MockModalHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, object]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not modal_server.verify_api_key(self.headers.get("X-API-Key"), api_key):
                self._send_json(401, {"detail": "Unauthorized"})
                return
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "gpu": "Tesla T4",
                        "scaledown_window": modal_server.SCALEDOWN_WINDOW,
                        "timeout": modal_server.TIMEOUT_SECONDS,
                        "models_ready": "15/15",
                    },
                )
                return
            if self.path.startswith("/status/"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "active": True,
                        "pct": 45.0,
                        "stage": "AI Kim_Vocal_2",
                        "elapsed": 12.3,
                    },
                )
                return
            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:
            if not modal_server.verify_api_key(self.headers.get("X-API-Key"), api_key):
                self._send_json(401, {"detail": "Unauthorized"})
                return
            if self.path.rstrip("/").startswith("/cancel"):
                self._send_json(200, {"ok": True, "cancelled": 1})
                return
            if self.path.rstrip("/") != "/upsample":
                self._send_json(404, {"detail": "Not found"})
                return

            ctype = self.headers.get("Content-Type", "")
            clen = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(clen)
            raw_msg = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
            msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)

            opts_json = "{}"
            file_bytes = b""
            file_name = "input.wav"
            for part in msg.iter_parts():
                cd = part.get("Content-Disposition", "")
                if 'name="options"' in cd:
                    opts_json = part.get_payload(decode=True).decode("utf-8")
                elif 'name="file"' in cd:
                    file_bytes = part.get_payload(decode=True)
                    file_name = part.get_filename() or "input.wav"

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                in_p = td_p / file_name
                in_p.write_bytes(file_bytes)
                opts = modal_server.parse_upsample_options(opts_json)
                dest, notes, sha_hex = modal_server.execute_upsample_job(in_p, td_p / "out", opts)
                out_bytes = dest.read_bytes()
                notes_b64 = base64.b64encode(json.dumps(notes).encode("utf-8")).decode("ascii")
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(out_bytes)))
                self.send_header("X-Output-Filename", urllib.parse.quote(dest.name))
                self.send_header("X-Output-SHA256", sha_hex)
                self.send_header("X-Processing-Notes", notes_b64)
                self.send_header("X-Modal-GPU", "Tesla T4")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out_bytes)

    return _MockModalHandler


class TestModalOffload(unittest.TestCase):
    def test_modal_server_auth_options_and_job_execution(self) -> None:
        self.assertTrue(modal_server.verify_api_key("my-secret", "my-secret"))
        self.assertFalse(modal_server.verify_api_key("wrong", "my-secret"))
        self.assertFalse(modal_server.verify_api_key("", "my-secret"))
        self.assertEqual(modal_server.SCALEDOWN_WINDOW, 2)
        self.assertGreaterEqual(modal_server.TIMEOUT_SECONDS, 3600)
        self.assertGreaterEqual(modal_client.DEFAULT_TIMEOUT_SEC, 3600.0)
        self.assertEqual(modal_server.SCALEDOWN_WINDOW, 2)
        self.assertEqual(modal_server.GPU_TYPE, "L4")

        opts = modal_server.parse_upsample_options('{"clean": "music", "ultra_smooth": true, "sample_rate": 48000}')
        self.assertEqual(opts["clean"], "music")
        self.assertTrue(opts["ultra_smooth"])
        self.assertEqual(opts["sample_rate"], 48000)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "in.wav"
            _synth_wav(src, duration=1.0)
            dest, notes, sha_hex = modal_server.execute_upsample_job(src, td_p / "out", opts)
            self.assertTrue(dest.is_file())
            self.assertEqual(len(sha_hex), 64)
            self.assertTrue(audio_metrics.verify_flac_integrity(dest)[0])
            self.assertTrue(len(notes) >= 1)

            dest2, notes2, sha2 = modal_server.execute_upsample_job(
                src, td_p / "out2", opts, compute_sha256=False, include_notes=False
            )
            self.assertTrue(dest2.is_file())
            self.assertEqual(notes2, [])
            self.assertEqual(sha2, "")

    def test_modal_client_multipart_streaming_mock_http(self) -> None:
        self.assertGreaterEqual(modal_client.DEFAULT_TIMEOUT_SEC, 600.0)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("modal_key_77"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with self.assertRaisesRegex(RuntimeError, "401"):
                modal_client.check_health(url, "bad_key")

            h = modal_client.check_health(url, "modal_key_77")
            self.assertTrue(h["ok"])
            self.assertEqual(h["gpu"], "Tesla T4")

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "track.wav"
                out_dir = td_p / "out"
                _synth_wav(src, duration=1.2)

                events: list[tuple[float, str]] = []
                notes: list[str] = []
                dest = modal_client.offload_upsample(
                    src,
                    out_dir,
                    url,
                    "modal_key_77",
                    clean="music",
                    ultra_smooth=True,
                    output_format="flac16",
                    info_out=notes,
                    progress_cb=lambda p, s: events.append((p, s)),
                )
                self.assertIsNotNone(dest)
                assert dest is not None
                self.assertTrue(dest.is_file())
                self.assertTrue(audio_metrics.verify_flac_integrity(dest)[0])
                self.assertTrue(any("Đang khởi động GPU trên Modal" in lbl for _, lbl in events))
                self.assertTrue(any("ModalGPU(Tesla T4)" in n for n in notes))

                # skip_existing & overwrite checks without hitting server
                self.assertIsNone(
                    modal_client.offload_upsample(
                        src, out_dir, url, "modal_key_77",
                        clean="music", ultra_smooth=True, output_format="flac16",
                        skip_existing=True, overwrite=False,
                    )
                )
                # Ensure exact expected_dest check also raises FileExistsError when overwrite=False
                (out_dir / "track_48000Hz_music.flac").write_bytes(b"fLaC")
                with self.assertRaises(FileExistsError):
                    modal_client.offload_upsample(
                        src, out_dir, url, "modal_key_77",
                        clean="music", ultra_smooth=True, output_format="flac16",
                        skip_existing=False, overwrite=False,
                    )

                ev = threading.Event()
                ev.set()
                with self.assertRaises(InterruptedError):
                    modal_client.offload_upsample(src, out_dir, url, "modal_key_77", overwrite=True, cancel_event=ev)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_modal_parallel_chunks_stitch_and_lrc_prefetch(self) -> None:
        import lrc_packager

        self.assertEqual(modal_server.plan_parallel_chunks(210.0), [])
        self.assertEqual(len(modal_server.plan_parallel_chunks(600.0)), 2)
        slices = modal_server.plan_parallel_chunks(8707.0, min_sec=480.0, max_chunks=8, overlap_sec=2.0)
        self.assertEqual(len(slices), 8)
        self.assertEqual(slices[0][0], 0.0)
        self.assertGreater(slices[1][0], 1000.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            w1 = td_p / "c1.wav"
            w2 = td_p / "c2.wav"
            _synth_wav(w1, freq=440, duration=2.0)
            _synth_wav(w2, freq=880, duration=2.0)
            stitched = td_p / "stitched.wav"
            modal_server.stitch_wav_chunks([w1, w2], stitched, overlap_sec=0.25)
            self.assertTrue(stitched.is_file())
            self.assertGreater(stitched.stat().st_size, 100000)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("k_pf"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "pf.wav"
                _synth_wav(src, duration=1.0)
                sentinel_pref = ({"title": "pf", "artist": "", "album": "", "duration": 1.0, "package_name": "pf"}, None, None, None)
                seen_pref: list[object] = []
                orig_pkg = lrc_packager.package_track_to_rar

                def _spy_pkg(*args: object, **kwargs: object) -> tuple[Path, str]:
                    seen_pref.append(kwargs.get("prefetched"))
                    return orig_pkg(*args, **kwargs)  # type: ignore[arg-type]

                with (
                    patch.object(lrc_packager, "prefetch_track_lyrics", return_value=sentinel_pref) as mock_pf,
                    patch.object(lrc_packager, "find_rar_exe", return_value=None),
                    patch.object(lrc_packager, "package_track_to_rar", side_effect=_spy_pkg),
                ):
                    pkg = modal_client.offload_upsample(
                        src, td_p / "out", url, "k_pf",
                        clean="off", output_format="flac16", package_rar=True, overwrite=True,
                    )
                self.assertIsNotNone(pkg)
                mock_pf.assert_called_once()
                self.assertEqual(seen_pref, [sentinel_pref])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

        # Regression test: invisible U+3164 title & leading '-' must never cause Rar.exe exit code 7
        cleaned_lbl = lrc_packager.sanitize_name("\u3164" * 20 + " - \ua78b\ua78c\ua78b\ua78c")
        self.assertFalse(cleaned_lbl.startswith("-"), cleaned_lbl)
        self.assertEqual(cleaned_lbl, "\ua78b\ua78c\ua78b\ua78c")
        with tempfile.TemporaryDirectory() as td_r:
            td_rp = Path(td_r)
            in_aud = td_rp / "- leading_dash.flac"
            _synth_wav(in_aud, duration=0.4)
            with patch.object(lrc_packager, "find_rar_exe", return_value=r"C:\Program Files\WinRAR\Rar.exe") if Path(r"C:\Program Files\WinRAR\Rar.exe").is_file() else patch.object(lrc_packager, "find_rar_exe", return_value=None):
                arc_p, _ = lrc_packager.package_track_to_rar(in_aud, td_rp / "out_arc", overwrite=True)
                self.assertTrue(arc_p.is_file())
                self.assertGreater(arc_p.stat().st_size, 0)

    def test_modal_mode_zero_local_ai_imports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            settings_p = td_p / "upsample_settings.json"
            settings_p.write_text(
                json.dumps({
                    "modal_enabled": True,
                    "modal_url": "https://demo--audio-upsampler-gpu-fastapi-app.modal.run",
                    "modal_api_key": "k_secret",
                    "modal_timeout": 660,
                }),
                encoding="utf-8",
            )
            script = "\n".join([
                "import sys",
                "sys.path.insert(0, '.')",
                "sys.path.insert(0, 'core')",
                "from pathlib import Path",
                "from unittest.mock import patch",
                "import smart_session, ui.app as app_mod",
                f"sp = Path(r'{settings_p}')",
                f"ss = Path(r'{td_p / 'session.json'}')",
                "with patch.object(app_mod, '_SETTINGS_PATH', sp), patch.object(smart_session, 'DEFAULT_SESSION_PATH', ss):",
                "    app = app_mod.UpsampleApp()",
                "    app.withdraw()",
                "    lbl = app.runtime_lbl_var.get()",
                "    app.destroy()",
                "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported!'",
                "assert 'ai_sr' not in sys.modules, 'ai_sr was imported!'",
                "assert 'ai_stem' not in sys.modules, 'ai_stem was imported!'",
                "assert 'Modal Serverless GPU' in lbl, lbl",
                "print('ZERO_AI_IMPORT_OK')",
            ])
            r = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr + "\n" + r.stdout)
            self.assertIn("ZERO_AI_IMPORT_OK", r.stdout)

    def test_modal_cli_gui_layout_and_deploy_script(self) -> None:
        r = subprocess.run(
            [sys.executable, str(ROOT / "upsample.py"), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("--modal-url", r.stdout)
        self.assertIn("--modal-api-key", r.stdout)
        self.assertIn("--use-modal", r.stdout)
        self.assertIn("--modal-timeout", r.stdout)
        self.assertNotIn("--colab-url", r.stdout)

        ps1 = (ROOT / "scripts" / "deploy_modal.ps1").read_text(encoding="utf-8")
        self.assertIn("modal setup", ps1)
        self.assertIn("modal volume put", ps1)
        self.assertIn("modal deploy", ps1)
        self.assertNotIn("&&", ps1)
        md = (ROOT / "MODAL_DEPLOY.md").read_text(encoding="utf-8")
        self.assertIn("modal deploy core/modal_server.py", md)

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
                    self.assertEqual(app.start_btn.cget("text"), "Bắt đầu Nội bộ")
                    self.assertEqual(app.start_modal_btn.cget("text"), "Bắt đầu Modal")
                    app.modal_enabled_var.set(True)
                    app.modal_url_var.set("https://demo.modal.run")
                    app.modal_api_key_var.set("key_123")
                    app.modal_timeout_var.set(720.0)
                    self.assertEqual(app._resolve_modal_runtime_endpoint(force_modal=False)[0], "")
                    self.assertEqual(app._resolve_modal_runtime_endpoint(force_modal=True)[0], "https://demo.modal.run")
                    payload = app._build_settings_payload()
                    self.assertTrue(payload["modal_enabled"])
                    self.assertEqual(payload["modal_url"], "https://demo.modal.run")
                    self.assertEqual(payload["modal_timeout"], 720.0)

                    app.modal_enabled_var.set(False)
                    app.modal_api_key_var.set("")
                    app._apply_settings_payload(payload)
                    self.assertTrue(app.modal_enabled_var.get())
                    self.assertEqual(app.modal_api_key_var.get(), "key_123")
                    self.assertEqual(app.modal_timeout_var.get(), 720.0)
                finally:
                    app.destroy()

    def test_modal_cancel_active_jobs_and_stop_containers(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        ev = threading.Event()
        fake_proc = MagicMock()
        with modal_server._JOBS_LOCK:
            modal_server._ACTIVE_JOBS["job_t1"] = {
                "cancel_event": ev,
                "proc_registry": [fake_proc],
                "proc_lock": threading.Lock(),
            }
        try:
            with patch("pipeline._kill_process_tree") as mock_kill:
                cnt = modal_server.cancel_active_jobs("job_t1")
            self.assertEqual(cnt, 1)
            self.assertTrue(ev.is_set())
            mock_kill.assert_called_once_with(fake_proc)
        finally:
            with modal_server._JOBS_LOCK:
                modal_server._ACTIVE_JOBS.pop("job_t1", None)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("k_cancel"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            self.assertTrue(modal_client.cancel_remote_job(url, "k_cancel", job_id="j1"))
            self.assertFalse(modal_client.cancel_remote_job(url, "wrong", job_id="j1"))

            noisy_list = (
                "DeprecationWarning: something\n"
                + json.dumps([
                    {"Container ID": "ta-aaa", "App Name": "audio-upsampler-gpu"},
                    {"Container ID": "ta-bbb", "App Name": "other-app"},
                ])
            )
            calls: list[list[str]] = []

            def _fake_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
                calls.append(cmd)
                if "list" in cmd:
                    return SimpleNamespace(returncode=0, stdout=noisy_list, stderr="")
                return SimpleNamespace(returncode=0, stdout="Stopped", stderr="")

            with patch.object(modal_client.subprocess, "run", side_effect=_fake_run):
                stopped = modal_client.stop_modal_containers("audio-upsampler-gpu")
                self.assertEqual(stopped, 1)
                res = modal_client.abort_modal_completely(url, "k_cancel")
                self.assertTrue(res["remote_cancelled"])
                self.assertEqual(res["containers_stopped"], 1)

            stop_cmds = [c for c in calls if "stop" in c]
            self.assertTrue(all("ta-aaa" in c for c in stop_cmds))
            self.assertFalse(any("ta-bbb" in c for c in stop_cmds))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_modal_parallel_chunks_stitch_and_lrc_prefetch(self) -> None:
        import lrc_packager

        self.assertEqual(modal_server.plan_parallel_chunks(210.0), [])
        self.assertEqual(len(modal_server.plan_parallel_chunks(600.0)), 2)
        slices = modal_server.plan_parallel_chunks(8707.0, min_sec=480.0, max_chunks=8, overlap_sec=2.0)
        self.assertEqual(len(slices), 8)
        self.assertEqual(slices[0][0], 0.0)
        self.assertGreater(slices[1][0], 1000.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            w1 = td_p / "c1.wav"
            w2 = td_p / "c2.wav"
            _synth_wav(w1, freq=440, duration=2.0)
            _synth_wav(w2, freq=880, duration=2.0)
            stitched = td_p / "stitched.wav"
            modal_server.stitch_wav_chunks([w1, w2], stitched, overlap_sec=0.25)
            self.assertTrue(stitched.is_file())
            self.assertGreater(stitched.stat().st_size, 100000)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("k_pf"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "pf.wav"
                _synth_wav(src, duration=1.0)
                sentinel_pref = ({"title": "pf", "artist": "", "album": "", "duration": 1.0, "package_name": "pf"}, None, None, None)
                seen_pref: list[object] = []
                orig_pkg = lrc_packager.package_track_to_rar

                def _spy_pkg(*args: object, **kwargs: object) -> tuple[Path, str]:
                    seen_pref.append(kwargs.get("prefetched"))
                    return orig_pkg(*args, **kwargs)  # type: ignore[arg-type]

                with (
                    patch.object(lrc_packager, "prefetch_track_lyrics", return_value=sentinel_pref) as mock_pf,
                    patch.object(lrc_packager, "find_rar_exe", return_value=None),
                    patch.object(lrc_packager, "package_track_to_rar", side_effect=_spy_pkg),
                ):
                    pkg = modal_client.offload_upsample(
                        src, td_p / "out", url, "k_pf",
                        clean="off", output_format="flac16", package_rar=True, overwrite=True,
                    )
                self.assertIsNotNone(pkg)
                mock_pf.assert_called_once()
                self.assertEqual(seen_pref, [sentinel_pref])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

        # Regression test: invisible U+3164 title & leading '-' must never cause Rar.exe exit code 7
        cleaned_lbl = lrc_packager.sanitize_name("\u3164" * 20 + " - \ua78b\ua78c\ua78b\ua78c")
        self.assertFalse(cleaned_lbl.startswith("-"), cleaned_lbl)
        self.assertEqual(cleaned_lbl, "\ua78b\ua78c\ua78b\ua78c")
        with tempfile.TemporaryDirectory() as td_r:
            td_rp = Path(td_r)
            in_aud = td_rp / "- leading_dash.flac"
            _synth_wav(in_aud, duration=0.4)
            with patch.object(lrc_packager, "find_rar_exe", return_value=r"C:\Program Files\WinRAR\Rar.exe") if Path(r"C:\Program Files\WinRAR\Rar.exe").is_file() else patch.object(lrc_packager, "find_rar_exe", return_value=None):
                arc_p, _ = lrc_packager.package_track_to_rar(in_aud, td_rp / "out_arc", overwrite=True)
                self.assertTrue(arc_p.is_file())
                self.assertGreater(arc_p.stat().st_size, 0)

    def test_modal_server_py311_runtime_annotations(self) -> None:
        src = (ROOT / "core" / "modal_server.py").read_text(encoding="utf-8")
        self.assertNotIn("threading.Lock |", src)
        self.assertNotIn("| threading.Lock", src)
        self.assertIn("max_containers=1", src)
        self.assertIn("@modal.concurrent(max_inputs=8)", src)
        self.assertIn("L4", src)
        self.assertIn("AUDIO_CUDA_FP16", src)
        self.assertIn("AUDIO_CUDA_TRT", src)
        self.assertIn("AUDIO_CUDA_KEEP_MODELS", src)
        self.assertIn("commit.aio()", src)
        self.assertIn("process_chunk_worker", src)
        self.assertIn("max_containers=8", src)
        self.assertIn("MODAL_PARALLEL_MAX_CHUNKS", src)
        self.assertIn("cpu_image", src)
        self.assertIn("cpu=4.0", src)
        self.assertIn('"AUDIO_CUDA_NOVASR_BATCH": "4"', src)
        self.assertIn('"AUDIO_FLAC_COMPRESSION_LEVEL": "5"', src)
        self.assertNotIn("tensorrt-cu12", src)
        self.assertIn('"AUDIO_CUDA_TRT": "0"', src)
        self.assertIn('"MODAL_PARALLEL_MIN_SEC": "480"', src)
        self.assertIn("order_outputs=False", src)
        self.assertIn("routing_duration_sec", src)
        self.assertIn("in_full", src)
        self.assertIn('"AUDIO_FLAC_COMPRESSION_LEVEL": "0"', src)
        pipe_src = (ROOT / "core" / "pipeline.py").read_text(encoding="utf-8")
        self.assertIn("routing_duration_sec", pipe_src)
        self.assertIn("eff_route_dur", pipe_src)
        app_src = (ROOT / "ui" / "app.py").read_text(encoding="utf-8")
        self.assertIn("min(4, max(1, total))", app_src)
        ort_src = (ROOT / "core" / "ai_ort.py").read_text(encoding="utf-8")
        self.assertIn("cudnn_conv1d_pad_to_nc1d", ort_src)
        self.assertIn("convert_float_to_float16", ort_src)
        self.assertIn("TensorrtExecutionProvider", ort_src)
        with (
            patch.object(modal_server.shutil, "which", return_value="nvidia-smi"),
            patch.object(modal_server.subprocess, "run") as mock_smi,
        ):
            from types import SimpleNamespace
            mock_smi.return_value = SimpleNamespace(returncode=0, stdout="94, 4200, 23034\n")
            self.assertEqual(modal_server._query_gpu_stats(), (94, 4200, 23034))

    def test_modal_client_status_query_and_auto_cancel_on_error(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("k_st"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            st = modal_client.query_job_status(url, "k_st", job_id="job42")
            self.assertIsNotNone(st)
            assert st is not None
            self.assertTrue(st["active"])
            self.assertEqual(st["pct"], 45.0)
            self.assertEqual(st["stage"], "AI Kim_Vocal_2")
            self.assertIsNone(modal_client.query_job_status(url, "bad", job_id="job42"))

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "err.wav"
                _synth_wav(src, duration=0.8)
                with (
                    patch.object(modal_client, "cancel_remote_job", return_value=True) as mock_cancel,
                    patch("http.client.HTTPConnection.getresponse", side_effect=TimeoutError("The read operation timed out")),
                ):
                    with self.assertRaises(TimeoutError):
                        modal_client.offload_upsample(src, td_p / "out", url, "k_st")
                    mock_cancel.assert_called_once()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_modal_parallel_chunks_stitch_and_lrc_prefetch(self) -> None:
        import lrc_packager

        self.assertEqual(modal_server.plan_parallel_chunks(210.0), [])
        self.assertEqual(len(modal_server.plan_parallel_chunks(600.0)), 2)
        slices = modal_server.plan_parallel_chunks(8707.0, min_sec=480.0, max_chunks=8, overlap_sec=2.0)
        self.assertEqual(len(slices), 8)
        self.assertEqual(slices[0][0], 0.0)
        self.assertGreater(slices[1][0], 1000.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            w1 = td_p / "c1.wav"
            w2 = td_p / "c2.wav"
            _synth_wav(w1, freq=440, duration=2.0)
            _synth_wav(w2, freq=880, duration=2.0)
            stitched = td_p / "stitched.wav"
            modal_server.stitch_wav_chunks([w1, w2], stitched, overlap_sec=0.25)
            self.assertTrue(stitched.is_file())
            self.assertGreater(stitched.stat().st_size, 100000)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_modal_handler("k_pf"))
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                src = td_p / "pf.wav"
                _synth_wav(src, duration=1.0)
                sentinel_pref = ({"title": "pf", "artist": "", "album": "", "duration": 1.0, "package_name": "pf"}, None, None, None)
                seen_pref: list[object] = []
                orig_pkg = lrc_packager.package_track_to_rar

                def _spy_pkg(*args: object, **kwargs: object) -> tuple[Path, str]:
                    seen_pref.append(kwargs.get("prefetched"))
                    return orig_pkg(*args, **kwargs)  # type: ignore[arg-type]

                with (
                    patch.object(lrc_packager, "prefetch_track_lyrics", return_value=sentinel_pref) as mock_pf,
                    patch.object(lrc_packager, "find_rar_exe", return_value=None),
                    patch.object(lrc_packager, "package_track_to_rar", side_effect=_spy_pkg),
                ):
                    pkg = modal_client.offload_upsample(
                        src, td_p / "out", url, "k_pf",
                        clean="off", output_format="flac16", package_rar=True, overwrite=True,
                    )
                self.assertIsNotNone(pkg)
                mock_pf.assert_called_once()
                self.assertEqual(seen_pref, [sentinel_pref])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

        # Regression test: invisible U+3164 title & leading '-' must never cause Rar.exe exit code 7
        cleaned_lbl = lrc_packager.sanitize_name("\u3164" * 20 + " - \ua78b\ua78c\ua78b\ua78c")
        self.assertFalse(cleaned_lbl.startswith("-"), cleaned_lbl)
        self.assertEqual(cleaned_lbl, "\ua78b\ua78c\ua78b\ua78c")
        with tempfile.TemporaryDirectory() as td_r:
            td_rp = Path(td_r)
            in_aud = td_rp / "- leading_dash.flac"
            _synth_wav(in_aud, duration=0.4)
            with patch.object(lrc_packager, "find_rar_exe", return_value=r"C:\Program Files\WinRAR\Rar.exe") if Path(r"C:\Program Files\WinRAR\Rar.exe").is_file() else patch.object(lrc_packager, "find_rar_exe", return_value=None):
                arc_p, _ = lrc_packager.package_track_to_rar(in_aud, td_rp / "out_arc", overwrite=True)
                self.assertTrue(arc_p.is_file())
                self.assertGreater(arc_p.stat().st_size, 0)

    def test_modal_client_follows_303_polling_redirect_and_rejects_empty(self) -> None:
        import hashlib
        import lrc_packager

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "long_mix.wav"
            _synth_wav(src, duration=1.0)
            # Generate a valid FLAC payload using modal_server
            opts = modal_server.parse_upsample_options('{"clean": "off", "output_format": "flac16"}')
            flac_path, notes, sha_hex = modal_server.execute_upsample_job(src, td_p / "pre", opts)
            flac_bytes = flac_path.read_bytes()
            notes_b64 = base64.b64encode(json.dumps(notes).encode("utf-8")).decode("ascii")

            poll_hits: list[str] = []
            return_empty = [False]

            class _RedirectHandler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                    return

                def do_POST(self) -> None:
                    if not modal_server.verify_api_key(self.headers.get("X-API-Key"), "k_303"):
                        self.send_response(401)
                        self.end_headers()
                        return
                    clen = int(self.headers.get("Content-Length", "0") or "0")
                    if clen > 0:
                        self.rfile.read(clen)
                    if return_empty[0]:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", "0")
                        self.send_header("X-Output-Filename", urllib.parse.quote("empty.flac"))
                        self.send_header("X-Output-SHA256", hashlib.sha256(b"").hexdigest())
                        self.send_header("Connection", "close")
                        self.end_headers()
                        return
                    self.send_response(303)
                    self.send_header("Location", "/poll?__modal_function_call_id=fc-123")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()

                def do_GET(self) -> None:
                    if not modal_server.verify_api_key(self.headers.get("X-API-Key"), "k_303"):
                        self.send_response(401)
                        self.end_headers()
                        return
                    poll_hits.append(self.path)
                    if self.path == "/poll?__modal_function_call_id=fc-123":
                        self.send_response(303)
                        self.send_header("Location", "/poll?__modal_function_call_id=fc-123&hop=2")
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        return
                    if self.path == "/poll?__modal_function_call_id=fc-123&hop=2":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(flac_bytes)))
                        self.send_header("X-Output-Filename", urllib.parse.quote(flac_path.name))
                        self.send_header("X-Output-SHA256", sha_hex)
                        self.send_header("X-Processing-Notes", notes_b64)
                        self.send_header("X-Modal-GPU", "Tesla T4")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(flac_bytes)
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                out_dir = td_p / "out_303"
                with patch.object(lrc_packager, "find_rar_exe", return_value=None):
                    pkg = modal_client.offload_upsample(
                        src,
                        out_dir,
                        url,
                        "k_303",
                        clean="off",
                        output_format="flac16",
                        package_rar=True,
                        overwrite=True,
                    )
                self.assertIsNotNone(pkg)
                assert pkg is not None
                self.assertTrue(pkg.is_file())
                self.assertGreater(pkg.stat().st_size, 0)
                self.assertEqual(
                    poll_hits,
                    [
                        "/poll?__modal_function_call_id=fc-123",
                        "/poll?__modal_function_call_id=fc-123&hop=2",
                    ],
                )

                return_empty[0] = True
                empty_dir = td_p / "out_empty"
                with self.assertRaisesRegex(RuntimeError, "rỗng"):
                    modal_client.offload_upsample(
                        src,
                        empty_dir,
                        url,
                        "k_303",
                        clean="off",
                        output_format="flac16",
                        package_rar=True,
                        overwrite=True,
                    )
                self.assertFalse((empty_dir / "empty.flac").exists())
                self.assertFalse((empty_dir / "long_mix.rar").exists())
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
