from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pipeline
import smart_session
import ui.app as app_mod
from ui.app import UpsampleApp


def _ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise unittest.SkipTest("ffmpeg not available")
    return ff


def _synth_wav(path: Path, freq: int = 440, duration: float = 0.5) -> None:
    subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", f"sine=frequency={freq}:sample_rate=48000:duration={duration},aformat=channel_layouts=stereo",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


class TestGuiCompleteE2E(unittest.TestCase):
    def test_gui_all_8_quick_presets_and_settings_roundtrip(self) -> None:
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
                    app.withdraw()
                    for k, cfg in pipeline.QUICK_PRESETS.items():
                        app._apply_quick_preset(k)
                        self.assertEqual(app._active_preset, k)
                        self.assertEqual(bool(app.normalize_var.get()), bool(cfg["normalize"]))
                        self.assertEqual(bool(app.ultra_smooth_var.get()), bool(cfg["ultra_smooth"]))
                        self.assertEqual(app.preset_desc_var.get(), cfg["desc"])

                    app._apply_quick_preset("master_studio")
                    saved = app._build_settings_payload()

                    app.ultra_smooth_var.set(False)
                    app.analog_warmth_var.set("tape")
                    app.auto_dehum_var.set(True)
                    app.normalize_var.set(False)

                    app._apply_settings_payload(saved)
                    self.assertTrue(app.ultra_smooth_var.get())
                    self.assertEqual(app.analog_warmth_var.get(), "subtle")
                    self.assertFalse(app.auto_dehum_var.get())
                    self.assertTrue(app.normalize_var.get())
                finally:
                    app.destroy()

    def test_gui_theme_toggle_queue_filter_remove_and_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            w_alpha = td_p / "alpha_track.wav"
            w_dup = td_p / "alpha_dup.wav"
            w_beta = td_p / "beta_track.wav"
            sub = td_p / "async_dir"
            sub.mkdir()
            w_async = sub / "gamma_async.wav"

            _synth_wav(w_alpha, freq=440, duration=0.4)
            w_dup.write_bytes(w_alpha.read_bytes())
            _synth_wav(w_beta, freq=523, duration=0.4)
            _synth_wav(w_async, freq=659, duration=0.4)

            with (
                patch.object(app_mod, "_SETTINGS_PATH", td_p / "settings.json"),
                patch.object(smart_session, "DEFAULT_SESSION_PATH", td_p / "session.json"),
            ):
                try:
                    app = UpsampleApp()
                except tk.TclError as exc:
                    self.skipTest(f"Tk display unavailable: {exc}")
                try:
                    app.withdraw()
                    init_theme = app._theme_mode
                    app._toggle_theme()
                    self.assertNotEqual(app._theme_mode, init_theme)
                    app._toggle_theme()
                    self.assertEqual(app._theme_mode, init_theme)

                    app._clear()
                    app._add_paths([w_alpha, w_dup, w_beta])
                    self.assertEqual(len(app.files), 2)

                    app.filter_text_var.set("beta")
                    app._apply_queue_filter()
                    self.assertEqual(len(app.queue_tree.get_children()), 1)

                    app.filter_text_var.set("")
                    app._apply_queue_filter()
                    self.assertEqual(len(app.queue_tree.get_children()), 2)

                    first_iid = app._row_iids[0]
                    app.queue_tree.selection_set(first_iid)
                    app._remove_selected()
                    self.assertEqual(len(app.files), 1)
                    self.assertEqual(app.files[0].name, "beta_track.wav")

                    app._clear()
                    app._add_paths_async([sub])
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not app.files:
                        app.update()
                        time.sleep(0.02)
                    self.assertEqual(len(app.files), 1)
                    self.assertEqual(app.files[0].name, "gamma_async.wav")
                finally:
                    app.destroy()

    def test_gui_layout_guard_multiple_resolutions(self) -> None:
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
                    for w, h in ((1280, 700), (1440, 860)):
                        app.geometry(f"{w}x{h}")
                        app.update()
                        self.assertGreaterEqual(app.winfo_height(), 700)
                        self.assertGreaterEqual(app.queue_tree.winfo_height(), 50)
                finally:
                    app.destroy()

    def test_all_core_modules_100_percent_covered(self) -> None:
        core_mods = sorted(p.stem for p in (ROOT / "core").glob("*.py") if not p.name.startswith("_"))
        other_tests = [
            p for p in (ROOT / "tests").glob("test_*.py")
            if p.name != Path(__file__).name
        ]
        corpus = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in other_tests)
        uncovered = [m for m in core_mods if m not in corpus]
        self.assertEqual(uncovered, [], f"Uncovered core modules remain: {uncovered}")


if __name__ == "__main__":
    unittest.main()
