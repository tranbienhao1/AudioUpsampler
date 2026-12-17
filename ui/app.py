"""Dark-mode Tkinter GUI for Audio Upsampler & Phuc che AI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Iterable

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CORE_DIR = str(_ROOT_DIR / "core")
for _p in (str(_ROOT_DIR), _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audio_metrics import format_audio_inspection
import modal_client
import smart_album_seq
import smart_archive
import smart_autochapter
import smart_backup
import smart_bench
import smart_catalog
import smart_cleaner
import smart_cover
import smart_cover_opt
import smart_cue
import smart_declip
import smart_dedup
import smart_deliver
import smart_doctor
import smart_estimator
import smart_export
import smart_fade
import smart_gallery
import smart_grader
import smart_harmonic
import smart_history
import smart_hum
import smart_jobs
import smart_loudness
import smart_lrc_sync
import smart_manifest
import smart_meta
import smart_mix
import smart_monobass
import smart_mood
import smart_notify
import smart_organizer
import smart_playlist_in
import smart_playlists
import smart_podcast
import smart_preview
import smart_profiles
import smart_quarantine
import smart_recipes
import smart_rename
import smart_report
import smart_rules
import smart_schedule
import smart_session
import smart_specsheet
import smart_split
import smart_stats
import smart_stereo
import smart_sync
import smart_system
import smart_tagfix
import smart_throttle
import smart_triage
import smart_triggers
import smart_unpack
import smart_upgrade_finder
import smart_warmth
import smart_watch_profiles
from pipeline import (
    CLEAN_DESCRIPTIONS,
    CLEAN_LABEL_TO_KEY,
    FORMAT_LABEL_TO_KEY,
    LUFS_PRESETS,
    OUTPUT_FORMATS,
    QUICK_PRESETS,
    SUPPORTED_EXTENSIONS,
    _SETTINGS_PATH,
    _batch_max_workers,
    _format_eta,
    _kill_process_tree,
    _resolve_batch_output_dir,
    _write_batch_report,
    apply_album_replaygain,
    collect_audio_entries,
    get_ai_runtime_summary,
    upsample_to_flac,
    upsample_with_smart_retry,
)
from ui.theme import apply_theme, get_palette

class UpsampleApp(tk.Tk):
    """Minimal Tkinter GUI with live progress %, ETA, and safe process-tree cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Audio Upsampler & Phục chế AI")
        self.geometry("1100x760")
        self.minsize(920, 660)
        self._theme_mode = "light"
        self._active_preset: str | None = None
        self._preset_btns: dict[str, ttk.Button] = {}
        p = apply_theme(self, self._theme_mode)

        self.entries: list[tuple[Path, Path | None]] = []
        self.files: list[Path] = []
        self._seen_fingerprints: set[str] = set()
        self._row_iids: list[str] = []
        self._row_states: dict[str, str] = {}
        self.yt_count_var = tk.StringVar(value="0 link")
        self.yt_cookies_var = tk.StringVar(value="Tắt")
        self.output_var = tk.StringVar()
        self.rate_var = tk.StringVar(value="Tự động (Tối ưu)")
        self.format_var = tk.StringVar(value=OUTPUT_FORMATS["flac16"]["label"])
        self.clean_var = tk.StringVar(value="Tự động (Thông minh)")
        self.normalize_var = tk.BooleanVar(value=False)
        self.lufs_var = tk.StringVar(value="Tự động (Theo thể loại)")
        self.overwrite_var = tk.BooleanVar(value=False)
        self.keep_tree_var = tk.BooleanVar(value=True)
        self.resume_var = tk.BooleanVar(value=True)
        self.export_stems_var = tk.BooleanVar(value=False)
        self.ai_shifts_var = tk.BooleanVar(value=False)
        self.package_rar_var = tk.BooleanVar(value=True)
        self.trim_silence_var = tk.BooleanVar(value=False)
        self.sponsorblock_var = tk.BooleanVar(value=False)
        self.split_chapters_var = tk.BooleanVar(value=False)
        self.qa_var = tk.BooleanVar(value=True)
        self.album_rg_var = tk.BooleanVar(value=False)
        self.clip_watch_var = tk.BooleanVar(value=False)
        self.smart_org_var = tk.BooleanVar(value=False)
        self.smart_sort_var = tk.BooleanVar(value=True)
        self.post_action_var = tk.StringVar(value="Thông báo")
        self.auto_cover_var = tk.BooleanVar(value=False)
        self.auto_bpm_key_var = tk.BooleanVar(value=False)
        self.companion_var = tk.StringVar(value="Tắt")
        self.archive_src_var = tk.BooleanVar(value=False)
        self.auto_rules_var = tk.BooleanVar(value=False)
        self.auto_lyrics_var = tk.BooleanVar(value=False)
        self.smart_retry_var = tk.BooleanVar(value=True)
        self.auto_quarantine_var = tk.BooleanVar(value=False)
        self.auto_manifest_var = tk.BooleanVar(value=True)
        self.name_template_var = tk.StringVar(value="")
        self.webhook_url_var = tk.StringVar(value="")
        self.post_cmd_var = tk.StringVar(value="")
        self.auto_fade_var = tk.BooleanVar(value=False)
        self.fix_tags_var = tk.BooleanVar(value=False)
        self.export_previews_var = tk.BooleanVar(value=False)
        self.auto_chapters_var = tk.BooleanVar(value=False)
        self.auto_stereo_fix_var = tk.BooleanVar(value=False)
        self.auto_mood_tag_var = tk.BooleanVar(value=False)
        self.podcast_polish_var = tk.BooleanVar(value=False)
        self.auto_dehum_var = tk.BooleanVar(value=False)
        self.auto_declip_var = tk.BooleanVar(value=False)
        self.auto_monobass_var = tk.BooleanVar(value=False)
        self.analog_warmth_var = tk.StringVar(value="")
        self.ultra_smooth_var = tk.BooleanVar(value=False)
        self.modal_enabled_var = tk.BooleanVar(value=False)
        self.modal_url_var = tk.StringVar(value="")
        self.modal_api_key_var = tk.StringVar(value="")
        self.modal_timeout_var = tk.DoubleVar(value=modal_client.DEFAULT_TIMEOUT_SEC)
        self.filter_text_var = tk.StringVar(value="")
        self.filter_state_var = tk.StringVar(value="Tất cả")
        self.queue_est_var = tk.StringVar(value="")
        self.ref_var = tk.StringVar()
        self.preset_desc_var = tk.StringVar(value="Chọn nhanh 1 cấu hình chuẩn bên trên hoặc tùy chỉnh chi tiết bên dưới.")
        self.desc_var = tk.StringVar(value=CLEAN_DESCRIPTIONS["auto"])
        self.status_var = tk.StringVar(value="Kéo-thả tệp/thư mục, thêm tệp hoặc dán link YouTube rồi bấm Bắt đầu.")

        self._running = False
        self._last_run_used_modal = False
        self._watcher: Any = None
        self._batch_gate = smart_throttle.BatchGate()
        self._sched_cancel = threading.Event()
        self._sched_thread: threading.Thread | None = None
        self._last_clipboard: str = ""
        self._clip_after_id: str | None = None
        self._last_output_dir: Path | None = None
        self._cancel_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_procs: list[subprocess.Popen[str]] = []
        self._dnd_hwnd: int | None = None
        self._dnd_orig_wndproc: Any = None
        self._dnd_proc: Any = None

        frame = ttk.Frame(self, padding=(10, 7))
        frame.pack(fill="both", expand=True)

        # Header
        hdr_row = ttk.Frame(frame)
        hdr_row.pack(side="top", fill="x", pady=(0, 5))
        hdr_left = ttk.Frame(hdr_row)
        hdr_left.pack(side="left", fill="x", expand=True)
        ttk.Label(hdr_left, text="Audio Upsampler & Phục chế AI", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        saved_modal_cfg = modal_client.load_saved_modal_config(_SETTINGS_PATH)
        init_rt_text = (
            "AI Engine: Modal Serverless GPU (Scale-to-Zero) | Không nạp AI lên máy cục bộ"
            if saved_modal_cfg.get("modal_enabled")
            else get_ai_runtime_summary()
        )
        self.runtime_lbl_var = tk.StringVar(value=init_rt_text)
        ttk.Label(hdr_left, textvariable=self.runtime_lbl_var, style="Accent.TLabel", font=("Segoe UI", 9)).pack(anchor="w")
        self.theme_btn = ttk.Button(hdr_row, text="Chế độ Tối", style="Secondary.TButton", command=self._toggle_theme)
        self.theme_btn.pack(side="right", anchor="n")
        ttk.Button(hdr_row, text="Chẩn đoán", style="Secondary.TButton", command=self._run_doctor).pack(
            side="right", anchor="n", padx=(0, 6)
        )
        self.watch_btn = ttk.Button(hdr_row, text="Theo dõi thư mục", style="Secondary.TButton", command=self._toggle_watch_folder)
        self.watch_btn.pack(side="right", anchor="n", padx=(0, 6))
        self.modal_btn = ttk.Button(hdr_row, text="Modal GPU", style="Secondary.TButton", command=self._open_modal_settings_dialog)
        self.modal_btn.pack(side="right", anchor="n", padx=(0, 6))

        # Card 1: Quick Presets (2x4 curated smart workflows)
        preset_card = ttk.LabelFrame(frame, text="Preset nhanh (1-Click)", style="Card.TLabelframe")
        preset_card.pack(side="top", fill="x", pady=(0, 3))
        preset_grid = ttk.Frame(preset_card, style="Card.TFrame")
        preset_grid.pack(fill="x")
        for col_i in range(4):
            preset_grid.columnconfigure(col_i, weight=1, uniform="preset")
        for idx_p, (p_key, p_cfg) in enumerate(QUICK_PRESETS.items()):
            r_p, c_p = idx_p // 4, idx_p % 4
            btn = ttk.Button(
                preset_grid,
                text=str(p_cfg["title"]),
                style="Preset.TButton",
                command=lambda k=p_key: self._apply_quick_preset(k),
            )
            btn.grid(row=r_p, column=c_p, sticky="ew", padx=(0 if c_p == 0 else 6, 0), pady=(0 if r_p == 0 else 5, 0))
            self._preset_btns[p_key] = btn
        preset_foot = ttk.Frame(preset_card, style="Card.TFrame")
        preset_foot.pack(fill="x", pady=(4, 0))
        ttk.Label(
            preset_foot, textvariable=self.preset_desc_var, style="Card.Muted.TLabel", font=("Segoe UI", 8)
        ).pack(side="left", fill="x", expand=True)
        self.smart_btn = ttk.Button(
            preset_foot, text="Gợi ý thông minh", style="Secondary.TButton", command=self._smart_recommend_preset
        )
        self.smart_btn.pack(side="right", padx=(8, 0))
        ttk.Button(
            preset_foot, text="Nạp Profile...", style="Secondary.TButton", command=self._import_profile
        ).pack(side="right", padx=(6, 0))
        ttk.Button(
            preset_foot, text="Lưu Profile...", style="Secondary.TButton", command=self._export_profile
        ).pack(side="right", padx=(6, 0))

        # Card 2: Input Sources & Queue (packed after bottom-anchored cards so Action bar never clips)
        src_card = ttk.LabelFrame(frame, text="Nguồn đầu vào & Hàng đợi", style="Card.TLabelframe")

        btn_row = ttk.Frame(src_card, style="Card.TFrame")
        btn_row.pack(fill="x", pady=(0, 3))
        left_btns = ttk.Frame(btn_row, style="Card.TFrame")
        left_btns.pack(side="left")
        ttk.Button(left_btns, text="Thêm tệp...", command=self._add_files).pack(side="left")
        ttk.Button(left_btns, text="Thêm thư mục...", command=self._add_folder).pack(side="left", padx=(6, 0))
        ttk.Button(left_btns, text="Xóa chọn", style="Secondary.TButton", command=self._remove_selected).pack(side="left", padx=(6, 0))
        ttk.Button(left_btns, text="Xóa hết", style="Secondary.TButton", command=self._clear).pack(side="left", padx=(6, 0))
        self.retry_btn = ttk.Button(left_btns, text="Thử lại lỗi", style="Secondary.TButton", command=self._retry_failed, state="disabled")
        self.retry_btn.pack(side="left", padx=(6, 0))

        right_btns = ttk.Frame(btn_row, style="Card.TFrame")
        right_btns.pack(side="right")
        ttk.Button(right_btns, text="Kiểm tra file", style="Secondary.TButton", command=self._inspect_selected).pack(side="left")
        ttk.Button(right_btns, text="Soi phổ", style="Secondary.TButton", command=self._open_spectrum).pack(side="left", padx=(6, 0))
        ttk.Button(right_btns, text="Nghe A/B", style="Secondary.TButton", command=self._open_ab_player).pack(side="left", padx=(6, 0))
        self.tools_btn = ttk.Button(right_btns, text="Công cụ ▾", style="Secondary.TButton", command=self._open_tools_menu)
        self._tools_menu = tk.Menu(self, tearoff=0)
        self._tools_menu.add_command(label="Quét Fake Lossless toàn hàng đợi", command=self._scan_queue_triage)
        self._tools_menu.add_command(label="Tìm bài trùng âm thanh (Giữ bản nét nhất)", command=self._find_acoustic_duplicates)
        self._tools_menu.add_command(label="Sắp xếp Hòa âm DJ (Camelot/BPM)", command=self._harmonic_sort_queue)
        self._tools_menu.add_command(label="Tự tách bài theo khoảng lặng (Vinyl/Mixset)", command=self._split_selected_by_silence)
        self._tools_menu.add_command(label="Gộp hàng đợi thành Mix mượt + .CUE...", command=self._merge_queue_to_mix)
        self._tools_menu.add_separator()
        self._tools_menu.add_command(label="Xác thực toàn vẹn (SHA-256)...", command=self._verify_manifest_dialog)
        self._tools_menu.add_command(label="Hẹn giờ tự chạy batch...", command=self._schedule_batch_dialog)
        self._tools_menu.add_command(label="Cài đặt Mẫu tên / Webhook...", command=self._open_automation_settings_dialog)
        self._tools_menu.add_command(label="Mở thư mục cách ly (_quarantine)", command=self._open_quarantine_dir)
        self._tools_menu.add_separator()
        self._tools_menu.add_command(label="Kiểm toán độ lớn EBU R128 / Album...", command=self._audit_loudness_queue)
        self._tools_menu.add_command(label="Đồng bộ thư viện thông minh (Sync)...", command=self._smart_sync_folder)
        self._tools_menu.add_command(label="Sửa lỗi font Tag hàng loạt (Mojibake)...", command=self._batch_fix_tags)
        self._tools_menu.add_command(label="Tự tạo Chapter & .CUE cho bài chọn", command=self._generate_auto_chapters)
        self._tools_menu.add_command(label="Xuất đoạn Highlight 30s (Preview)...", command=self._export_queue_previews)
        self._tools_menu.add_command(label="Đo tốc độ máy & Gợi ý (Benchmark)", command=self._run_benchmark)
        self._adv_menu = tk.Menu(self._tools_menu, tearoff=0)
        self._adv_menu.add_command(label="Kiểm tra Stereo / Ngược pha / Lệch kênh...", command=self._audit_stereo_queue)
        self._adv_menu.add_command(label="Phân loại Thể loại & Mood (Auto-Mood)...", command=self._classify_queue_mood)
        self._adv_menu.add_command(label="Tự tạo các Playlist thông minh (_playlists/)...", command=self._build_smart_playlists_dialog)
        self._adv_menu.add_command(label="Tối ưu ảnh bìa 1:1 vuông HD trong thư mục...", command=self._optimize_covers_dialog)
        self._adv_menu.add_command(label="Dọn rác thư viện nhạc (Temp / 0-byte / Rỗng)...", command=self._clean_library_dialog)
        self._adv_menu.add_separator()
        self._adv_menu.add_command(label="Thống kê thư viện & Lịch sử AI (Dashboard)", command=self._show_stats_dashboard)
        self._adv_menu.add_command(label="Sao lưu cấu hình & Luật AI (.ZIP)...", command=self._backup_config_dialog)
        self._adv_menu.add_command(label="Khôi phục cấu hình từ .ZIP...", command=self._restore_config_dialog)
        self._adv_menu.add_separator()
        self._adv_menu.add_command(label="Chấm điểm chất lượng Master (A+ đến F)...", command=self._grade_queue_quality)
        self._adv_menu.add_command(label="Tự tạo Profile chuẩn từ thư mục nhạc mẫu...", command=self._synthesize_profile_dialog)
        self._adv_menu.add_command(label="Tự sắp xếp thư viện nhạc (Có Undo)...", command=self._organize_library_dialog)
        self._adv_menu.add_command(label="Hoàn tác sắp xếp thư viện (Undo)...", command=self._undo_organize_dialog)
        self._adv_menu.add_command(label="Chỉnh lệch thời gian Lyric (.LRC)...", command=self._shift_lrc_dialog)
        self._tools_menu.add_cascade(label="Tự động hóa nâng cao", menu=self._adv_menu)
        self._lib_menu = tk.Menu(self._tools_menu, tearoff=0)
        self._lib_menu.add_command(label="Nạp kịch bản tự động hóa (Recipes)...", command=self._apply_recipe_dialog)
        self._lib_menu.add_command(label="Sao chép lệnh CLI từ cấu hình hiện tại", command=self._copy_cli_command)
        self._lib_menu.add_separator()
        self._lib_menu.add_command(label="Tìm các bài chất lượng thấp cần nâng cấp AI...", command=self._find_upgrade_candidates_dialog)
        self._lib_menu.add_command(label="Kiểm tra thứ tự Track trong Album...", command=self._inspect_album_seq_dialog)
        self._lib_menu.add_command(label="Xuất trang nghe nhạc HTML5 (Web Gallery)...", command=self._export_web_gallery_dialog)
        self._lib_menu.add_command(label="Xuất danh mục kho nhạc (CSV / MD / JSON)...", command=self._export_catalog_dialog)
        self._lib_menu.add_command(label="Đóng gói Album Release (.ZIP + SHA-256)...", command=self._package_release_dialog)
        self._tools_menu.add_cascade(label="Thư viện & Xuất bản", menu=self._lib_menu)
        self._tools_menu.add_separator()
        self._tools_menu.add_command(label="So sánh QA (Trước / Sau)", command=self._compare_qa)
        self._tools_menu.add_command(label="Xuất ảnh phổ Trước/Sau (.PNG)", command=self._export_spectrum_png)
        self._tools_menu.add_command(label="Kiểm tra mô hình AI (ONNX)", command=self._check_ai_models)
        self.tools_btn.pack(side="left", padx=(6, 0))

        yt_body = ttk.Frame(src_card, style="Card.TFrame")
        yt_body.pack(fill="x", pady=(0, 3))
        yt_left_lbl = ttk.Frame(yt_body, style="Card.TFrame")
        yt_left_lbl.pack(side="left", padx=(0, 6), fill="y")
        ttk.Label(yt_left_lbl, text="Link YT:", style="Card.TLabel").pack(anchor="w")
        ttk.Label(yt_left_lbl, textvariable=self.yt_count_var, style="Card.Accent.TLabel", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        yt_text_wrap = ttk.Frame(yt_body, style="Card.TFrame")
        yt_text_wrap.pack(side="left", fill="both", expand=True)
        self.yt_text = tk.Text(
            yt_text_wrap,
            height=2,
            wrap="none",
            bg=p["surface"],
            fg=p["fg"],
            insertbackground=p["fg"],
            selectbackground=p["accent"],
            selectforeground="#ffffff",
            relief="flat",
            highlightthickness=1,
            highlightbackground=p["border"],
            highlightcolor=p["accent"],
            font=("Consolas", 9),
        )
        yt_sb = ttk.Scrollbar(yt_text_wrap, orient="vertical", command=self.yt_text.yview)
        self.yt_text.configure(yscrollcommand=yt_sb.set)
        self.yt_text.pack(side="left", fill="both", expand=True)
        yt_sb.pack(side="right", fill="y")
        self.yt_text.bind("<KeyRelease>", self._update_yt_count)
        self.yt_text.bind("<<Paste>>", lambda _e: self.after(10, self._update_yt_count))

        yt_btns = ttk.Frame(yt_body, style="Card.TFrame")
        yt_btns.pack(side="left", padx=(8, 0))
        ttk.Checkbutton(
            yt_btns,
            text="Clipboard",
            style="Card.TCheckbutton",
            variable=self.clip_watch_var,
            command=self._on_toggle_clip_watch,
        ).pack(side="left", padx=(0, 6))
        self.yt_load_btn = ttk.Button(yt_btns, text="Nạp .txt...", style="Secondary.TButton", command=self._load_yt_file)
        self.yt_load_btn.pack(side="left", padx=(0, 4))
        ttk.Button(yt_btns, text="Xóa", style="Secondary.TButton", command=self._clear_yt).pack(side="left", padx=(0, 4))
        self.yt_update_btn = ttk.Button(yt_btns, text="Upd yt-dlp", style="Secondary.TButton", command=self._update_ytdlp)
        self.yt_update_btn.pack(side="left")

        filter_row = ttk.Frame(src_card, style="Card.TFrame")
        filter_row.pack(fill="x", pady=(0, 2))
        ttk.Label(filter_row, text="Lọc:", style="Card.Muted.TLabel").pack(side="left")
        ttk.Entry(filter_row, textvariable=self.filter_text_var, width=24).pack(side="left", padx=(6, 6))
        ttk.Combobox(
            filter_row,
            textvariable=self.filter_state_var,
            state="readonly",
            values=("Tất cả", "Chờ", "Xong", "Lỗi", "Bỏ qua"),
            width=9,
        ).pack(side="left")
        ttk.Label(filter_row, textvariable=self.queue_est_var, style="Card.Muted.TLabel", font=("Segoe UI", 8)).pack(
            side="right"
        )
        self.filter_text_var.trace_add("write", lambda *_a: self._apply_queue_filter())
        self.filter_state_var.trace_add("write", lambda *_a: self._apply_queue_filter())

        queue_wrap = ttk.Frame(src_card, style="Card.TFrame")
        queue_wrap.pack(fill="both", expand=True)
        self.queue_tree = ttk.Treeview(
            queue_wrap,
            columns=("file", "status", "elapsed", "output"),
            show="headings",
            selectmode="extended",
            height=5,
        )
        self.queue_tree.heading("file", text="Tệp nguồn", anchor="w")
        self.queue_tree.heading("status", text="Trạng thái", anchor="w")
        self.queue_tree.heading("elapsed", text="Thời gian", anchor="e")
        self.queue_tree.heading("output", text="Đầu ra", anchor="w")
        self.queue_tree.column("file", width=330, anchor="w")
        self.queue_tree.column("status", width=175, anchor="w", stretch=False)
        self.queue_tree.column("elapsed", width=80, anchor="e", stretch=False)
        self.queue_tree.column("output", width=310, anchor="w")
        self.queue_tree.tag_configure("pending", foreground=p["muted"])
        self.queue_tree.tag_configure("running", foreground=p["accent"])
        self.queue_tree.tag_configure("done", foreground=p["success"])
        self.queue_tree.tag_configure("skip", foreground=p["warn"])
        self.queue_tree.tag_configure("error", foreground=p["error"])
        q_sb = ttk.Scrollbar(queue_wrap, orient="vertical", command=self.queue_tree.yview)
        self.queue_tree.configure(yscrollcommand=q_sb.set)
        self.queue_tree.pack(side="left", fill="both", expand=True)
        q_sb.pack(side="right", fill="y")

        self._queue_menu = tk.Menu(self, tearoff=0)
        self._queue_menu.add_command(label="Kiểm tra thông số & Fake Lossless", command=self._inspect_selected)
        self._queue_menu.add_command(label="Quét Fake Lossless toàn hàng đợi", command=self._scan_queue_triage)
        self._queue_menu.add_command(label="Tìm bài trùng âm thanh (Giữ bản nét nhất)", command=self._find_acoustic_duplicates)
        self._queue_menu.add_command(label="Sắp xếp Hòa âm DJ (Camelot/BPM)", command=self._harmonic_sort_queue)
        self._queue_menu.add_command(label="Tự tách bài theo khoảng lặng (Vinyl/Mixset)", command=self._split_selected_by_silence)
        self._queue_menu.add_command(label="Gộp hàng đợi thành Mix mượt + .CUE...", command=self._merge_queue_to_mix)
        self._queue_menu.add_command(label="Soi phổ tần số", command=self._open_spectrum)
        self._queue_menu.add_command(label="Xuất ảnh phổ Trước/Sau (.PNG)", command=self._export_spectrum_png)
        self._queue_menu.add_command(label="Nghe đối chiếu A/B", command=self._open_ab_player)
        self._queue_menu.add_separator()
        self._queue_menu.add_command(label="Mở thư mục chứa file", command=self._open_selected_folder)
        self._queue_menu.add_command(label="Xóa mục chọn", command=self._remove_selected)
        self.queue_tree.bind("<Button-3>", self._show_queue_context_menu)
        self.queue_tree.bind("<Delete>", lambda _e: self._remove_selected())
        self.queue_tree.bind("<Control-a>", self._select_all_queue)
        self.queue_tree.bind("<Double-1>", lambda _e: self._inspect_selected())

        # Card 3: 2-Column Balanced Settings (Audio/AI + Tabbed Options)
        settings_row = ttk.Frame(frame)
        settings_row.columnconfigure(0, weight=5, uniform="cfg")
        settings_row.columnconfigure(1, weight=5, uniform="cfg")

        audio_card = ttk.LabelFrame(settings_row, text="Cấu hình Âm thanh & AI", style="Card.TLabelframe")
        audio_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        audio_card.columnconfigure(1, weight=1)

        ttk.Label(audio_card, text="Đầu ra:", style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 5))
        r0_right = ttk.Frame(audio_card, style="Card.TFrame")
        r0_right.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=(0, 5))
        fmt_cb = ttk.Combobox(
            r0_right, textvariable=self.format_var, state="readonly",
            values=tuple(FORMAT_LABEL_TO_KEY.keys()), width=26,
        )
        fmt_cb.pack(side="left", fill="x", expand=True)
        fmt_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_queue_estimate())
        ttk.Label(r0_right, text="Rate:", style="Card.TLabel").pack(side="left", padx=(10, 4))
        rate_cb = ttk.Combobox(
            r0_right, textvariable=self.rate_var, state="readonly",
            values=("Tự động (Tối ưu)", "Giữ nguyên", "48000 Hz", "88200 Hz", "96000 Hz", "176400 Hz", "192000 Hz"), width=16,
        )
        rate_cb.pack(side="left")
        rate_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_queue_estimate())

        ttk.Checkbutton(
            audio_card, text="Chuẩn hóa:", style="Card.TCheckbutton", variable=self.normalize_var
        ).grid(row=1, column=0, sticky="w", pady=(0, 5))
        r1_right = ttk.Frame(audio_card, style="Card.TFrame")
        r1_right.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(0, 5))
        ttk.Combobox(
            r1_right, textvariable=self.lufs_var, state="readonly",
            values=tuple(LUFS_PRESETS.keys()), width=27,
        ).pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(
            r1_right, text="Ghi đè", style="Card.TCheckbutton", variable=self.overwrite_var
        ).pack(side="left", padx=(10, 0))

        ttk.Label(audio_card, text="Xử lý AI:", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=(0, 5))
        clean_cb = ttk.Combobox(
            audio_card, textvariable=self.clean_var, state="readonly",
            values=tuple(CLEAN_LABEL_TO_KEY.keys()), width=44,
        )
        clean_cb.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=(0, 5))
        clean_cb.bind("<<ComboboxSelected>>", self._on_clean_change)

        ttk.Label(
            audio_card, textvariable=self.desc_var, style="Card.Muted.TLabel", wraplength=430, justify="left"
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(2, 0))

        opt_card = ttk.LabelFrame(settings_row, text="Tùy chọn Thông minh, AI & YouTube", style="Card.TLabelframe")
        opt_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        opt_card.columnconfigure(0, weight=1)
        opt_card.rowconfigure(0, weight=1)

        self.opt_nb = ttk.Notebook(opt_card, style="Card.TNotebook")
        self.opt_nb.grid(row=0, column=0, sticky="nsew")

        # Tab 1: Smart Automation & Export
        tab_auto = ttk.Frame(self.opt_nb, style="Card.TFrame", padding=(6, 4))
        tab_auto.columnconfigure(0, weight=1, uniform="t1")
        tab_auto.columnconfigure(1, weight=1, uniform="t1")
        auto_chks = [
            ("Bỏ qua file đã xong (Resume)", self.resume_var),
            ("Kiểm định đầu ra (Auto-QA)", self.qa_var),
            ("Tự lọc tên & xếp Nghệ sĩ", self.smart_org_var),
            ("Tự xếp bài ngắn chạy trước", self.smart_sort_var),
            ("Tự tải ảnh bìa HD (iTunes)", self.auto_cover_var),
            ("Tự đo & ghi thẻ BPM/Key (DJ)", self.auto_bpm_key_var),
            ("Giữ cấu trúc thư mục con", self.keep_tree_var),
            ("Tự cất file gốc sau xong", self.archive_src_var),
        ]
        for idx, (lbl, var) in enumerate(auto_chks):
            ttk.Checkbutton(tab_auto, text=lbl, style="Card.TCheckbutton", variable=var).grid(
                row=idx // 2, column=idx % 2, sticky="w", padx=(0, 8), pady=1
            )
        ck_row = ttk.Frame(tab_auto, style="Card.TFrame")
        ck_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Label(ck_row, text="Bản phụ:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            ck_row,
            textvariable=self.companion_var,
            state="readonly",
            values=("Tắt", "M4A 256k", "Opus 192k", "MP3 320k"),
            width=11,
        ).pack(side="left", padx=(4, 12))
        ttk.Label(ck_row, text="Sau khi xong:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            ck_row,
            textvariable=self.post_action_var,
            state="readonly",
            values=("Thông báo", "Mở thư mục xuất", "Ngủ máy (Sleep)"),
            width=16,
        ).pack(side="left", padx=(4, 0))
        self.opt_nb.add(tab_auto, text="Tự động & Đầu ra")

        # Tab 2: AI & Quality
        tab_ai = ttk.Frame(self.opt_nb, style="Card.TFrame", padding=(8, 6))
        tab_ai.columnconfigure(0, weight=1, uniform="t2")
        tab_ai.columnconfigure(1, weight=1, uniform="t2")
        ai_chks = [
            ("AI siêu nét (2x Shift)", self.ai_shifts_var),
            ("Lưu riêng lớp AI (Stems)", self.export_stems_var),
            ("Cắt lặng đầu/cuối", self.trim_silence_var),
            ("ReplayGain Album", self.album_rg_var),
            ("Đóng gói .RAR (Nhạc+Lyric+Cover)", self.package_rar_var),
            ("Tự đổi cấu hình theo bài (Rules)", self.auto_rules_var),
            ("Tự nhúng lời bài hát (LRCLIB)", self.auto_lyrics_var),
            ("Tự cứu lỗi AI khi chạy batch", self.smart_retry_var),
            ("Tự cách ly bài lỗi QA", self.auto_quarantine_var),
            ("Xuất Manifest & SHA-256", self.auto_manifest_var),
        ]
        for idx, (lbl, var) in enumerate(ai_chks):
            ttk.Checkbutton(tab_ai, text=lbl, style="Card.TCheckbutton", variable=var).grid(
                row=idx // 2, column=idx % 2, sticky="w", padx=(0, 8), pady=1
            )
        self.opt_nb.add(tab_ai, text="AI & Chất lượng")

        # Tab 3: YouTube
        tab_yt = ttk.Frame(self.opt_nb, style="Card.TFrame", padding=(8, 6))
        tab_yt.columnconfigure(0, weight=1, uniform="t3")
        tab_yt.columnconfigure(1, weight=1, uniform="t3")
        yt_chks = [
            ("Bỏ intro YT (SponsorBlock)", self.sponsorblock_var),
            ("Tách Chapter YouTube", self.split_chapters_var),
            ("Tự bắt link YT (Clipboard)", self.clip_watch_var),
        ]
        for idx, (lbl, var) in enumerate(yt_chks):
            ttk.Checkbutton(tab_yt, text=lbl, style="Card.TCheckbutton", variable=var).grid(
                row=idx // 2, column=idx % 2, sticky="w", padx=(0, 8), pady=3
            )
        yt_ck_row = ttk.Frame(tab_yt, style="Card.TFrame")
        yt_ck_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Label(yt_ck_row, text="Cookies trình duyệt (YouTube):", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            yt_ck_row,
            textvariable=self.yt_cookies_var,
            state="readonly",
            values=("Tắt", "chrome", "edge", "firefox", "brave"),
            width=12,
        ).pack(side="left", padx=(6, 0))
        self.opt_nb.add(tab_yt, text="YouTube")

        # Card 4: Output Paths & Execution (packed bottom-first so always visible)
        out_card = ttk.LabelFrame(frame, text="Đầu ra & Thực thi", style="Card.TLabelframe")
        out_card.columnconfigure(0, weight=1)

        paths_row = ttk.Frame(out_card, style="Card.TFrame")
        paths_row.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        paths_row.columnconfigure(1, weight=3)
        paths_row.columnconfigure(4, weight=2)

        ttk.Label(paths_row, text="Thư mục xuất:", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(paths_row, textvariable=self.output_var).grid(row=0, column=1, sticky="ew", padx=(6, 4))
        out_btns = ttk.Frame(paths_row, style="Card.TFrame")
        out_btns.grid(row=0, column=2, sticky="e", padx=(0, 12))
        ttk.Button(out_btns, text="Chọn...", style="Secondary.TButton", command=self._browse_out).pack(side="left")
        ttk.Button(out_btns, text="Mở", style="Secondary.TButton", command=self._open_out_dir).pack(side="left", padx=(4, 0))

        ttk.Label(paths_row, text="Bài mẫu:", style="Card.TLabel").grid(row=0, column=3, sticky="w")
        ttk.Entry(paths_row, textvariable=self.ref_var).grid(row=0, column=4, sticky="ew", padx=(6, 4))
        ref_btns = ttk.Frame(paths_row, style="Card.TFrame")
        ref_btns.grid(row=0, column=5, sticky="e")
        ttk.Button(ref_btns, text="Chọn...", style="Secondary.TButton", command=self._browse_ref).pack(side="left")
        ttk.Button(ref_btns, text="Xóa", style="Secondary.TButton", command=lambda: self.ref_var.set("")).pack(side="left", padx=(4, 0))

        act_row = ttk.Frame(out_card, style="Card.TFrame")
        act_row.grid(row=1, column=0, sticky="ew", pady=(0, 2))
        self.bar = ttk.Progressbar(act_row, mode="determinate")
        self.bar.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.start_btn = ttk.Button(act_row, text="Bắt đầu Nội bộ", style="Secondary.TButton", width=15, command=lambda: self._start(use_modal=False))
        self.start_btn.pack(side="left")
        self.start_modal_btn = ttk.Button(act_row, text="Bắt đầu Modal", style="Accent.TButton", width=15, command=lambda: self._start(use_modal=True))
        self.start_modal_btn.pack(side="left", padx=(6, 0))
        self.pause_btn = ttk.Button(act_row, text="Tạm dừng", style="Secondary.TButton", width=10, command=self._toggle_pause, state="disabled")
        self.pause_btn.pack(side="left", padx=(6, 0))
        self.cancel_btn = ttk.Button(act_row, text="Hủy", style="Danger.TButton", width=9, command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=(6, 0))

        ttk.Label(out_card, textvariable=self.status_var, style="Card.Muted.TLabel").grid(
            row=2, column=0, sticky="w", pady=(1, 0)
        )

        out_card.pack(side="bottom", fill="x")
        settings_row.pack(side="bottom", fill="x", pady=(0, 3))
        src_card.pack(side="top", fill="both", expand=True, pady=(0, 3))

        self._load_settings()
        self._restore_session()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if os.name == "nt":
            self.update_idletasks()
            self._enable_win32_drag_drop()

    def _enable_win32_drag_drop(self) -> None:
        """Enable native Windows Explorer file/folder drag & drop via WM_DROPFILES."""
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            hwnd = user32.GetParent(self.winfo_id()) or self.winfo_id()
            if not hwnd:
                return

            shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
            GWLP_WNDPROC = -4
            WM_DROPFILES = 0x0233

            WNDPROC = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
            )
            user32.CallWindowProcW.argtypes = [
                ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
            ]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
            user32.SetWindowLongPtrW.restype = ctypes.c_void_p
            shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
            shell32.DragQueryFileW.restype = wintypes.UINT
            shell32.DragFinish.argtypes = [ctypes.c_void_p]
            shell32.DragFinish.restype = None

            orig_proc = self._dnd_orig_wndproc

            def _wndproc(h: Any, msg: int, wp: int, lp: int) -> int:
                if msg == WM_DROPFILES:
                    hdrop = ctypes.c_void_p(wp)
                    count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
                    dropped: list[Path] = []
                    for i in range(count):
                        nchars = shell32.DragQueryFileW(hdrop, i, None, 0) + 1
                        buf = ctypes.create_unicode_buffer(nchars)
                        shell32.DragQueryFileW(hdrop, i, buf, nchars)
                        if buf.value:
                            dropped.append(Path(buf.value))
                    shell32.DragFinish(hdrop)
                    if dropped:
                        self.after(0, lambda ps=dropped: self._add_paths_async(ps))
                    return 0
                return user32.CallWindowProcW(self._dnd_orig_wndproc, h, msg, wp, lp)

            self._dnd_proc = WNDPROC(_wndproc)
            self._dnd_hwnd = int(hwnd)
            self._dnd_orig_wndproc = user32.SetWindowLongPtrW(
                wintypes.HWND(hwnd), GWLP_WNDPROC, ctypes.cast(self._dnd_proc, ctypes.c_void_p)
            )
        except Exception:
            self._dnd_hwnd = None
            self._dnd_proc = None

    def _apply_ui_colors(self) -> None:
        p = apply_theme(self, self._theme_mode)
        self.yt_text.configure(
            bg=p["surface"],
            fg=p["fg"],
            insertbackground=p["fg"],
            selectbackground=p["accent"],
            highlightbackground=p["border"],
            highlightcolor=p["accent"],
        )
        for tag, key in (("pending", "muted"), ("running", "accent"), ("done", "success"), ("skip", "warn"), ("error", "error")):
            self.queue_tree.tag_configure(tag, foreground=p[key])
        for m in (self._queue_menu, self._tools_menu, self._adv_menu, self._lib_menu):
            m.configure(
                bg=p["panel"],
                fg=p["fg"],
                activebackground=p["accent"],
                activeforeground="#ffffff",
                borderwidth=1,
            )
        self._refresh_preset_buttons()
        self.theme_btn.configure(text="Chế độ Sáng" if self._theme_mode == "dark" else "Chế độ Tối")

    def _refresh_preset_buttons(self) -> None:
        for k, btn in self._preset_btns.items():
            btn.configure(style="ActivePreset.TButton" if k == self._active_preset else "Preset.TButton")

    def _toggle_theme(self) -> None:
        self._theme_mode = "dark" if self._theme_mode == "light" else "light"
        self._apply_ui_colors()
        self._save_settings()

    def _on_clean_change(self, _event: Any = None) -> None:
        key = CLEAN_LABEL_TO_KEY.get(self.clean_var.get(), "off")
        self.desc_var.set(CLEAN_DESCRIPTIONS.get(key, ""))
        self._refresh_queue_estimate()

    def _refresh_queue_estimate(self) -> None:
        if bool(self.modal_enabled_var.get()):
            has_gpu = True
        else:
            try:
                import ai_ort

                has_gpu = ai_ort.has_gpu_provider(ai_ort.get_ort_providers())
            except Exception:
                has_gpu = False
        fmt = FORMAT_LABEL_TO_KEY.get(self.format_var.get(), "flac16")
        clean = CLEAN_LABEL_TO_KEY.get(self.clean_var.get(), "auto")
        rate_str = self.rate_var.get()
        sr = 48000 if rate_str in ("Tự động (Tối ưu)", "Giữ nguyên") else int(rate_str.split()[0])
        res = smart_estimator.summarize_queue_estimate(self.files, fmt, sr, clean, has_gpu=has_gpu)
        self.queue_est_var.set(str(res.get("label") or ""))

    def _save_session(self) -> None:
        try:
            import yt_download

            pending = [
                f for idx, f in enumerate(self.files)
                if idx >= len(self._row_iids) or self._row_states.get(self._row_iids[idx]) != "done"
            ]
            yt_urls, _ = yt_download.parse_youtube_urls(self._get_yt_raw())
            smart_session.save_queue_session(pending, yt_urls)
        except Exception:
            pass

    def _restore_session(self) -> None:
        try:
            restored_files, restored_yt = smart_session.load_queue_session()
            if restored_files:
                self._add_paths(restored_files)
            if restored_yt:
                cur = self._get_yt_raw().strip()
                merged = [*([cur] if cur else []), *restored_yt]
                self.yt_text.delete("1.0", "end")
                self.yt_text.insert("1.0", "\n".join(merged))
                self._update_yt_count()
            if restored_files or restored_yt:
                self.status_var.set(f"Đã khôi phục phiên trước: {len(restored_files)} tệp, {len(restored_yt)} link YT.")
        except Exception:
            pass

    def _build_settings_payload(self) -> dict[str, Any]:
        """Collect all GUI settings into a JSON-serializable dict."""
        return {
            "output_dir": self.output_var.get(),
            "rate": self.rate_var.get(),
            "format": self.format_var.get(),
            "clean": self.clean_var.get(),
            "reference": self.ref_var.get(),
            "lufs_target": self.lufs_var.get(),
            "yt_cookies": self.yt_cookies_var.get(),
            "theme": self._theme_mode,
            "active_preset": self._active_preset or "",
            "normalize": bool(self.normalize_var.get()),
            "overwrite": bool(self.overwrite_var.get()),
            "keep_tree": bool(self.keep_tree_var.get()),
            "resume": bool(self.resume_var.get()),
            "export_stems": bool(self.export_stems_var.get()),
            "ai_shifts": bool(self.ai_shifts_var.get()),
            "package_rar": bool(self.package_rar_var.get()),
            "trim_silence": bool(self.trim_silence_var.get()),
            "sponsorblock": bool(self.sponsorblock_var.get()),
            "split_chapters": bool(self.split_chapters_var.get()),
            "qa": bool(self.qa_var.get()),
            "album_rg": bool(self.album_rg_var.get()),
            "clip_watch": bool(self.clip_watch_var.get()),
            "smart_organize": bool(self.smart_org_var.get()),
            "smart_sort": bool(self.smart_sort_var.get()),
            "auto_cover": bool(self.auto_cover_var.get()),
            "auto_bpm_key": bool(self.auto_bpm_key_var.get()),
            "companion_format": self.companion_var.get(),
            "archive_originals": bool(self.archive_src_var.get()),
            "auto_rules": bool(self.auto_rules_var.get()),
            "auto_lyrics": bool(self.auto_lyrics_var.get()),
            "smart_retry": bool(self.smart_retry_var.get()),
            "auto_quarantine": bool(self.auto_quarantine_var.get()),
            "auto_manifest": bool(self.auto_manifest_var.get()),
            "auto_fade": bool(self.auto_fade_var.get()),
            "fix_tags": bool(self.fix_tags_var.get()),
            "export_previews": bool(self.export_previews_var.get()),
            "auto_chapters": bool(self.auto_chapters_var.get()),
            "auto_stereo_fix": bool(self.auto_stereo_fix_var.get()),
            "auto_mood_tag": bool(self.auto_mood_tag_var.get()),
            "podcast_polish": bool(self.podcast_polish_var.get()),
            "auto_dehum": bool(self.auto_dehum_var.get()),
            "auto_declip": bool(self.auto_declip_var.get()),
            "auto_monobass": bool(self.auto_monobass_var.get()),
            "analog_warmth": self.analog_warmth_var.get(),
            "ultra_smooth": bool(self.ultra_smooth_var.get()),
            "modal_enabled": bool(self.modal_enabled_var.get()),
            "modal_url": self.modal_url_var.get(),
            "modal_api_key": self.modal_api_key_var.get(),
            "modal_timeout": max(600.0, float(self.modal_timeout_var.get())),
            "name_template": self.name_template_var.get(),
            "webhook_url": self.webhook_url_var.get(),
            "post_cmd": self.post_cmd_var.get(),
            "post_action": self.post_action_var.get(),
        }

    def _apply_settings_payload(self, data: dict[str, Any]) -> None:
        """Apply a settings dict loaded from upsample_settings.json or a custom profile."""
        for key, var in (
            ("output_dir", self.output_var),
            ("rate", self.rate_var),
            ("format", self.format_var),
            ("clean", self.clean_var),
            ("reference", self.ref_var),
            ("lufs_target", self.lufs_var),
            ("yt_cookies", self.yt_cookies_var),
            ("companion_format", self.companion_var),
            ("name_template", self.name_template_var),
            ("webhook_url", self.webhook_url_var),
            ("post_cmd", self.post_cmd_var),
            ("analog_warmth", self.analog_warmth_var),
            ("modal_url", self.modal_url_var),
            ("modal_api_key", self.modal_api_key_var),
            ("post_action", self.post_action_var),
        ):
            val = data.get(key)
            if isinstance(val, str):
                var.set(val)
        for key, var in (
            ("normalize", self.normalize_var),
            ("overwrite", self.overwrite_var),
            ("keep_tree", self.keep_tree_var),
            ("resume", self.resume_var),
            ("export_stems", self.export_stems_var),
            ("ai_shifts", self.ai_shifts_var),
            ("package_rar", self.package_rar_var),
            ("trim_silence", self.trim_silence_var),
            ("sponsorblock", self.sponsorblock_var),
            ("split_chapters", self.split_chapters_var),
            ("qa", self.qa_var),
            ("album_rg", self.album_rg_var),
            ("clip_watch", self.clip_watch_var),
            ("smart_organize", self.smart_org_var),
            ("smart_sort", self.smart_sort_var),
            ("auto_cover", self.auto_cover_var),
            ("auto_bpm_key", self.auto_bpm_key_var),
            ("archive_originals", self.archive_src_var),
            ("auto_rules", self.auto_rules_var),
            ("auto_lyrics", self.auto_lyrics_var),
            ("smart_retry", self.smart_retry_var),
            ("auto_quarantine", self.auto_quarantine_var),
            ("auto_manifest", self.auto_manifest_var),
            ("auto_fade", self.auto_fade_var),
            ("fix_tags", self.fix_tags_var),
            ("export_previews", self.export_previews_var),
            ("auto_chapters", self.auto_chapters_var),
            ("auto_stereo_fix", self.auto_stereo_fix_var),
            ("auto_mood_tag", self.auto_mood_tag_var),
            ("podcast_polish", self.podcast_polish_var),
            ("auto_dehum", self.auto_dehum_var),
            ("auto_declip", self.auto_declip_var),
            ("auto_monobass", self.auto_monobass_var),
            ("ultra_smooth", self.ultra_smooth_var),
            ("modal_enabled", self.modal_enabled_var),
        ):
            val = data.get(key)
            if isinstance(val, bool):
                var.set(val)
        mt_val = data.get("modal_timeout")
        if isinstance(mt_val, (int, float)):
            self.modal_timeout_var.set(max(600.0, float(mt_val)))
        theme_val = data.get("theme")
        if isinstance(theme_val, str) and theme_val.lower() in {"light", "dark"}:
            self._theme_mode = theme_val.lower()
            self._apply_ui_colors()
        self._refresh_modal_button()
        ap_val = data.get("active_preset")
        if isinstance(ap_val, str) and ap_val in QUICK_PRESETS:
            self._active_preset = ap_val
            self.preset_desc_var.set(str(QUICK_PRESETS[ap_val]["desc"]))
            self._refresh_preset_buttons()
        self._on_clean_change()
        if self.clip_watch_var.get():
            self._on_toggle_clip_watch()

    def _load_settings(self) -> None:
        """Restore saved GUI preferences from upsample_settings.json if present."""
        try:
            if not _SETTINGS_PATH.is_file():
                return
            data = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._apply_settings_payload(data)
        except Exception:
            pass

    def _save_settings(self) -> None:
        """Persist current GUI preferences to upsample_settings.json."""
        try:
            payload = self._build_settings_payload()
            _SETTINGS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _export_profile(self) -> None:
        """Export current GUI configuration to a shareable JSON profile file."""
        name = filedialog.asksaveasfilename(
            title="Lưu Profile cấu hình",
            defaultextension=".json",
            filetypes=(("JSON Profile", "*.json"), ("Tất cả tệp", "*.*")),
        )
        if not name:
            return
        try:
            payload = self._build_settings_payload()
            Path(name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status_var.set(f"Đã lưu Profile: {Path(name).name}")
        except Exception as exc:
            messagebox.showerror("Lỗi lưu Profile", str(exc))

    def _import_profile(self) -> None:
        """Import a saved JSON configuration profile into the GUI."""
        if self._running:
            return
        name = filedialog.askopenfilename(
            title="Nạp Profile cấu hình",
            filetypes=(("JSON Profile", "*.json"), ("Tất cả tệp", "*.*")),
        )
        if not name:
            return
        try:
            data = json.loads(Path(name).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Tệp Profile JSON không hợp lệ.")
            self._apply_settings_payload(data)
            self._save_settings()
            self.status_var.set(f"Đã nạp Profile: {Path(name).name}")
        except Exception as exc:
            messagebox.showerror("Lỗi nạp Profile", str(exc))

    def _selected_file_index(self) -> int:
        sel = self.queue_tree.selection()
        if sel:
            try:
                return self._row_iids.index(sel[0])
            except ValueError:
                pass
        return 0

    def _set_row_state(
        self,
        idx: int,
        status: str,
        *,
        tag: str = "pending",
        elapsed: str | None = None,
        output: str | None = None,
    ) -> None:
        if idx < 0 or idx >= len(self._row_iids):
            return
        iid = self._row_iids[idx]
        if not self.queue_tree.exists(iid):
            return
        cur = list(self.queue_tree.item(iid, "values"))
        cur[1] = status
        if elapsed is not None:
            cur[2] = elapsed
        if output is not None:
            cur[3] = output
        self._row_states[iid] = tag
        self.queue_tree.item(iid, values=tuple(cur), tags=(tag,))

    def _inspect_selected(self) -> None:
        """Inspect the selected (or first) queued audio file in a background thread."""
        if not self.files:
            messagebox.showinfo("Kiểm tra file", "Hãy thêm ít nhất một tệp âm thanh vào danh sách trước.")
            return
        target = self.files[self._selected_file_index()]
        self.status_var.set(f"Đang phân tích {target.name}...")

        def _worker() -> None:
            try:
                report = format_audio_inspection(target)
                self.after(0, lambda t=target.name: self.status_var.set(f"Đã kiểm tra xong {t}."))
                self.after(0, lambda r=report: messagebox.showinfo("Kết quả kiểm tra âm thanh", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Lỗi kiểm tra tệp."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi kiểm tra", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _check_ai_models(self) -> None:
        """Verify all trainable ONNX models in models/ in a background thread."""
        if self._running:
            messagebox.showinfo("Kiểm tra AI", "Đợi tiến trình hiện tại hoàn tất trước.")
            return
        self.status_var.set("Đang kiểm tra các mô hình ONNX trong models/...")

        def _worker() -> None:
            try:
                import onnxruntime as ort
                import verify_models

                lines = [f"Providers: {', '.join(ort.get_available_providers())}", ""]
                for name, feed, exp_shapes in verify_models._build_specs():
                    path = (_ROOT_DIR / "models") / name
                    if not path.is_file():
                        lines.append(f"[SKIP] {name}: chưa có file")
                        continue
                    try:
                        accel, sz_mb, dt_ms = verify_models.verify_single_model(path, feed, exp_shapes)
                        lines.append(f"[PASS] {name} ({sz_mb:.1f} MB | {accel} | {dt_ms:.0f} ms)")
                    except Exception as model_exc:
                        lines.append(f"[FAIL] {name}: {model_exc}")
                msg = "\n".join(lines)
                self.after(0, lambda: self.status_var.set("Kiểm tra mô hình AI hoàn tất."))
                self.after(0, lambda m=msg: messagebox.showinfo("Trạng thái mô hình AI", m))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Kiểm tra mô hình AI thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi kiểm tra AI", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _open_tools_menu(self) -> None:
        """Open the Smart Tools dropdown menu cleanly below the button."""
        x = self.tools_btn.winfo_rootx()
        y = self.tools_btn.winfo_rooty() + self.tools_btn.winfo_height()
        self._tools_menu.tk_popup(x, y)

    def _show_queue_context_menu(self, event: Any) -> None:
        iid = self.queue_tree.identify_row(event.y)
        if iid:
            if iid not in self.queue_tree.selection():
                self.queue_tree.selection_set(iid)
            self._queue_menu.tk_popup(event.x_root, event.y_root)

    def _select_all_queue(self, _event: Any = None) -> str:
        children = self.queue_tree.get_children()
        if children:
            self.queue_tree.selection_set(children)
        return "break"

    def _open_selected_folder(self) -> None:
        if not self.files:
            return
        target = self.files[self._selected_file_index()].parent
        if target.exists() and os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]

    def _scan_queue_triage(self) -> None:
        """Scan all queued files for Fake-Lossless / Fake-24bit / True Hi-Res."""
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Quét Fake Lossless", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang quét xác thực nguồn {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                res = smart_triage.triage_queue(files_snap)
                items = res["items"]
                summary = res["summary"]
                lines = [f"- {it['name']}: {it['label_vi']}" for it in items[:25]]
                if len(items) > 25:
                    lines.append(f"... và {len(items) - 25} tệp khác")
                detail = f"{summary}\n\n" + "\n".join(lines)

                def _done() -> None:
                    for idx, it in enumerate(items):
                        ver = it.get("verdict", "")
                        tag = "error" if ver in {"FAKE_LOSSLESS", "FAKE_24BIT", "LOSSY_HEAVY", "ERROR"} else "done"
                        self._set_row_state(idx, str(it.get("label_vi", "")), tag=tag)
                    self.status_var.set(summary)
                    messagebox.showinfo("Kết quả quét Fake Lossless", detail)

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Quét xác thực nguồn thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi quét Fake", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _split_selected_by_silence(self) -> None:
        """Split the selected long audio file into FLAC tracks using silence detection."""
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Tách khoảng lặng", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        target = self.files[self._selected_file_index()]
        self.status_var.set(f"Đang dò khoảng lặng để tách {target.name}...")

        def _worker() -> None:
            try:
                out_sub = target.parent / f"{target.stem}_split"
                parts = smart_split.split_audio_by_silence(target, out_sub)

                def _done() -> None:
                    if len(parts) <= 1:
                        self.status_var.set(f"Không tìm thấy khoảng lặng rõ để tách {target.name}.")
                        messagebox.showinfo("Tách khoảng lặng", f"Không phát hiện đoạn lặng đủ dài (>= 2s) trong {target.name}.")
                        return
                    self._add_paths(parts)
                    self.status_var.set(f"Đã tách {target.name} thành {len(parts)} bài trong {out_sub.name}/.")
                    messagebox.showinfo("Tách khoảng lặng", f"Đã tách thành công {len(parts)} bài vào:\n{out_sub}")

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Tách khoảng lặng thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi tách khoảng lặng", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _find_acoustic_duplicates(self) -> None:
        """Scan queued audio files for acoustic near-duplicates and optionally remove lower-quality copies."""
        if self._running:
            return
        if len(self.files) < 2:
            messagebox.showinfo("Tìm bài trùng âm thanh", "Cần ít nhất 2 tệp trong hàng đợi.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang quét trùng âm thanh {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                groups = smart_dedup.find_near_duplicates(files_snap)

                def _done() -> None:
                    if not groups:
                        self.status_var.set("Không phát hiện bản nhạc nào trùng nội dung âm thanh.")
                        messagebox.showinfo("Tìm bài trùng âm thanh", "Không tìm thấy cặp/nhóm bài nào trùng âm thanh.")
                        return
                    dup_paths: set[Path] = set()
                    lines: list[str] = []
                    for gi, g in enumerate(groups, 1):
                        lines.append(f"Nhóm {gi} (độ giống {g['similarity'] * 100:.1f}%):")
                        lines.append(f"  + Giữ: {g['keep'].name}")
                        for d in g["duplicates"]:
                            dup_paths.add(d)
                            lines.append(f"  - Trùng kém hơn: {d.name}")
                    msg = "\n".join(lines[:25]) + f"\n\nXóa {len(dup_paths)} bản chất lượng thấp hơn khỏi hàng đợi?"
                    self.status_var.set(f"Tìm thấy {len(groups)} nhóm trùng âm thanh ({len(dup_paths)} bản thừa).")
                    if messagebox.askyesno("Tìm bài trùng âm thanh", msg):
                        drop_iids = [
                            self._row_iids[idx]
                            for idx, f in enumerate(self.files)
                            if f in dup_paths and idx < len(self._row_iids)
                        ]
                        if drop_iids:
                            self.queue_tree.selection_set(drop_iids)
                            self._remove_selected()

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Quét trùng âm thanh thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi quét trùng", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _merge_queue_to_mix(self) -> None:
        """Merge queued files into a gapless crossfaded FLAC mix + matching .cue sheet."""
        if self._running:
            return
        if len(self.files) < 2:
            messagebox.showinfo("Gộp Mix", "Cần ít nhất 2 bài trong hàng đợi để gộp Mix.")
            return
        out_name = filedialog.asksaveasfilename(
            title="Lưu file Mix FLAC",
            defaultextension=".flac",
            initialfile="AudioUpsampler_Mix.flac",
            filetypes=(("FLAC Lossless", "*.flac"), ("Tất cả tệp", "*.*")),
        )
        if not out_name:
            return
        tracks_snap = list(self.files)
        self.status_var.set(f"Đang gộp {len(tracks_snap)} bài thành Mix mượt...")

        def _worker() -> None:
            try:
                mix_p, cue_p = smart_mix.build_crossfade_mix(tracks_snap, Path(out_name), crossfade_sec=3.0)
                self.after(0, lambda: self.status_var.set(f"Đã gộp Mix: {mix_p.name} + {cue_p.name}"))
                self.after(
                    0,
                    lambda: messagebox.showinfo("Gộp Mix thành công", f"Đã tạo:\n- {mix_p}\n- {cue_p}"),
                )
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Gộp Mix thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi gộp Mix", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _export_spectrum_png(self) -> None:
        """Export a stacked Before/After spectrogram PNG comparison for the selected track."""
        if not self.files:
            messagebox.showinfo("Xuất ảnh phổ", "Hãy thêm tệp vào hàng đợi trước.")
            return
        before_p = self.files[self._selected_file_index()]
        import spectrum_view

        after_p = spectrum_view._guess_sibling_output(before_p)
        if after_p is None:
            exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
            picked = filedialog.askopenfilename(title="Chọn tệp đầu ra (Sau AI)", filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
            if not picked:
                return
            after_p = Path(picked)
        out_png = after_p.with_name(f"{after_p.stem}_spectrum_qa.png")
        self.status_var.set(f"Đang xuất ảnh phổ Trước/Sau: {out_png.name}...")

        def _worker() -> None:
            try:
                png_res = smart_specsheet.render_before_after_spectrum_png(before_p, after_p, out_png)
                self.after(0, lambda: self.status_var.set(f"Đã xuất ảnh phổ: {png_res.name}"))
                self.after(0, lambda: messagebox.showinfo("Xuất ảnh phổ", f"Đã lưu ảnh phổ Trước/Sau tại:\n{png_res}"))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Xuất ảnh phổ thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi xuất ảnh phổ", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _open_spectrum(self) -> None:
        """Open dark-mode Spectrum Analyzer for the selected file (or browse if empty)."""
        target: Path | None = None
        if self.files:
            target = self.files[self._selected_file_index()]
        else:
            exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
            picked = filedialog.askopenfilename(title="Chọn tệp âm thanh để soi phổ", filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
            if picked:
                target = Path(picked)
        if target is None or not target.is_file():
            return
        import spectrum_view

        spectrum_view.open_spectrum_window(self, target)

    def _open_ab_player(self) -> None:
        """Open loudness-matched A/B blind audio player."""
        target: Path | None = None
        if self.files:
            target = self.files[self._selected_file_index()]
        else:
            exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
            picked = filedialog.askopenfilename(title="Chọn tệp A để nghe đối chiếu", filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
            if picked:
                target = Path(picked)
        if target is None or not target.is_file():
            return
        import ab_player

        ab_player.open_ab_window(self, target)

    def _compare_qa(self) -> None:
        """Compare source and upsampled output using audio_qa.audit_upsample_pair."""
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        pa: Path | None = None
        if self.files:
            pa = self.files[self._selected_file_index()]
        else:
            picked = filedialog.askopenfilename(title="Chọn tệp A (Gốc)", filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
            if picked:
                pa = Path(picked)
        if pa is None or not pa.is_file():
            return
        import spectrum_view

        pb = spectrum_view._guess_sibling_output(pa)
        if pb is None:
            picked_b = filedialog.askopenfilename(title="Chọn tệp B (Sau AI)", filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
            if picked_b:
                pb = Path(picked_b)
        if pb is None or not pb.is_file():
            return
        self.status_var.set(f"Đang đối chiếu QA: {pa.name} vs {pb.name}...")

        def _worker() -> None:
            try:
                import audio_qa

                pair = audio_qa.audit_upsample_pair(pa, pb)
                report = audio_qa.format_qa_report(pair)
                self.after(0, lambda: self.status_var.set(f"Đối chiếu QA xong ({pair['verdict']})."))
                self.after(0, lambda r=report: messagebox.showinfo("Báo cáo QA (Trước / Sau)", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self.status_var.set("Đối chiếu QA thất bại."))
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi QA", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _ingest_clipboard_text(self, clip_text: str) -> int:
        """Append unseen YouTube URLs from clipboard text into yt_text and return count added."""
        import yt_download

        valid, _ = yt_download.parse_youtube_urls(clip_text)
        if not valid:
            return 0
        cur, _ = yt_download.parse_youtube_urls(self._get_yt_raw())
        existing = set(cur)
        new_urls = [u for u in valid if u not in existing]
        if not new_urls:
            return 0
        merged = [*cur, *new_urls]
        self.yt_text.delete("1.0", "end")
        self.yt_text.insert("1.0", "\n".join(merged))
        self._update_yt_count()
        self.status_var.set(f"Đã tự động bắt thêm {len(new_urls)} link YouTube từ Clipboard.")
        return len(new_urls)

    def _poll_clipboard_yt(self) -> None:
        if not self.clip_watch_var.get():
            self._clip_after_id = None
            return
        try:
            clip = str(self.clipboard_get() or "").strip()
        except tk.TclError:
            clip = ""
        if clip and clip != self._last_clipboard:
            self._last_clipboard = clip
            self._ingest_clipboard_text(clip)
        self._clip_after_id = self.after(1200, self._poll_clipboard_yt)

    def _on_toggle_clip_watch(self) -> None:
        if self._clip_after_id is not None:
            try:
                self.after_cancel(self._clip_after_id)
            except Exception:
                pass
            self._clip_after_id = None
        if self.clip_watch_var.get():
            try:
                self._last_clipboard = str(self.clipboard_get() or "").strip()
            except tk.TclError:
                self._last_clipboard = ""
            self._poll_clipboard_yt()
            self.status_var.set("Đã bật tự bắt link YouTube từ Clipboard.")
        else:
            self.status_var.set("Đã tắt tự bắt link YouTube từ Clipboard.")

    def _toggle_watch_folder(self) -> None:
        """Toggle Watch Folder mode that auto-queues & upsamples newly added audio files."""
        if self._watcher is not None and self._watcher.is_running():
            self._watcher.stop()
            self._watcher = None
            self.watch_btn.configure(text="Theo dõi thư mục", style="Secondary.TButton")
            self.status_var.set("Đã tắt theo dõi thư mục.")
            return
        folder = filedialog.askdirectory(title="Chọn thư mục cần theo dõi tự động")
        if not folder:
            return
        import watch_folder

        def _on_new_file(new_path: Path) -> None:
            def _handle() -> None:
                self._add_paths([new_path])
                if not self._running:
                    self._start()

            self.after(0, _handle)

        self._watcher = watch_folder.FolderWatcher(Path(folder), SUPPORTED_EXTENSIONS, _on_new_file)
        self._watcher.start()
        self.watch_btn.configure(text="Đang theo dõi...", style="ActivePreset.TButton")
        self.status_var.set(f"Đang theo dõi thư mục: {folder}")

    def _apply_quick_preset(self, preset: str) -> None:
        """Apply a 1-click curated preset updating format, rate, LUFS, AI, and QA/YouTube options."""
        alias_map = {"yt": "yt_single", "mp3": "mp3_restore", "master": "master_studio"}
        key = alias_map.get(preset, preset)
        cfg = QUICK_PRESETS.get(key)
        if not cfg:
            return
        clean_lbl = next((lbl for lbl, k in CLEAN_LABEL_TO_KEY.items() if k == cfg["clean"]), "Tự động (Thông minh)")
        self.clean_var.set(clean_lbl)
        self.rate_var.set(str(cfg["rate"]))
        self.format_var.set(OUTPUT_FORMATS[str(cfg["format"])]["label"])
        self.normalize_var.set(bool(cfg["normalize"]))
        self.lufs_var.set(str(cfg["lufs"]))
        self.package_rar_var.set(bool(cfg["package_rar"]))
        self.trim_silence_var.set(bool(cfg["trim_silence"]))
        self.sponsorblock_var.set(bool(cfg["sponsorblock"]))
        self.split_chapters_var.set(bool(cfg["split_chapters"]))
        self.qa_var.set(bool(cfg["qa"]))
        self.album_rg_var.set(bool(cfg["album_rg"]))
        self.ai_shifts_var.set(bool(cfg["ai_shifts"]))
        self.keep_tree_var.set(bool(cfg["keep_tree"]))
        self.resume_var.set(bool(cfg.get("resume", True)))
        self.smart_org_var.set(bool(cfg.get("smart_organize", False)))
        self.smart_sort_var.set(bool(cfg.get("smart_sort", True)))
        self.auto_cover_var.set(bool(cfg.get("auto_cover", False)))
        self.auto_bpm_key_var.set(bool(cfg.get("auto_bpm_key", False)))
        self.companion_var.set(str(cfg.get("companion_format", "Tắt")))
        self.archive_src_var.set(bool(cfg.get("archive_originals", False)))
        self.auto_rules_var.set(bool(cfg.get("auto_rules", False)))
        self.auto_lyrics_var.set(bool(cfg.get("auto_lyrics", False)))
        self.smart_retry_var.set(bool(cfg.get("smart_retry", True)))
        self.auto_quarantine_var.set(bool(cfg.get("auto_quarantine", False)))
        self.auto_manifest_var.set(bool(cfg.get("auto_manifest", False)))
        self.auto_fade_var.set(bool(cfg.get("auto_fade", False)))
        self.fix_tags_var.set(bool(cfg.get("fix_tags", False)))
        self.export_previews_var.set(bool(cfg.get("export_previews", False)))
        self.auto_chapters_var.set(bool(cfg.get("auto_chapters", False)))
        self.auto_stereo_fix_var.set(bool(cfg.get("auto_stereo_fix", False)))
        self.auto_mood_tag_var.set(bool(cfg.get("auto_mood_tag", False)))
        self.podcast_polish_var.set(bool(cfg.get("podcast_polish", False)))
        self.auto_dehum_var.set(bool(cfg.get("auto_dehum", False)))
        self.auto_declip_var.set(bool(cfg.get("auto_declip", False)))
        self.auto_monobass_var.set(bool(cfg.get("auto_monobass", False)))
        self.analog_warmth_var.set(str(cfg.get("analog_warmth", "")))
        self.ultra_smooth_var.set(bool(cfg.get("ultra_smooth", False)))
        self.name_template_var.set(str(cfg.get("name_template", "")))
        self._active_preset = key
        self.preset_desc_var.set(str(cfg["desc"]))
        self._refresh_preset_buttons()
        self._on_clean_change()
        self._save_settings()
        self.status_var.set(f"Đã nạp preset: {cfg['title']}.")

    def _on_close(self) -> None:
        self._save_settings()
        self._save_session()
        if self._clip_after_id is not None:
            try:
                self.after_cancel(self._clip_after_id)
            except Exception:
                pass
            self._clip_after_id = None
        smart_system.prevent_sleep(False)
        if self._watcher is not None:
            try:
                self._watcher.stop()
            except Exception:
                pass
        self._sched_cancel.set()
        self._batch_gate.resume()
        if self._running:
            self._cancel()
        if os.name == "nt" and self._dnd_hwnd and self._dnd_orig_wndproc:
            try:
                import ctypes
                from ctypes import wintypes

                ctypes.windll.user32.SetWindowLongPtrW(
                    wintypes.HWND(self._dnd_hwnd), -4, self._dnd_orig_wndproc
                )
            except Exception:
                pass
            self._dnd_orig_wndproc = None
        self.destroy()

    def _add_paths(self, paths: Iterable[Path]) -> None:
        dup_count = 0
        try:
            expanded_paths: list[Path] = []
            for raw_p in paths:
                p_obj = Path(raw_p)
                if p_obj.is_file() and p_obj.suffix.lower() == ".cue":
                    split_dir = p_obj.parent / f"{p_obj.stem}_tracks"
                    split_tracks = smart_cue.split_cue_tracks(p_obj, split_dir)
                    expanded_paths.extend(split_tracks)
                    self.status_var.set(f"Đã tách {len(split_tracks)} track từ CUE: {p_obj.name}")
                elif p_obj.is_file() and p_obj.suffix.lower() in smart_playlist_in.PLAYLIST_EXTENSIONS:
                    pl_tracks = smart_playlist_in.parse_playlist_file(p_obj)
                    expanded_paths.extend(pl_tracks)
                    self.status_var.set(f"Đã nạp {len(pl_tracks)} bài từ playlist: {p_obj.name}")
                elif p_obj.is_file() and p_obj.suffix.lower() in smart_unpack.ARCHIVE_EXTENSIONS:
                    arc_tracks = smart_unpack.unpack_audio_archive(p_obj, audio_exts=SUPPORTED_EXTENSIONS)
                    for item_p in arc_tracks:
                        if item_p.suffix.lower() == ".cue":
                            split_dir = item_p.parent / f"{item_p.stem}_tracks"
                            expanded_paths.extend(smart_cue.split_cue_tracks(item_p, split_dir))
                        else:
                            expanded_paths.append(item_p)
                    self.status_var.set(f"Đã giải nén {len(arc_tracks)} tệp từ ZIP: {p_obj.name}")
                else:
                    expanded_paths.append(p_obj)
            if not expanded_paths:
                return
            for p, root_dir in collect_audio_entries(expanded_paths):
                if p in self.files:
                    dup_count += 1
                    continue
                try:
                    fp = smart_meta.quick_content_fingerprint(p)
                except OSError:
                    fp = ""
                if fp and fp in self._seen_fingerprints:
                    dup_count += 1
                    continue
                if fp:
                    self._seen_fingerprints.add(fp)
                self.files.append(p)
                self.entries.append((p, root_dir))
                if root_dir is not None:
                    try:
                        label = f"{root_dir.name}/{p.relative_to(root_dir)}"
                    except ValueError:
                        label = str(p)
                else:
                    label = str(p)
                iid = self.queue_tree.insert("", "end", values=(label, "Chờ", "-", ""), tags=("pending",))
                self._row_iids.append(iid)
                self._row_states[iid] = "pending"
        except Exception as exc:
            messagebox.showerror("Lỗi", str(exc))
        if dup_count > 0:
            self.status_var.set(f"Đã bỏ qua {dup_count} file trùng nội dung trong hàng đợi.")
        self._refresh_queue_estimate()
        self._save_session()

    def _add_paths_async(self, paths: Iterable[Path]) -> None:
        import queue

        raw_list = [Path(p) for p in paths]
        if not raw_list:
            return
        self.status_var.set("Đang quét & nạp tệp vào hàng đợi...")
        result_q: queue.Queue[tuple[list[tuple[Path, Path | None, str]], list[str], str]] = queue.Queue(maxsize=1)

        def _worker_scan() -> None:
            expanded_paths: list[Path] = []
            scan_notes: list[str] = []
            err_msg = ""
            resolved: list[tuple[Path, Path | None, str]] = []
            try:
                for p_obj in raw_list:
                    if p_obj.is_file() and p_obj.suffix.lower() == ".cue":
                        split_dir = p_obj.parent / f"{p_obj.stem}_tracks"
                        split_tracks = smart_cue.split_cue_tracks(p_obj, split_dir)
                        expanded_paths.extend(split_tracks)
                        scan_notes.append(f"Đã tách {len(split_tracks)} track từ CUE: {p_obj.name}")
                    elif p_obj.is_file() and p_obj.suffix.lower() in smart_playlist_in.PLAYLIST_EXTENSIONS:
                        pl_tracks = smart_playlist_in.parse_playlist_file(p_obj)
                        expanded_paths.extend(pl_tracks)
                        scan_notes.append(f"Đã nạp {len(pl_tracks)} bài từ playlist: {p_obj.name}")
                    elif p_obj.is_file() and p_obj.suffix.lower() in smart_unpack.ARCHIVE_EXTENSIONS:
                        arc_tracks = smart_unpack.unpack_audio_archive(p_obj, audio_exts=SUPPORTED_EXTENSIONS)
                        for item_p in arc_tracks:
                            if item_p.suffix.lower() == ".cue":
                                split_dir = item_p.parent / f"{item_p.stem}_tracks"
                                expanded_paths.extend(smart_cue.split_cue_tracks(item_p, split_dir))
                            else:
                                expanded_paths.append(item_p)
                        scan_notes.append(f"Đã giải nén {len(arc_tracks)} tệp từ ZIP: {p_obj.name}")
                    else:
                        expanded_paths.append(p_obj)

                if expanded_paths:
                    for p, root_dir in collect_audio_entries(expanded_paths):
                        try:
                            fp = smart_meta.quick_content_fingerprint(p)
                        except OSError:
                            fp = ""
                        resolved.append((p, root_dir, fp))
            except Exception as exc:
                resolved = []
                err_msg = str(exc)
            result_q.put((resolved, scan_notes, err_msg))

        def _poll_scan() -> None:
            try:
                resolved, scan_notes, err_msg = result_q.get_nowait()
            except queue.Empty:
                try:
                    self.after(15, _poll_scan)
                except Exception:
                    pass
                return
            if err_msg:
                messagebox.showerror("Lỗi", err_msg)
                return
            dup_count = 0
            for p, root_dir, fp in resolved:
                if p in self.files:
                    dup_count += 1
                    continue
                if fp and fp in self._seen_fingerprints:
                    dup_count += 1
                    continue
                if fp:
                    self._seen_fingerprints.add(fp)
                self.files.append(p)
                self.entries.append((p, root_dir))
                if root_dir is not None:
                    try:
                        label = f"{root_dir.name}/{p.relative_to(root_dir)}"
                    except ValueError:
                        label = str(p)
                else:
                    label = str(p)
                iid = self.queue_tree.insert("", "end", values=(label, "Chờ", "-", ""), tags=("pending",))
                self._row_iids.append(iid)
                self._row_states[iid] = "pending"
            if dup_count > 0:
                self.status_var.set(f"Đã bỏ qua {dup_count} file trùng nội dung trong hàng đợi.")
            elif scan_notes:
                self.status_var.set(scan_notes[-1])
            elif resolved:
                self.status_var.set(f"Đã nạp {len(self.files)} tệp trong hàng đợi.")
            self._refresh_queue_estimate()
            self._save_session()

        threading.Thread(target=_worker_scan, daemon=True).start()
        self.after(15, _poll_scan)

    def _add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        names = filedialog.askopenfilenames(filetypes=(("Audio, CUE, Playlist & ZIP", f"{exts} *.cue *.m3u *.m3u8 *.pls *.zip"), ("Tất cả tệp", "*.*")))
        if names:
            self._add_paths_async(Path(n) for n in names)

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self._add_paths_async([Path(folder)])

    def _remove_selected(self) -> None:
        if self._running:
            return
        sel = set(self.queue_tree.selection())
        if not sel:
            return
        keep_entries: list[tuple[Path, Path | None]] = []
        keep_files: list[Path] = []
        keep_iids: list[str] = []
        for idx, iid in enumerate(self._row_iids):
            if iid in sel:
                self.queue_tree.delete(iid)
                self._row_states.pop(iid, None)
            else:
                keep_entries.append(self.entries[idx])
                keep_files.append(self.files[idx])
                keep_iids.append(iid)
        self.entries = keep_entries
        self.files = keep_files
        self._row_iids = keep_iids
        self._seen_fingerprints.clear()
        for kf in keep_files:
            try:
                self._seen_fingerprints.add(smart_meta.quick_content_fingerprint(kf))
            except OSError:
                pass
        self._refresh_queue_estimate()
        self._save_session()

    def _clear(self) -> None:
        if self._running:
            return
        self.entries.clear()
        self.files.clear()
        self._seen_fingerprints.clear()
        self._row_iids.clear()
        self._row_states.clear()
        for iid in list(self._row_iids):
            if self.queue_tree.exists(iid):
                self.queue_tree.delete(iid)
        for iid in self.queue_tree.get_children():
            self.queue_tree.delete(iid)
        self.retry_btn.configure(state="disabled")
        self._refresh_queue_estimate()
        self._save_session()

    def _companion_key(self) -> str:
        lbl = (self.companion_var.get() or "").strip()
        for k, (title, _ext) in smart_export.COMPANION_FORMATS.items():
            if lbl == title:
                return k
        return ""

    def _apply_queue_filter(self) -> None:
        q_txt = (self.filter_text_var.get() or "").strip().lower()
        st_lbl = (self.filter_state_var.get() or "Tất cả").strip()
        state_map = {"Chờ": "pending", "Xong": "done", "Lỗi": "error", "Bỏ qua": "skip"}
        want_tag = state_map.get(st_lbl)
        vis_idx = 0
        for iid in self._row_iids:
            if not self.queue_tree.exists(iid):
                continue
            vals = self.queue_tree.item(iid, "values") or ("", "", "", "")
            row_text = f"{vals[0]} {vals[1]} {vals[3]}".lower()
            row_tag = self._row_states.get(iid, "pending")
            match_txt = (not q_txt) or (q_txt in row_text)
            match_tag = (want_tag is None) or (row_tag == want_tag)
            if match_txt and match_tag:
                self.queue_tree.reattach(iid, "", vis_idx)
                vis_idx += 1
            else:
                self.queue_tree.detach(iid)

    def _run_doctor(self) -> None:
        """Run one-click system/AI diagnostics on a background thread."""
        raw_out = self.output_var.get().strip()
        out_p = Path(raw_out) if raw_out else None
        self.status_var.set("Đang chẩn đoán hệ thống & AI...")

        def _worker() -> None:
            res = smart_doctor.run_system_diagnostics(out_p)
            self.after(0, lambda: self.status_var.set("Chẩn đoán hệ thống hoàn tất."))
            self.after(0, lambda r=res["report"]: messagebox.showinfo("Chẩn đoán hệ thống", r))

        threading.Thread(target=_worker, daemon=True).start()

    def _browse_out(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.output_var.set(folder)

    def _browse_ref(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        name = filedialog.askopenfilename(filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
        if name:
            self.ref_var.set(name)

    def _open_out_dir(self) -> None:
        raw = self.output_var.get().strip()
        target = Path(raw).expanduser().resolve() if raw else self._last_output_dir
        if not target and self.files:
            target = self.files[0].parent
        if target and target.exists():
            if os.name == "nt":
                os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("Thông tin", "Chưa có thư mục kết quả hợp lệ.")

    def _cancel(self) -> None:
        self._sched_cancel.set()
        self._cancel_event.set()
        self._batch_gate.resume()
        with self._proc_lock:
            for proc in list(self._active_procs):
                _kill_process_tree(proc)
        modal_u = self.modal_url_var.get().strip()
        if (self._last_run_used_modal or bool(self.modal_enabled_var.get())) and modal_u:
            self.status_var.set("Đang hủy & tắt hoàn toàn GPU trên Modal...")
            modal_k = self.modal_api_key_var.get().strip()

            def _abort_modal_bg() -> None:
                res = modal_client.abort_modal_completely(modal_u, modal_k)
                cnt = int(res.get("containers_stopped", 0))
                msg = (
                    f"Đã hủy và tắt hoàn toàn {cnt} container GPU trên Modal."
                    if cnt > 0
                    else "Đã hủy và dừng hoàn toàn tiến trình trên Modal GPU."
                )
                try:
                    self.after(0, lambda m=msg: self.status_var.set(m))
                except Exception:
                    pass

            threading.Thread(target=_abort_modal_bg, daemon=True).start()
        else:
            self.status_var.set("Đang hủy tiến trình FFmpeg...")

    def _toggle_pause(self) -> None:
        if not self._running:
            return
        if self._batch_gate.is_paused():
            self._batch_gate.resume()
            self.pause_btn.configure(text="Tạm dừng")
            self.status_var.set("Đã tiếp tục chạy hàng đợi...")
        else:
            self._batch_gate.pause()
            self.pause_btn.configure(text="Tiếp tục")
            self.status_var.set("Đã tạm dừng (đợi bài hiện tại xong)...")

    def _harmonic_sort_queue(self) -> None:
        if self._running:
            return
        if len(self.files) < 2:
            messagebox.showinfo("Sắp xếp Hòa âm DJ", "Cần ít nhất 2 bài trong hàng đợi.")
            return
        files_snap = list(self.files)
        entry_map = {p: root for p, root in self.entries}
        self.status_var.set("Đang phân tích Camelot/BPM để sắp xếp hòa âm DJ...")

        def _worker() -> None:
            try:
                ordered, msg = smart_harmonic.reorder_paths_harmonically(files_snap)

                def _done() -> None:
                    new_entries = [(p, entry_map.get(p)) for p in ordered]
                    self.files = list(ordered)
                    self.entries = new_entries
                    for iid in self.queue_tree.get_children():
                        self.queue_tree.delete(iid)
                    self._row_iids.clear()
                    self._row_states.clear()
                    for p, root_dir in new_entries:
                        if root_dir is not None:
                            try:
                                label = f"{root_dir.name}/{p.relative_to(root_dir)}"
                            except ValueError:
                                label = str(p)
                        else:
                            label = str(p)
                        iid = self.queue_tree.insert("", "end", values=(label, "Chờ", "-", ""), tags=("pending",))
                        self._row_iids.append(iid)
                        self._row_states[iid] = "pending"
                    self.status_var.set(msg)
                    messagebox.showinfo("Sắp xếp Hòa âm DJ", msg)

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi Hòa âm DJ", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _verify_manifest_dialog(self) -> None:
        picked = filedialog.askopenfilename(
            title="Chọn tệp checksums.sha256",
            filetypes=(("SHA-256 Manifest", "*.sha256"), ("Tất cả tệp", "*.*")),
        )
        if not picked:
            return
        try:
            res = smart_manifest.verify_sha256_manifest(Path(picked))
            lines = [
                f"Tổng số tệp: {res['total']}",
                f"Khớp toàn vẹn: {len(res['matched'])}",
                f"Sai mã / Đổi nội dung: {len(res['mismatched'])}",
                f"Thiếu tệp: {len(res['missing'])}",
            ]
            if res["mismatched"]:
                lines.append("\nSai mã:\n- " + "\n- ".join(res["mismatched"][:10]))
            if res["missing"]:
                lines.append("\nThiếu tệp:\n- " + "\n- ".join(res["missing"][:10]))
            messagebox.showinfo("Xác thực toàn vẹn SHA-256", "\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Lỗi xác thực SHA-256", str(exc))

    def _open_quarantine_dir(self) -> None:
        raw = self.output_var.get().strip()
        base = Path(raw).expanduser().resolve() if raw else (self._last_output_dir or (self.files[0].parent if self.files else None))
        if base is None:
            messagebox.showinfo("Thư mục cách ly", "Chưa xác định thư mục xuất.")
            return
        q_dir = base / smart_quarantine.QUARANTINE_DIR_NAME
        if q_dir.is_dir() and os.name == "nt":
            os.startfile(str(q_dir))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("Thư mục cách ly", f"Chưa có tệp nào bị cách ly tại:\n{q_dir}")

    def _schedule_batch_dialog(self) -> None:
        if self._running:
            return
        if not self.files and not self._get_yt_raw().strip():
            messagebox.showinfo("Hẹn giờ chạy batch", "Hãy thêm tệp hoặc link YouTube vào hàng đợi trước.")
            return
        dlg = tk.Toplevel(self)
        dlg.title("Hẹn giờ tự chạy batch")
        dlg.resizable(False, False)
        dlg.transient(self)
        delay_var = tk.StringVar(value="15")
        hhmm_var = tk.StringVar(value="")
        frm = ttk.Frame(dlg, padding=14)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Chờ sau (phút):").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=delay_var, width=14).grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        ttk.Label(frm, text="Hoặc chạy đúng lúc (HH:MM):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=hhmm_var, width=14).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)

        def _arm() -> None:
            try:
                delay_sec = smart_schedule.compute_delay_seconds(
                    delay_minutes=float(delay_var.get() or 0.0),
                    run_at_hhmm=hhmm_var.get().strip(),
                )
            except Exception as exc:
                messagebox.showerror("Lỗi hẹn giờ", str(exc), parent=dlg)
                return
            dlg.destroy()
            if delay_sec <= 0:
                self._start()
                return
            self._sched_cancel.clear()

            def _wait_bg() -> None:
                ok_wait = smart_schedule.wait_until_ready(
                    delay_sec,
                    cancel_event=self._sched_cancel,
                    tick_cb=lambda rem: self.after(
                        0, lambda r=rem: self.status_var.set(f"Hẹn giờ: tự chạy sau {smart_schedule.format_countdown(r)}...")
                    ),
                )
                if ok_wait and not self._sched_cancel.is_set():
                    self.after(0, self._start)

            self._sched_thread = threading.Thread(target=_wait_bg, daemon=True)
            self._sched_thread.start()

        btn_row_d = ttk.Frame(frm)
        btn_row_d.grid(row=2, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btn_row_d, text="Bắt đầu đếm ngược", style="Accent.TButton", command=_arm).pack(side="left")
        ttk.Button(btn_row_d, text="Hủy", style="Secondary.TButton", command=dlg.destroy).pack(side="left", padx=(6, 0))

    def _open_automation_settings_dialog(self) -> None:
        dlg = tk.Toplevel(self)
        dlg.title("Cài đặt Mẫu tên & Webhook / Hậu xử lý")
        dlg.resizable(False, False)
        dlg.transient(self)
        frm = ttk.Frame(dlg, padding=14)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        rev_labels = {v: k for k, v in smart_rename.TEMPLATE_LABELS.items()}
        cur_tpl = self.name_template_var.get().strip()
        preset_var = tk.StringVar(value=rev_labels.get(cur_tpl, "Mặc định (cạnh file / cấu trúc gốc)"))
        custom_tpl_var = tk.StringVar(value=cur_tpl)
        wh_var = tk.StringVar(value=self.webhook_url_var.get())
        cmd_var = tk.StringVar(value=self.post_cmd_var.get())

        ttk.Label(frm, text="Mẫu đặt tên sẵn:").grid(row=0, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(frm, textvariable=preset_var, state="readonly", values=tuple(smart_rename.TEMPLATE_LABELS.keys()), width=42)
        cb.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        cb.bind(
            "<<ComboboxSelected>>",
            lambda _e: custom_tpl_var.set(smart_rename.TEMPLATE_LABELS.get(preset_var.get(), "")),
        )

        ttk.Label(frm, text="Chuỗi mẫu ({artist}/{album}/{track} - {title}):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=custom_tpl_var, width=44).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)

        ttk.Label(frm, text="Webhook URL (Discord/Slack JSON):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=wh_var, width=44).grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=4)

        ttk.Label(frm, text="Lệnh chạy sau batch (Post-Cmd):").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=cmd_var, width=44).grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=4)

        fade_var = tk.BooleanVar(value=bool(self.auto_fade_var.get()))
        tagfix_var = tk.BooleanVar(value=bool(self.fix_tags_var.get()))
        prev_var = tk.BooleanVar(value=bool(self.export_previews_var.get()))
        chap_var = tk.BooleanVar(value=bool(self.auto_chapters_var.get()))
        stereo_var = tk.BooleanVar(value=bool(self.auto_stereo_fix_var.get()))
        mood_var = tk.BooleanVar(value=bool(self.auto_mood_tag_var.get()))
        declip_var = tk.BooleanVar(value=bool(self.auto_declip_var.get()))
        dehum_var = tk.BooleanVar(value=bool(self.auto_dehum_var.get()))
        pod_var = tk.BooleanVar(value=bool(self.podcast_polish_var.get()))
        monobass_var = tk.BooleanVar(value=bool(self.auto_monobass_var.get()))
        ultra_smooth_var = tk.BooleanVar(value=bool(self.ultra_smooth_var.get()))
        warm_var = tk.StringVar(value=self.analog_warmth_var.get().strip() or "Tắt")
        chk_frm = ttk.LabelFrame(frm, text="Tự động hóa bổ sung (Pipeline & Đầu ra)", padding=8)
        chk_frm.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Checkbutton(chk_frm, text="Tự làm mượt đầu/cuối bài (Auto-Fade)", variable=fade_var).grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Checkbutton(chk_frm, text="Tự sửa font Tag (Mojibake)", variable=tagfix_var).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(chk_frm, text="Tự xuất Highlight 30s (Preview)", variable=prev_var).grid(row=1, column=0, sticky="w", padx=(0, 10))
        ttk.Checkbutton(chk_frm, text="Tự tạo Chapter & .CUE", variable=chap_var).grid(row=1, column=1, sticky="w")
        ttk.Checkbutton(chk_frm, text="Tự sửa lỗi Stereo / Lệch kênh", variable=stereo_var).grid(row=2, column=0, sticky="w", padx=(0, 10))
        ttk.Checkbutton(chk_frm, text="Tự gắn thẻ Thể loại & Mood", variable=mood_var).grid(row=2, column=1, sticky="w")
        ttk.Checkbutton(chk_frm, text="Tự phục hồi đỉnh méo (Auto-DeClip)", variable=declip_var).grid(row=3, column=0, sticky="w", padx=(0, 10))
        ttk.Checkbutton(chk_frm, text="Tự lọc nhiễu điện 50Hz/60Hz (DeHum)", variable=dehum_var).grid(row=3, column=1, sticky="w")
        ttk.Checkbutton(chk_frm, text="Tối ưu giọng nói Podcast (Silence+Level)", variable=pod_var).grid(row=4, column=0, sticky="w", padx=(0, 10))
        ttk.Checkbutton(chk_frm, text="Tự bảo vệ Bass Mono (Club/Phone)", variable=monobass_var).grid(row=4, column=1, sticky="w")
        ttk.Checkbutton(chk_frm, text="Siêu mượt & Giảm nhiễu tối đa (128-tap / Soft-Knee)", variable=ultra_smooth_var).grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))
        warm_row = ttk.Frame(chk_frm)
        warm_row.grid(row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(warm_row, text="Analog Warmth:").pack(side="left")
        ttk.Combobox(warm_row, textvariable=warm_var, state="readonly", values=("Tắt", "subtle", "warm", "tape"), width=12).pack(side="left", padx=(6, 0))

        def _save_dlg() -> None:
            tpl_val = custom_tpl_var.get().strip()
            self.name_template_var.set("" if tpl_val == "default" else tpl_val)
            self.webhook_url_var.set(wh_var.get().strip())
            self.post_cmd_var.set(cmd_var.get().strip())
            self.auto_fade_var.set(bool(fade_var.get()))
            self.fix_tags_var.set(bool(tagfix_var.get()))
            self.export_previews_var.set(bool(prev_var.get()))
            self.auto_chapters_var.set(bool(chap_var.get()))
            self.auto_stereo_fix_var.set(bool(stereo_var.get()))
            self.auto_mood_tag_var.set(bool(mood_var.get()))
            self.auto_declip_var.set(bool(declip_var.get()))
            self.auto_dehum_var.set(bool(dehum_var.get()))
            self.podcast_polish_var.set(bool(pod_var.get()))
            self.auto_monobass_var.set(bool(monobass_var.get()))
            self.ultra_smooth_var.set(bool(ultra_smooth_var.get()))
            w_val = warm_var.get().strip()
            self.analog_warmth_var.set("" if w_val == "Tắt" else w_val)
            self._save_settings()
            self.status_var.set("Đã lưu cấu hình Tự động hóa / Mẫu tên / Webhook.")
            dlg.destroy()

        b_row = ttk.Frame(frm)
        b_row.grid(row=5, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(b_row, text="Lưu", style="Accent.TButton", command=_save_dlg).pack(side="left")
        ttk.Button(b_row, text="Đóng", style="Secondary.TButton", command=dlg.destroy).pack(side="left", padx=(6, 0))

    def _refresh_modal_button(self) -> None:
        if hasattr(self, "modal_btn"):
            if bool(self.modal_enabled_var.get()):
                self.modal_btn.configure(text="Modal GPU: BẬT", style="ActivePreset.TButton")
                if hasattr(self, "runtime_lbl_var"):
                    self.runtime_lbl_var.set(
                        "AI Engine: Modal Serverless GPU (Scale-to-Zero) | Không nạp AI lên máy cục bộ"
                    )
            else:
                self.modal_btn.configure(text="Modal GPU", style="Secondary.TButton")
                if hasattr(self, "runtime_lbl_var"):
                    self.runtime_lbl_var.set(get_ai_runtime_summary())

    def _resolve_modal_runtime_endpoint(self, force_modal: bool | None = None) -> tuple[str, str, float]:
        use_m = bool(self.modal_enabled_var.get()) if force_modal is None else bool(force_modal)
        if not use_m:
            return "", "", modal_client.DEFAULT_TIMEOUT_SEC
        u = modal_client.normalize_endpoint_url(self.modal_url_var.get())
        if not u:
            raise ValueError("Chưa nhập Modal Endpoint URL trong nút [Modal GPU].")
        k = self.modal_api_key_var.get().strip()
        try:
            to_sec = max(600.0, float(self.modal_timeout_var.get()))
        except (TypeError, ValueError, tk.TclError):
            to_sec = modal_client.DEFAULT_TIMEOUT_SEC
        return u, k, to_sec

    def _open_modal_settings_dialog(self) -> None:
        import webbrowser

        dlg = tk.Toplevel(self)
        dlg.title("Modal Serverless GPU (Tự đánh thức GPU & Tự tắt về 0)")
        dlg.resizable(False, False)
        dlg.transient(self)
        frm = ttk.Frame(dlg, padding=14)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        en_var = tk.BooleanVar(value=bool(self.modal_enabled_var.get()))
        url_var = tk.StringVar(value=self.modal_url_var.get())
        key_var = tk.StringVar(value=self.modal_api_key_var.get())
        show_key_var = tk.BooleanVar(value=False)
        to_var = tk.StringVar(value=str(int(max(600.0, float(self.modal_timeout_var.get())))))
        health_var = tk.StringVar(value="Nhập URL cố định sau khi deploy Modal (tự tắt về 0 sau 20s không dùng).")

        ttk.Checkbutton(
            frm,
            text="Bật xử lý AI trên Modal Serverless GPU (không nạp AI vào RAM/CPU máy này)",
            variable=en_var,
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

        ttk.Label(frm, text="Modal Endpoint URL (cố định):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=url_var, width=50).grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)

        ttk.Label(frm, text="API Key (X-API-Key):").grid(row=2, column=0, sticky="w", pady=4)
        key_entry = ttk.Entry(frm, textvariable=key_var, width=42, show="*")
        key_entry.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=4)
        ttk.Checkbutton(
            frm,
            text="Hiện",
            variable=show_key_var,
            command=lambda: key_entry.configure(show="" if show_key_var.get() else "*"),
        ).grid(row=2, column=2, padx=(6, 0), pady=4)

        ttk.Label(frm, text="Client Timeout (giây, >= 600):").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=to_var, width=16).grid(row=3, column=1, sticky="w", padx=(8, 0), pady=4)

        ttk.Label(frm, textvariable=health_var, style="Accent.TLabel", wraplength=540).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(8, 4)
        )

        def _apply_vars() -> None:
            clean_u = modal_client.normalize_endpoint_url(url_var.get())
            if clean_u:
                url_var.set(clean_u)
            try:
                t_val = max(600.0, float(to_var.get().strip() or "3600"))
            except ValueError:
                t_val = modal_client.DEFAULT_TIMEOUT_SEC
            self.modal_enabled_var.set(bool(en_var.get()))
            self.modal_url_var.set(clean_u)
            self.modal_api_key_var.set(key_var.get().strip())
            self.modal_timeout_var.set(t_val)
            self._refresh_modal_button()
            self._save_settings()

        def _test_conn() -> None:
            health_var.set("Đang khởi động GPU trên Modal...")

            def _bg() -> None:
                try:
                    u = modal_client.normalize_endpoint_url(url_var.get())
                    if not u:
                        raise ValueError("Chưa nhập Modal Endpoint URL.")
                    info = modal_client.check_health(u, key_var.get().strip(), timeout=120.0)
                    msg = (
                        f"Kết nối OK | GPU: {info.get('gpu', '?')} | "
                        f"Scale-to-zero: {info.get('scaledown_window', 20)}s | {info.get('models_ready', '')}"
                    )
                except Exception as exc:
                    msg = f"Lỗi: {exc}"
                try:
                    self.after(0, lambda m=msg: health_var.set(m))
                except Exception:
                    pass

            threading.Thread(target=_bg, daemon=True).start()

        b_row = ttk.Frame(frm)
        b_row.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Button(
            b_row,
            text="Mở Modal Dashboard",
            style="Secondary.TButton",
            command=lambda: webbrowser.open(modal_client.MODAL_DASHBOARD_URL),
        ).pack(side="left")
        ttk.Button(b_row, text="Kiểm tra kết nối", style="Secondary.TButton", command=_test_conn).pack(side="left", padx=(6, 0))
        ttk.Button(b_row, text="Đóng", style="Secondary.TButton", command=dlg.destroy).pack(side="right")
        ttk.Button(
            b_row,
            text="Lưu",
            style="Accent.TButton",
            command=lambda: (_apply_vars(), self.status_var.set("Đã lưu cấu hình Modal Serverless GPU."), dlg.destroy()),
        ).pack(side="right", padx=(0, 6))

    def _dispatch_post_notifications(self, summary: str, ok: int, skip: int, err_cnt: int, total_mb: float, elapsed_sec: float, out_dir: Path | None) -> None:
        if self._cancel_event.is_set():
            return
        wh_url = self.webhook_url_var.get().strip()
        post_cmd = self.post_cmd_var.get().strip()
        if not wh_url and not post_cmd:
            return

        def _bg() -> None:
            if wh_url:
                payload = smart_notify.build_batch_payload(
                    summary,
                    ok=ok,
                    skip=skip,
                    err=err_cnt,
                    total_mb=total_mb,
                    elapsed_sec=elapsed_sec,
                    output_dir=str(out_dir or ""),
                )
                smart_notify.send_webhook_notification(wh_url, payload)
            if post_cmd:
                smart_notify.run_post_hook_command(
                    post_cmd,
                    env_extra={
                        "UPSAMPLE_OK": str(ok),
                        "UPSAMPLE_SKIP": str(skip),
                        "UPSAMPLE_ERR": str(err_cnt),
                        "UPSAMPLE_OUT_DIR": str(out_dir or ""),
                        "UPSAMPLE_SUMMARY": summary,
                    },
                )

        threading.Thread(target=_bg, daemon=True).start()

    def _audit_loudness_queue(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Kiểm toán EBU R128", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang quét EBU R128 cho {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                plan = smart_loudness.compute_album_gain_plan(files_snap, target_lufs=self._get_target_lufs())
                rep = smart_loudness.format_loudness_report(plan)
                self.after(0, lambda: self.status_var.set("Kiểm toán EBU R128 hoàn tất."))
                self.after(0, lambda r=rep: messagebox.showinfo("Kiểm toán độ lớn EBU R128", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi EBU R128", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _smart_sync_folder(self) -> None:
        if self._running:
            return
        src_dir = filedialog.askdirectory(title="Chọn thư mục nguồn cần đồng bộ")
        if not src_dir:
            return
        raw_out = self.output_var.get().strip()
        dst_dir = raw_out if raw_out else filedialog.askdirectory(title="Chọn thư mục đích đã upsample")
        if not dst_dir:
            return
        try:
            res = smart_sync.scan_library_sync(Path(src_dir), Path(dst_dir), source_exts=SUPPORTED_EXTENSIONS)
            todo = res["new_sources"] + res["updated_sources"]
            if todo:
                self._add_paths(todo)
            self.status_var.set(res["summary"])
            messagebox.showinfo("Đồng bộ thư viện thông minh", res["summary"])
        except Exception as exc:
            messagebox.showerror("Lỗi đồng bộ", str(exc))

    def _batch_fix_tags(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Sửa font Tag", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        if not messagebox.askyesno("Sửa font Tag", f"Sửa lỗi font Mojibake & Title Case trực tiếp trên {len(files_snap)} tệp?"):
            return
        self.status_var.set(f"Đang chuẩn hóa metadata cho {len(files_snap)} tệp...")

        def _worker() -> None:
            ok_cnt = 0
            for p in files_snap:
                ok_f, _tags = smart_tagfix.apply_tag_fix_in_place(p)
                if ok_f:
                    ok_cnt += 1
            self.after(0, lambda: self.status_var.set(f"Đã chuẩn hóa tag cho {ok_cnt}/{len(files_snap)} tệp."))
            self.after(0, lambda: messagebox.showinfo("Sửa font Tag", f"Hoàn tất: {ok_cnt}/{len(files_snap)} tệp đã được cập nhật tag."))

        threading.Thread(target=_worker, daemon=True).start()

    def _generate_auto_chapters(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Tạo Chapter & .CUE", "Hãy thêm tệp vào hàng đợi trước.")
            return
        target = self.files[self._selected_file_index()]
        self.status_var.set(f"Đang dò điểm chuyển chương cho {target.name}...")

        def _worker() -> None:
            try:
                chaps = smart_autochapter.detect_chapter_boundaries(target)
                if not chaps:
                    self.after(0, lambda: messagebox.showinfo("Tạo Chapter", f"Không xác định được thời lượng của {target.name}."))
                    return
                cue_p = smart_autochapter.write_cue_from_chapters(target, chaps)
                meta_p = smart_autochapter.write_ffmetadata_chapters(chaps, target.with_suffix(".ffmeta"))
                self.after(0, lambda: self.status_var.set(f"Đã tạo {len(chaps)} chapter: {cue_p.name}"))
                self.after(0, lambda: messagebox.showinfo("Tạo Chapter & .CUE", f"Đã tạo {len(chaps)} chapter:\n- {cue_p}\n- {meta_p}"))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi tạo Chapter", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _export_queue_previews(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Xuất Highlight 30s", "Hãy thêm tệp vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang cắt đoạn Highlight 30s cho {len(files_snap)} tệp...")

        def _worker() -> None:
            ok_cnt = 0
            last_dir: Path | None = None
            for p in files_snap:
                try:
                    out_p = smart_preview.export_preview_clip(p, clip_sec=30.0)
                    ok_cnt += 1
                    last_dir = out_p.parent
                except Exception:
                    pass
            msg = f"Đã xuất {ok_cnt}/{len(files_snap)} đoạn Highlight 30s vào:\n{last_dir or '_previews/'}"
            self.after(0, lambda: self.status_var.set(f"Xuất Highlight xong: {ok_cnt}/{len(files_snap)} tệp."))
            self.after(0, lambda: messagebox.showinfo("Xuất Highlight 30s", msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _run_benchmark(self) -> None:
        if self._running:
            return
        self.status_var.set("Đang đo tốc độ FFmpeg & phần cứng AI...")

        def _worker() -> None:
            try:
                res = smart_bench.run_local_benchmark()
                self.after(0, lambda: self.status_var.set(f"Benchmark xong: {res['ffmpeg_xrt']}x RT | Gợi ý: {res['recommended_preset']}"))
                self.after(0, lambda r=res["report"]: messagebox.showinfo("Benchmark hiệu năng", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi Benchmark", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _audit_stereo_queue(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Kiểm tra Stereo", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang phân tích sức khỏe Stereo cho {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                items = [smart_stereo.analyze_stereo_health(p) for p in files_snap]
                rep = smart_stereo.format_stereo_report(items)
                self.after(0, lambda: self.status_var.set("Kiểm tra Stereo hoàn tất."))
                self.after(0, lambda r=rep: messagebox.showinfo("Kiểm tra sức khỏe Stereo", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi Stereo", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _classify_queue_mood(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Phân loại Mood", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang phân loại Thể loại & Mood cho {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                res_list, summary = smart_mood.classify_queue_mood(files_snap)
                lines = [summary, ""] + [
                    f"- {it['name']}: {it['genre']} / {it['mood']} (Energy={it['energy_score']})"
                    for it in res_list[:25]
                ]
                msg = "\n".join(lines)
                self.after(0, lambda: self.status_var.set(summary))
                self.after(0, lambda m=msg: messagebox.showinfo("Phân loại Thể loại & Mood", m))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi Auto-Mood", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _build_smart_playlists_dialog(self) -> None:
        if self._running:
            return
        raw = self.output_var.get().strip()
        target = raw if raw else filedialog.askdirectory(title="Chọn thư mục nhạc để tạo Smart Playlists")
        if not target:
            return
        self.status_var.set("Đang quét & tạo Smart Playlists...")

        def _worker() -> None:
            try:
                pls = smart_playlists.scan_and_build_playlists(Path(target))
                msg = f"Đã tạo {len(pls)} playlist thông minh trong:\n{Path(target) / '_playlists'}"
                self.after(0, lambda: self.status_var.set(f"Đã tạo {len(pls)} Smart Playlists."))
                self.after(0, lambda: messagebox.showinfo("Smart Playlists", msg))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi Smart Playlists", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _optimize_covers_dialog(self) -> None:
        if self._running:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục chứa ảnh bìa cần tối ưu 1:1")
        if not folder:
            return
        self.status_var.set("Đang tối ưu ảnh bìa 1:1 vuông HD...")

        def _worker() -> None:
            try:
                outs = smart_cover_opt.batch_optimize_covers(Path(folder))
                self.after(0, lambda: self.status_var.set(f"Đã tối ưu {len(outs)} ảnh bìa."))
                self.after(0, lambda: messagebox.showinfo("Tối ưu ảnh bìa 1:1", f"Đã tối ưu {len(outs)} ảnh bìa thành công."))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi tối ưu ảnh bìa", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _clean_library_dialog(self) -> None:
        if self._running:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục thư viện cần quét rác")
        if not folder:
            return
        try:
            scan_res = smart_cleaner.scan_library_junk(Path(folder))
            preview = smart_cleaner.clean_library_junk(scan_res, dry_run=True)
            if preview["files_removed"] == 0 and preview["dirs_removed"] == 0:
                messagebox.showinfo("Dọn rác thư viện", "Thư viện sạch sẽ, không phát hiện tệp rác hoặc thư mục rỗng.")
                return
            if messagebox.askyesno(
                "Dọn rác thư viện",
                f"{scan_res['summary']}\n\nXóa {preview['files_removed']} tệp rác và {preview['dirs_removed']} thư mục rỗng?",
            ):
                act = smart_cleaner.clean_library_junk(scan_res, dry_run=False)
                msg = f"Đã dọn {act['files_removed']} tệp và {act['dirs_removed']} thư mục rỗng."
                self.status_var.set(msg)
                messagebox.showinfo("Dọn rác thư viện", msg)
        except Exception as exc:
            messagebox.showerror("Lỗi dọn rác", str(exc))

    def _show_stats_dashboard(self) -> None:
        raw = self.output_var.get().strip()
        out_p = Path(raw).expanduser().resolve() if raw else self._last_output_dir
        try:
            st = smart_stats.collect_library_stats(out_p)
            txt = smart_stats.format_stats_text(st)
            if out_p is not None and out_p.is_dir():
                dash = smart_stats.write_stats_html_dashboard(st, out_p / "library_dashboard.html")
                txt += f"\n\nĐã xuất Dashboard: {dash}"
            messagebox.showinfo("Thống kê Thư viện & AI", txt)
        except Exception as exc:
            messagebox.showerror("Lỗi thống kê", str(exc))

    def _backup_config_dialog(self) -> None:
        picked = filedialog.asksaveasfilename(
            title="Sao lưu cấu hình & Luật AI",
            defaultextension=".zip",
            initialfile="upsample_config_backup.zip",
            filetypes=(("ZIP Archive", "*.zip"), ("Tất cả tệp", "*.*")),
        )
        if not picked:
            return
        try:
            zp, inc = smart_backup.export_config_backup(_ROOT_DIR, Path(picked))
            messagebox.showinfo("Sao lưu cấu hình", f"Đã sao lưu {len(inc)} tệp cấu hình vào:\n{zp}")
        except Exception as exc:
            messagebox.showerror("Lỗi sao lưu", str(exc))

    def _restore_config_dialog(self) -> None:
        if self._running:
            return
        picked = filedialog.askopenfilename(
            title="Chọn tệp sao lưu cấu hình (.zip)",
            filetypes=(("ZIP Archive", "*.zip"), ("Tất cả tệp", "*.*")),
        )
        if not picked:
            return
        try:
            restored = smart_backup.restore_config_backup(Path(picked), _ROOT_DIR)
            self._load_settings()
            messagebox.showinfo("Khôi phục cấu hình", f"Đã khôi phục {len(restored)} tệp:\n" + "\n".join(restored))
        except Exception as exc:
            messagebox.showerror("Lỗi khôi phục", str(exc))

    def _grade_queue_quality(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Chấm điểm Master", "Hãy thêm tệp âm thanh vào hàng đợi trước.")
            return
        files_snap = list(self.files)
        self.status_var.set(f"Đang chấm điểm chất lượng Master cho {len(files_snap)} tệp...")

        def _worker() -> None:
            try:
                _items, rep = smart_grader.grade_batch_report(files_snap)
                self.after(0, lambda: self.status_var.set("Chấm điểm Master hoàn tất."))
                self.after(0, lambda r=rep: messagebox.showinfo("Chấm điểm chất lượng Master (A+ đến F)", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi chấm điểm", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _synthesize_profile_dialog(self) -> None:
        if self._running:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục nhạc mẫu để phân tích")
        if not folder:
            return
        try:
            prof, reason = smart_profiles.synthesize_profile_from_folder(Path(folder))
            self._apply_settings_payload(prof)
            self._save_settings()
            self.status_var.set(reason)
            messagebox.showinfo("Tự tạo Profile chuẩn", f"{reason}\n\nĐã áp dụng Profile vào giao diện!")
        except Exception as exc:
            messagebox.showerror("Lỗi phân tích thư mục", str(exc))

    def _organize_library_dialog(self) -> None:
        if self._running:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục nhạc cần sắp xếp theo Artist/Album")
        if not folder:
            return
        try:
            root_p = Path(folder).expanduser().resolve()
            tpl = self.name_template_var.get().strip() or "artist_album_track"
            plan = smart_organizer.plan_library_organization(root_p, root_p, template=tpl)
            if not plan:
                messagebox.showinfo("Sắp xếp thư viện", "Tất cả tệp đã đúng vị trí theo mẫu.")
                return
            if messagebox.askyesno(
                "Sắp xếp thư viện",
                f"Sẽ di chuyển {len(plan)} tệp theo mẫu '{tpl}' và lưu nhật ký hoàn tác (organize_undo.json). Tiếp tục?",
            ):
                res = smart_organizer.apply_library_organization(
                    plan, dry_run=False, journal_path=root_p / "organize_undo.json"
                )
                msg = f"Đã sắp xếp {res['moved']} tệp.\nJournal Undo: {res['journal']}"
                self.status_var.set(f"Đã sắp xếp {res['moved']} tệp.")
                messagebox.showinfo("Sắp xếp thư viện", msg)
        except Exception as exc:
            messagebox.showerror("Lỗi sắp xếp thư viện", str(exc))

    def _undo_organize_dialog(self) -> None:
        if self._running:
            return
        picked = filedialog.askopenfilename(
            title="Chọn tệp organize_undo.json",
            filetypes=(("Undo Journal", "*.json"), ("Tất cả tệp", "*.*")),
        )
        if not picked:
            return
        try:
            res = smart_organizer.undo_library_organization(Path(picked))
            messagebox.showinfo(
                "Hoàn tác sắp xếp",
                f"Đã khôi phục {res['restored']} tệp về vị trí cũ (bỏ qua {res['skipped']}).",
            )
        except Exception as exc:
            messagebox.showerror("Lỗi hoàn tác", str(exc))

    def _shift_lrc_dialog(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa các tệp .LRC")
        if not folder:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Chỉnh lệch thời gian Lyric (.LRC)")
        dlg.resizable(False, False)
        dlg.transient(self)
        off_var = tk.StringVar(value="0.0")
        frm = ttk.Frame(dlg, padding=14)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Độ lệch thời gian (giây, VD +1.5 hoặc -0.8):").pack(anchor="w")
        ttk.Entry(frm, textvariable=off_var, width=18).pack(fill="x", pady=(6, 10))

        def _apply() -> None:
            try:
                off = float(off_var.get() or 0.0)
                mods = smart_lrc_sync.batch_shift_lrc_folder(Path(folder), off)
                dlg.destroy()
                messagebox.showinfo("Chỉnh lệch .LRC", f"Đã dịch {off:+.2f}s cho {len(mods)} tệp .lrc.")
            except Exception as exc:
                messagebox.showerror("Lỗi chỉnh .LRC", str(exc), parent=dlg)

        ttk.Button(frm, text="Áp dụng", style="Accent.TButton", command=_apply).pack(side="right")

    def _apply_recipe_dialog(self) -> None:
        if self._running:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Kịch bản tự động hóa (Recipes)")
        dlg.resizable(False, False)
        dlg.transient(self)
        frm = ttk.Frame(dlg, padding=14)
        frm.pack(fill="both", expand=True)
        title_to_key = {str(v["title"]): k for k, v in smart_recipes.AUTOMATION_RECIPES.items()}
        sel_var = tk.StringVar(value=next(iter(title_to_key.keys())))
        desc_var = tk.StringVar(value=str(next(iter(smart_recipes.AUTOMATION_RECIPES.values()))["desc"]))
        ttk.Label(frm, text="Chọn kịch bản tự động hóa:").pack(anchor="w")
        cb = ttk.Combobox(frm, textvariable=sel_var, state="readonly", values=tuple(title_to_key.keys()), width=46)
        cb.pack(fill="x", pady=(6, 6))

        def _on_sel(_e: Any = None) -> None:
            rk = title_to_key.get(sel_var.get(), "")
            if rk in smart_recipes.AUTOMATION_RECIPES:
                desc_var.set(str(smart_recipes.AUTOMATION_RECIPES[rk]["desc"]))

        cb.bind("<<ComboboxSelected>>", _on_sel)
        ttk.Label(frm, textvariable=desc_var, wraplength=380, justify="left").pack(anchor="w", pady=(0, 10))

        def _apply() -> None:
            rk = title_to_key.get(sel_var.get(), "")
            if rk:
                payload, desc = smart_recipes.get_recipe_payload(rk)
                self._apply_settings_payload(payload)
                self._save_settings()
                self.status_var.set(f"Đã nạp Recipe: {sel_var.get()}")
                dlg.destroy()
                messagebox.showinfo("Kịch bản tự động hóa", f"Đã áp dụng: {sel_var.get()}\n\n{desc}")

        ttk.Button(frm, text="Áp dụng Recipe", style="Accent.TButton", command=_apply).pack(side="right")

    def _copy_cli_command(self) -> None:
        inputs = [str(p) for p in self.files[:5]]
        cmd = smart_recipes.build_cli_command_from_settings(self._build_settings_payload(), inputs=inputs)
        self.clipboard_clear()
        self.clipboard_append(cmd)
        self.status_var.set("Đã sao chép lệnh CLI từ cấu hình hiện tại vào Clipboard.")
        messagebox.showinfo("Lệnh CLI", cmd)

    def _find_upgrade_candidates_dialog(self) -> None:
        if self._running:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục nhạc cần quét nâng cấp AI")
        if not folder:
            return
        self.status_var.set("Đang quét tìm các bài chất lượng thấp cần nâng cấp...")

        def _worker() -> None:
            try:
                res = smart_upgrade_finder.scan_upgrade_candidates(Path(folder))
                cands = res["all_candidates"]
                if cands:
                    self.after(0, lambda ps=[Path(c["path"]) for c in cands]: self._add_paths(ps))
                self.after(0, lambda: self.status_var.set(res["summary"]))
                self.after(0, lambda r=res["summary"]: messagebox.showinfo("Quét bài cần nâng cấp AI", r))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi quét nâng cấp", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _inspect_album_seq_dialog(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục Album cần kiểm tra thứ tự Track")
        if not folder:
            return
        try:
            seq = smart_album_seq.inspect_album_sequence(Path(folder))
            messagebox.showinfo("Kiểm tra thứ tự Album", seq["summary"])
        except Exception as exc:
            messagebox.showerror("Lỗi kiểm tra Album", str(exc))

    def _export_web_gallery_dialog(self) -> None:
        raw = self.output_var.get().strip()
        folder = raw if raw else filedialog.askdirectory(title="Chọn thư mục chứa nhạc xuất Web Gallery")
        if not folder:
            return
        try:
            g_p, cnt = smart_gallery.build_audio_gallery_html(Path(folder))
            self.status_var.set(f"Đã xuất Web Gallery ({cnt} bài): {g_p.name}")
            messagebox.showinfo("Xuất Web Gallery HTML5", f"Đã tạo trang nghe nhạc ({cnt} bài):\n{g_p}")
        except Exception as exc:
            messagebox.showerror("Lỗi xuất Web Gallery", str(exc))

    def _export_catalog_dialog(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục kho nhạc cần xuất Danh mục")
        if not folder:
            return
        self.status_var.set("Đang quét & xuất danh mục kho nhạc...")

        def _worker() -> None:
            try:
                root_p = Path(folder)
                items = smart_catalog.scan_music_catalog(root_p)
                written = smart_catalog.export_music_catalog(items, root_p)
                msg = f"Đã xuất danh mục {len(items)} bài vào {root_p}:\n- " + "\n- ".join(v.name for v in written.values())
                self.after(0, lambda: self.status_var.set(f"Đã xuất danh mục {len(items)} bài."))
                self.after(0, lambda m=msg: messagebox.showinfo("Xuất danh mục kho nhạc", m))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi xuất danh mục", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _package_release_dialog(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục Album để đóng gói Release .ZIP")
        if not folder:
            return
        try:
            rel = smart_deliver.build_release_package(Path(folder))
            msg = f"Đã đóng gói Release ({rel['file_count']} tệp, {rel['size_mb']:.2f} MB):\n{rel['zip_path']}"
            self.status_var.set(f"Đã đóng gói Release: {Path(rel['zip_path']).name}")
            messagebox.showinfo("Đóng gói Album Release", msg)
        except Exception as exc:
            messagebox.showerror("Lỗi đóng gói Release", str(exc))

    def _get_target_lufs(self) -> float:
        return float(LUFS_PRESETS.get(self.lufs_var.get(), -14.0))

    def _collect_gui_settings(self) -> tuple[Path | None, int | None, bool, str, bool, str, bool, bool, bool, int, Path | None, bool]:
        """Collect current GUI encoding, cleanup, output, and reference settings."""
        rate_str = self.rate_var.get()
        if rate_str == "Tự động (Tối ưu)":
            rate = -1
        elif rate_str == "Giữ nguyên":
            rate = None
        else:
            rate = int(rate_str.split()[0])
        clean = CLEAN_LABEL_TO_KEY.get(self.clean_var.get(), "off")
        fmt = FORMAT_LABEL_TO_KEY.get(self.format_var.get(), "flac16")
        out_dir = Path(self.output_var.get().strip()) if self.output_var.get().strip() else None
        ref_path = Path(self.ref_var.get().strip()) if self.ref_var.get().strip() else None
        return (
            out_dir,
            rate,
            self.overwrite_var.get(),
            clean,
            self.normalize_var.get(),
            fmt,
            self.keep_tree_var.get(),
            self.resume_var.get(),
            self.export_stems_var.get(),
            2 if self.ai_shifts_var.get() else 1,
            ref_path,
            self.package_rar_var.get(),
        )

    def _get_yt_raw(self) -> str:
        return self.yt_text.get("1.0", "end-1c")

    def _update_yt_count(self, _event: Any = None) -> None:
        import yt_download

        valid, invalid = yt_download.parse_youtube_urls(self._get_yt_raw())
        if invalid:
            self.yt_count_var.set(f"{len(valid)} link ({len(invalid)} lỗi)")
        else:
            self.yt_count_var.set(f"{len(valid)} link")

    def _clear_yt(self) -> None:
        if self._running:
            return
        self.yt_text.delete("1.0", "end")
        self.yt_count_var.set("0 link")
        self._save_session()

    def _update_ytdlp(self) -> None:
        if self._running:
            return
        self.yt_update_btn.configure(state="disabled")
        self.status_var.set("Đang cập nhật yt-dlp...")

        def _worker() -> None:
            import yt_download

            ok, msg = yt_download.update_ytdlp()

            def _done() -> None:
                self.yt_update_btn.configure(state="normal")
                self.status_var.set("Cập nhật yt-dlp xong." if ok else "Cập nhật yt-dlp thất bại.")
                if ok:
                    messagebox.showinfo("Cập nhật yt-dlp", msg or "Đã cập nhật yt-dlp lên bản mới nhất.")
                else:
                    messagebox.showerror("Lỗi cập nhật yt-dlp", msg)

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _smart_recommend_preset(self) -> None:
        """Analyze queued files / YouTube links and auto-select the best quick preset."""
        if self._running:
            return
        files_snap = list(self.files)
        has_yt = bool(self._get_yt_raw().strip())
        self.smart_btn.configure(state="disabled")
        self.status_var.set("Đang phân tích thông minh để chọn Preset tối ưu...")

        def _worker() -> None:
            try:
                import auto_router

                key, reason = auto_router.recommend_preset_for_files(files_snap, has_yt_urls=has_yt)

                def _done() -> None:
                    self.smart_btn.configure(state="normal")
                    self._apply_quick_preset(key)
                    self.preset_desc_var.set(reason)
                    self.status_var.set(reason)

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)

                def _fail() -> None:
                    self.smart_btn.configure(state="normal")
                    self.status_var.set("Không phân tích được preset tự động.")
                    messagebox.showerror("Gợi ý thông minh", err_msg)

                self.after(0, _fail)

        threading.Thread(target=_worker, daemon=True).start()

    def _load_yt_file(self) -> None:
        if self._running:
            return
        name = filedialog.askopenfilename(filetypes=(("Text files", "*.txt"), ("Tất cả tệp", "*.*")))
        if not name:
            return
        import yt_download

        valid, invalid = yt_download.load_youtube_urls_from_file(Path(name))
        if not valid and not invalid:
            messagebox.showinfo("Thông tin", "Tệp không có link YouTube nào.")
            return
        cur, _ = yt_download.parse_youtube_urls(self._get_yt_raw())
        merged = list(dict.fromkeys([*cur, *valid]))
        self.yt_text.delete("1.0", "end")
        if merged:
            self.yt_text.insert("1.0", "\n".join(merged))
        self._update_yt_count()

    def _start(self, use_modal: bool | None = None) -> None:
        if self._running:
            return
        eff_modal = bool(self.modal_enabled_var.get()) if use_modal is None else bool(use_modal)
        if eff_modal:
            try:
                u = modal_client.normalize_endpoint_url(self.modal_url_var.get())
                if not u:
                    raise ValueError("Chưa nhập Modal Endpoint URL.")
            except Exception as exc:
                messagebox.showinfo("Modal GPU", f"{exc}\nHãy cấu hình URL & API Key rồi bấm Lưu.")
                self._open_modal_settings_dialog()
                return
        self._save_settings()
        raw_yt = self._get_yt_raw().strip()
        if not self.files and not raw_yt:
            messagebox.showinfo("Thông tin", "Hãy thêm tệp âm thanh hoặc dán link YouTube trước.")
            return

        yt_urls: list[str] = []
        yt_invalid: list[str] = []
        if raw_yt:
            import yt_download

            yt_urls, yt_invalid = yt_download.parse_youtube_urls(raw_yt)
            if not yt_urls and not self.files:
                messagebox.showerror(
                    "Lỗi",
                    "Không tìm thấy link YouTube hợp lệ nào (hỗ trợ youtube.com, music.youtube.com, youtu.be).",
                )
                return

        (
            out_dir, rate, overwrite, clean, normalize, fmt,
            keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar,
        ) = self._collect_gui_settings()

        self._cancel_event.clear()
        self._batch_gate.resume()
        self._running = True
        self._last_run_used_modal = eff_modal
        self.start_btn.configure(state="disabled")
        self.start_modal_btn.configure(state="disabled")
        self.pause_btn.configure(text="Tạm dừng", state="normal")
        self.retry_btn.configure(state="disabled")
        self.yt_load_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")

        if not self.files:
            target_dir = out_dir.expanduser().resolve() if out_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
            self.bar.configure(maximum=len(yt_urls) * 100, value=0)
            skip_note = f" (bỏ qua {len(yt_invalid)} dòng lỗi)" if yt_invalid else ""
            mode_tag = " [Modal GPU]" if eff_modal else " [Nội bộ]"
            self.status_var.set(f"Đang xử lý {len(yt_urls)} link YouTube{skip_note}{mode_tag}...")
            threading.Thread(
                target=self._youtube_worker,
                args=(yt_urls, yt_invalid, target_dir, rate, overwrite, clean, normalize, fmt, resume, export_stems, ai_shifts, ref_path, package_rar),
                kwargs={"use_modal": eff_modal},
                daemon=True,
            ).start()
            return

        yt_after = (yt_urls, yt_invalid) if yt_urls else None
        for idx in range(len(self.entries)):
            self._set_row_state(idx, "Chờ", tag="pending", elapsed="-", output="")
        indexed_entries = list(enumerate(self.entries))
        if bool(self.smart_sort_var.get()) and len(indexed_entries) >= 2:
            indexed_entries = smart_system.sort_entries_shortest_first(indexed_entries)
        self.bar.configure(maximum=len(self.files) * 100, value=0)
        mode_tag = " [Modal GPU]" if eff_modal else " [Nội bộ]"
        self.status_var.set(f"Đang phân tích & chuẩn bị {len(self.files)} tệp{mode_tag}...")
        threading.Thread(
            target=self._worker,
            args=(
                indexed_entries, out_dir, rate, overwrite, clean,
                normalize, fmt, keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar, yt_after,
            ),
            kwargs={"use_modal": eff_modal},
            daemon=True,
        ).start()

    def _retry_failed(self) -> None:
        if self._running:
            return
        failed_items = [
            (idx, self.entries[idx])
            for idx, iid in enumerate(self._row_iids)
            if self._row_states.get(iid) == "error"
        ]
        raw_yt = self._get_yt_raw().strip()
        if not failed_items and not raw_yt:
            messagebox.showinfo("Thử lại mục lỗi", "Không có mục lỗi nào để thử lại.")
            return
        (
            out_dir, rate, overwrite, clean, normalize, fmt,
            keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar,
        ) = self._collect_gui_settings()
        yt_after: tuple[list[str], list[str]] | None = None
        if raw_yt:
            import yt_download

            yt_urls, yt_invalid = yt_download.parse_youtube_urls(raw_yt)
            if yt_urls:
                yt_after = (yt_urls, yt_invalid)

        self._cancel_event.clear()
        self._batch_gate.resume()
        self._running = True
        self.start_btn.configure(state="disabled")
        self.start_modal_btn.configure(state="disabled")
        self.pause_btn.configure(text="Tạm dừng", state="normal")
        self.retry_btn.configure(state="disabled")
        self.yt_load_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")

        if not failed_items and yt_after is not None:
            target_dir = out_dir.expanduser().resolve() if out_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
            self.bar.configure(maximum=len(yt_after[0]) * 100, value=0)
            self.status_var.set(f"Đang thử lại {len(yt_after[0])} link YouTube...")
            threading.Thread(
                target=self._youtube_worker,
                args=(yt_after[0], yt_after[1], target_dir, rate, overwrite, clean, normalize, fmt, resume, export_stems, ai_shifts, ref_path, package_rar),
                kwargs={"use_modal": self._last_run_used_modal},
                daemon=True,
            ).start()
            return

        for idx, _ in failed_items:
            self._set_row_state(idx, "Chờ thử lại", tag="pending", elapsed="-", output="")
        self.bar.configure(maximum=len(failed_items) * 100, value=0)
        self.status_var.set(f"Đang thử lại {len(failed_items)} mục lỗi...")
        threading.Thread(
            target=self._worker,
            args=(
                failed_items, out_dir, rate, overwrite, clean,
                normalize, fmt, keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar, yt_after,
            ),
            kwargs={"use_modal": self._last_run_used_modal},
            daemon=True,
        ).start()

    def _run_post_batch_action(self, ok_count: int, elapsed: float) -> None:
        """Run user-selected post-batch action (Open folder or 15s cancellable Sleep)."""
        if self._cancel_event.is_set() or ok_count <= 0:
            return
        action = (self.post_action_var.get() or "Thông báo").strip()
        if action == "Mở thư mục xuất":
            self._open_out_dir()
            return
        if action != "Ngủ máy (Sleep)":
            return

        dlg = tk.Toplevel(self)
        dlg.title("Tự động ngủ máy")
        dlg.resizable(False, False)
        dlg.transient(self)
        rem = [15]
        cancelled = [False]
        msg_var = tk.StringVar(value=f"Đã xong batch ({elapsed:.0f}s). Máy sẽ ngủ sau {rem[0]} giây...")
        ttk.Label(dlg, textvariable=msg_var, padding=(16, 14, 16, 8)).pack()

        def _abort() -> None:
            cancelled[0] = True
            try:
                dlg.destroy()
            except Exception:
                pass

        ttk.Button(dlg, text="Hủy ngủ máy", style="Danger.TButton", command=_abort).pack(pady=(0, 12))
        dlg.protocol("WM_DELETE_WINDOW", _abort)

        def _tick() -> None:
            if cancelled[0] or not dlg.winfo_exists():
                return
            rem[0] -= 1
            if rem[0] <= 0:
                try:
                    dlg.destroy()
                except Exception:
                    pass
                smart_system.suspend_system()
                return
            msg_var.set(f"Đã xong batch ({elapsed:.0f}s). Máy sẽ ngủ sau {rem[0]} giây...")
            dlg.after(1000, _tick)

        dlg.after(1000, _tick)

    def _youtube_worker(
        self,
        urls: list[str],
        invalid_lines: list[str],
        target_dir: Path,
        rate: int | None,
        overwrite: bool,
        clean: str,
        normalize: bool,
        fmt: str,
        resume: bool,
        export_stems: bool,
        ai_shifts: int,
        ref_path: Path | None,
        package_rar: bool,
        local_summary: str | None = None,
        use_modal: bool | None = None,
    ) -> None:
        import yt_download

        ok, skip, dl_count = 0, 0, 0
        ok_lines: list[str] = []
        ok_items: list[dict[str, Any]] = []
        created_outputs: list[Path] = []
        skip_lines: list[str] = [f"LINK KHÔNG HỢP LỆ: {x}" for x in invalid_lines]
        err: list[str] = []
        failed_urls: list[str] = []
        total_urls = len(urls)
        t0 = time.monotonic()

        yt_tmp_ctx = tempfile.TemporaryDirectory(prefix="yt_dl_") if package_rar else None
        dl_dir = Path(yt_tmp_ctx.name) if yt_tmp_ctx is not None else target_dir
        prefetch_ex = ThreadPoolExecutor(max_workers=1) if total_urls >= 2 else None
        next_dl_fut: Any = None
        smart_system.cleanup_orphan_part_files(target_dir)
        smart_system.prevent_sleep(True)
        modal_url, modal_key, modal_timeout = ("", "", modal_client.DEFAULT_TIMEOUT_SEC)
        use_m = bool(self.modal_enabled_var.get()) if use_modal is None else bool(use_modal)
        if use_m:
            try:
                modal_url, modal_key, modal_timeout = self._resolve_modal_runtime_endpoint(force_modal=True)
                self.after(0, lambda: self.status_var.set("Đang khởi động GPU trên Modal..."))
            except Exception as exc:
                err.append(f"Modal: {exc}")
        try:
            for u_idx, url in enumerate(urls):
                if self._cancel_event.is_set():
                    if next_dl_fut is not None:
                        try:
                            next_dl_fut.result()
                        except Exception:
                            pass
                        next_dl_fut = None
                    skip += 1
                    skip_lines.append(f"HỦY: {url}")
                    continue

                base_val = u_idx * 100.0

                def _eta_suffix(overall: float) -> str:
                    frac = overall / (total_urls * 100.0)
                    if frac < 0.02:
                        return ""
                    elapsed = time.monotonic() - t0
                    return f" | còn {_format_eta(elapsed * (1.0 - frac) / frac)}"

                yt_last_ui = [0.0]

                def on_dl(pct: float, stage: str, idx: int = u_idx, bv: float = base_val) -> None:
                    now = time.monotonic()
                    if pct < 99.5 and (now - yt_last_ui[0]) < 0.10:
                        return
                    yt_last_ui[0] = now
                    overall = bv + min(30.0, pct * 0.30)
                    eta = _eta_suffix(overall)
                    msg = f"[{idx + 1}/{total_urls}] Đang {stage} — {pct:.0f}%{eta}"

                    def _apply_dl(v: float = overall, m: str = msg) -> None:
                        self.bar.configure(value=v)
                        self.status_var.set(m)

                    self.after(0, _apply_dl)

                try:
                    if resume and not overwrite:
                        prev = smart_history.get_default_history().is_yt_done(url)
                        if prev is not None:
                            skip += 1
                            skip_lines.append(f"BỎ QUA (Lịch sử): {url} -> {prev.get('output', '')}")
                            self.after(0, lambda v=(u_idx + 1) * 100.0: self.bar.configure(value=v))
                            self.after(0, lambda u=url: self.status_var.set(f"Bỏ qua từ lịch sử: {u}"))
                            continue

                    if next_dl_fut is not None:
                        downloaded = next_dl_fut.result()
                        next_dl_fut = None
                    else:
                        downloaded = yt_download.download_youtube_mp3(
                            url,
                            dl_dir,
                            progress_cb=on_dl,
                            cancel_event=self._cancel_event,
                            proc_registry=self._active_procs,
                            proc_lock=self._proc_lock,
                            sponsorblock=bool(self.sponsorblock_var.get()),
                            cookies_from_browser=self.yt_cookies_var.get(),
                            split_chapters=bool(self.split_chapters_var.get()),
                        )
                    if (
                        prefetch_ex is not None
                        and u_idx + 1 < total_urls
                        and not self._cancel_event.is_set()
                        and not (resume and not overwrite and smart_history.get_default_history().is_yt_done(urls[u_idx + 1]) is not None)
                    ):
                        next_dl_fut = prefetch_ex.submit(
                            yt_download.download_youtube_mp3,
                            urls[u_idx + 1],
                            dl_dir,
                            progress_cb=None,
                            cancel_event=self._cancel_event,
                            proc_registry=self._active_procs,
                            proc_lock=self._proc_lock,
                            sponsorblock=bool(self.sponsorblock_var.get()),
                            cookies_from_browser=self.yt_cookies_var.get(),
                            split_chapters=bool(self.split_chapters_var.get()),
                        )
                    dl_count += len(downloaded)
                    self._last_output_dir = target_dir
                    if not package_rar:
                        self.after(0, lambda ps=list(downloaded): self._add_paths(ps))
                    n_dl = len(downloaded)
                    for m_idx, mp3_path in enumerate(downloaded):
                        if not self._batch_gate.wait_if_paused(self._cancel_event):
                            raise InterruptedError("Đã hủy.")
                        smart_throttle.check_memory_pressure(1.5)
                        if self._cancel_event.is_set():
                            raise InterruptedError("Đã hủy.")

                        def on_up(
                            pct: float,
                            speed: str,
                            uidx: int = u_idx,
                            bv: float = base_val,
                            mi: int = m_idx,
                            ntot: int = n_dl,
                            name: str = mp3_path.name,
                        ) -> None:
                            now = time.monotonic()
                            if pct < 99.5 and (now - yt_last_ui[0]) < 0.10:
                                return
                            yt_last_ui[0] = now
                            overall = bv + 30.0 + ((mi + pct / 100.0) / ntot) * 70.0
                            sp = f" ({speed})" if speed else ""
                            eta = _eta_suffix(overall)
                            msg = f"[{uidx + 1}/{total_urls}] Upsample {name} — {pct:.0f}%{sp}{eta}"

                            def _apply_up(v: float = overall, m: str = msg) -> None:
                                self.bar.configure(value=v)
                                self.status_var.set(m)

                            self.after(0, _apply_up)

                        notes: list[str] = []
                        eff_clean, eff_fmt, eff_norm, eff_lufs = clean, fmt, normalize, self._get_target_lufs()
                        eff_bpm = bool(self.auto_bpm_key_var.get())
                        eff_pod = bool(self.podcast_polish_var.get())
                        eff_dehum = bool(self.auto_dehum_var.get())
                        eff_declip = bool(self.auto_declip_var.get())
                        eff_mono = bool(self.auto_monobass_var.get())
                        eff_fade = bool(self.auto_fade_var.get())
                        eff_fix_tags = bool(self.fix_tags_var.get())
                        eff_warmth = self.analog_warmth_var.get().strip()
                        eff_ultra_smooth = bool(self.ultra_smooth_var.get())
                        rule_tag = ""
                        if bool(self.auto_rules_var.get()):
                            ov, rname = smart_rules.resolve_file_overrides(mp3_path)
                            if ov:
                                eff_clean = str(ov.get("clean", eff_clean))
                                eff_fmt = str(ov.get("output_format", eff_fmt))
                                eff_norm = bool(ov.get("normalize", eff_norm))
                                eff_lufs = float(ov.get("target_lufs", eff_lufs))
                                eff_bpm = bool(ov.get("auto_bpm_key", eff_bpm))
                                eff_pod = bool(ov.get("podcast_polish", eff_pod))
                                eff_dehum = bool(ov.get("auto_dehum", eff_dehum))
                                eff_declip = bool(ov.get("auto_declip", eff_declip))
                                eff_mono = bool(ov.get("auto_monobass", eff_mono))
                                eff_fade = bool(ov.get("auto_fade", eff_fade))
                                eff_fix_tags = bool(ov.get("fix_tags", eff_fix_tags))
                                eff_warmth = str(ov.get("analog_warmth", eff_warmth))
                                eff_ultra_smooth = bool(ov.get("ultra_smooth", eff_ultra_smooth))
                                rule_tag = f"Rule({rname})"
                        if modal_url:
                            dest = modal_client.offload_upsample(
                                mp3_path, target_dir, modal_url, modal_key,
                                sample_rate=rate, overwrite=overwrite, clean=eff_clean,
                                normalize=eff_norm, info_out=notes, output_format=eff_fmt,
                                cancel_event=self._cancel_event, progress_cb=on_up,
                                skip_existing=resume, ai_shifts=ai_shifts, reference=ref_path,
                                package_rar=package_rar, target_lufs=eff_lufs,
                                trim_silence=bool(self.trim_silence_var.get()),
                                run_qa=bool(self.qa_var.get()), auto_fade=eff_fade,
                                fix_tags=eff_fix_tags,
                                auto_stereo_fix=bool(self.auto_stereo_fix_var.get()),
                                auto_mood_tag=bool(self.auto_mood_tag_var.get()),
                                podcast_polish=eff_pod, auto_dehum=eff_dehum,
                                auto_declip=eff_declip, auto_monobass=eff_mono,
                                analog_warmth=eff_warmth, ultra_smooth=eff_ultra_smooth,
                                auto_bpm_key=eff_bpm, timeout=modal_timeout,
                            )
                        else:
                            dest = upsample_with_smart_retry(
                                mp3_path, target_dir, rate, overwrite, eff_clean, eff_norm, notes, eff_fmt,
                                smart_retry=bool(self.smart_retry_var.get()),
                                cancel_event=self._cancel_event,
                                proc_registry=self._active_procs,
                                proc_lock=self._proc_lock,
                                progress_cb=on_up,
                                skip_existing=resume,
                                export_stems=export_stems,
                                ai_shifts=ai_shifts,
                                reference=ref_path,
                                package_rar=package_rar,
                                target_lufs=eff_lufs,
                                trim_silence=bool(self.trim_silence_var.get()),
                                run_qa=bool(self.qa_var.get()),
                                smart_organize=bool(self.smart_org_var.get()),
                                auto_cover=bool(self.auto_cover_var.get()),
                                auto_bpm_key=eff_bpm,
                                companion_format=self._companion_key(),
                                auto_lyrics=bool(self.auto_lyrics_var.get()),
                                name_template=self.name_template_var.get().strip(),
                                auto_quarantine=bool(self.auto_quarantine_var.get()),
                                auto_fade=eff_fade,
                                fix_tags=eff_fix_tags,
                                auto_stereo_fix=bool(self.auto_stereo_fix_var.get()),
                                auto_mood_tag=bool(self.auto_mood_tag_var.get()),
                                podcast_polish=eff_pod,
                                auto_dehum=eff_dehum,
                                auto_declip=eff_declip,
                                auto_monobass=eff_mono,
                                analog_warmth=eff_warmth,
                                ultra_smooth=eff_ultra_smooth,
                            )
                        if dest is not None and rule_tag and notes:
                            notes[0] = f"{rule_tag}, {notes[0]}"
                        if dest is None:
                            skip += 1
                            skip_lines.append(f"BỎ QUA: {mp3_path.name}")
                        else:
                            ok += 1
                            created_outputs.append(dest)
                            if dest.is_file() and dest.suffix.lower() != ".rar":
                                if bool(self.export_previews_var.get()):
                                    try:
                                        smart_preview.export_preview_clip(dest)
                                    except Exception:
                                        pass
                                if bool(self.auto_chapters_var.get()):
                                    try:
                                        chaps = smart_autochapter.detect_chapter_boundaries(dest)
                                        if chaps:
                                            smart_autochapter.write_cue_from_chapters(dest, chaps)
                                            smart_autochapter.write_ffmetadata_chapters(chaps, dest.with_suffix(".ffmeta"))
                                    except Exception:
                                        pass
                            sz_mb = dest.stat().st_size / 1048576
                            note_s = notes[0] if notes else ""
                            qa_part = note_s.split(" | ")[-1] if "QA:" in note_s else ""
                            smart_history.get_default_history().record(
                                dest, yt_url=url, mode=clean, qa_badge=qa_part
                            )
                            ok_items.append({
                                "path": dest,
                                "source": mp3_path.name,
                                "output": dest.name,
                                "size_mb": sz_mb,
                                "elapsed": "-",
                                "notes": note_s,
                                "qa": qa_part,
                            })
                            ok_lines.append(f"OK: {mp3_path.name} -> {dest} ({sz_mb:.2f} MB)")
                except InterruptedError:
                    skip += 1
                    skip_lines.append(f"HỦY: {url}")
                except Exception as exc:
                    err.append(f"{url}: {exc}")
                    failed_urls.append(url)
                self.after(0, lambda v=(u_idx + 1) * 100.0: self.bar.configure(value=v))
        finally:
            smart_system.prevent_sleep(False)
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=True)
            if yt_tmp_ctx is not None:
                yt_tmp_ctx.cleanup()

        elapsed = time.monotonic() - t0
        summary = (
            f"{'Đã hủy. ' if self._cancel_event.is_set() else ''}"
            f"Xong trong {elapsed:.1f}s ({total_urls} link): tải {dl_count} MP3, upsample {ok} thành công, {skip} bỏ qua, {len(err)} lỗi."
        )
        if total_urls >= 2 and target_dir.exists():
            rpt = _write_batch_report(target_dir, summary, ok_lines, skip_lines, err)
            smart_report.write_html_batch_report(target_dir, summary, ok_items, skip_lines, err)
            summary += f"\nBáo cáo: {rpt}"
        if len(created_outputs) >= 2 and target_dir.exists():
            smart_report.write_m3u8_playlist(target_dir, created_outputs)
        if bool(self.auto_manifest_var.get()) and ok_items and target_dir.exists():
            smart_manifest.write_batch_manifest(target_dir, ok_items)
        yt_total_mb = sum(float(it.get("size_mb", 0.0) or 0.0) for it in ok_items)
        self._dispatch_post_notifications(summary, ok, skip, len(err), yt_total_mb, elapsed, target_dir)
        detail = summary
        if ok_lines:
            detail += "\n\n" + "\n".join(ok_lines[:6])
        if err:
            detail += "\n\nLỗi:\n" + "\n".join(err[:6])

        if local_summary:
            detail = f"Tệp cục bộ:\n{local_summary}\n\nYouTube:\n{detail}"
        dialog_title = "Kết quả" if local_summary else "Kết quả YouTube"

        def finish_yt() -> None:
            self._running = False
            self.status_var.set(summary)
            self.start_btn.configure(state="normal")
            self.start_modal_btn.configure(state="normal")
            self.pause_btn.configure(text="Tạm dừng", state="disabled")
            self.retry_btn.configure(
                state="normal" if (failed_urls or any(v == "error" for v in self._row_states.values())) else "disabled"
            )
            self.yt_load_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            if not failed_urls and ok > 0:
                self.yt_text.delete("1.0", "end")
            elif failed_urls:
                self.yt_text.delete("1.0", "end")
                self.yt_text.insert("1.0", "\n".join(failed_urls))
            self._update_yt_count()
            self._save_session()
            if elapsed >= 10.0 and not self._cancel_event.is_set():
                smart_system.notify_batch_complete(hwnd=self.winfo_id(), beep=True)
            messagebox.showinfo(dialog_title, detail)
            self._run_post_batch_action(ok, elapsed)

        self.after(0, finish_yt)

    def _worker(
        self,
        indexed_entries: list[tuple[int, tuple[Path, Path | None]]],
        out_dir: Path | None,
        rate: int | None,
        overwrite: bool,
        clean: str,
        normalize: bool,
        fmt: str,
        keep_tree: bool,
        resume: bool,
        export_stems: bool,
        ai_shifts: int,
        ref_path: Path | None,
        package_rar: bool,
        yt_after: tuple[list[str], list[str]] | None = None,
        use_modal: bool | None = None,
    ) -> None:
        ok, skip, total_bytes = 0, 0, 0
        ok_lines: list[str] = []
        ok_items: list[dict[str, Any]] = []
        created_outputs: list[Path] = []
        created_flacs: list[Path] = []
        skip_lines: list[str] = []
        err: list[str] = []
        total = len(indexed_entries)
        batch_start = time.monotonic()
        progress_map: dict[int, float] = {i: 0.0 for i in range(total)}
        prog_lock = threading.Lock()
        last_ui = [0.0]

        batch_modal_url, batch_modal_key, batch_modal_timeout = ("", "", modal_client.DEFAULT_TIMEOUT_SEC)
        use_m = bool(self.modal_enabled_var.get()) if use_modal is None else bool(use_modal)
        if use_m:
            try:
                batch_modal_url, batch_modal_key, batch_modal_timeout = self._resolve_modal_runtime_endpoint(force_modal=True)
                self.after(0, lambda: self.status_var.set("Đang khởi động GPU trên Modal..."))
            except Exception as exc:
                err.append(f"Modal: {exc}")

        def run_one(pos_idx: int, row_idx: int, src: Path, root_dir: Path | None) -> tuple[Path | None, list[str], float]:
            if not self._batch_gate.wait_if_paused(self._cancel_event):
                raise InterruptedError("Đã hủy.")
            smart_throttle.check_memory_pressure(1.5)
            item_t0 = time.monotonic()
            self.after(0, lambda r=row_idx: self._set_row_state(r, "Đang chạy 0%", tag="running"))

            def on_prog(pct: float, speed: str) -> None:
                with prog_lock:
                    progress_map[pos_idx] = pct
                    overall = sum(progress_map.values())
                now = time.monotonic()
                if now - last_ui[0] >= 0.10 or pct >= 99.5:
                    last_ui[0] = now
                    sp = f" ({speed})" if speed else ""
                    frac = overall / (total * 100.0)
                    eta_str = ""
                    if frac >= 0.02:
                        elapsed = now - batch_start
                        eta_sec = elapsed * (1.0 - frac) / frac
                        eta_str = f" | còn {_format_eta(eta_sec)}"
                    msg = f"Đang xử lý [{pos_idx + 1}/{total}] {src.name} — {pct:.0f}%{sp}{eta_str}"

                    def _apply_batch_ui(v: float = overall, r: int = row_idx, p: float = pct, s: str = sp, m: str = msg) -> None:
                        self.bar.configure(value=v)
                        self._set_row_state(r, f"Đang chạy {p:.0f}%{s}", tag="running")
                        self.status_var.set(m)

                    self.after(0, _apply_batch_ui)

            target_out = _resolve_batch_output_dir(src, root_dir, out_dir, keep_tree)
            notes: list[str] = []
            eff_clean, eff_fmt, eff_norm, eff_lufs = clean, fmt, normalize, self._get_target_lufs()
            eff_bpm = bool(self.auto_bpm_key_var.get())
            eff_pod = bool(self.podcast_polish_var.get())
            eff_dehum = bool(self.auto_dehum_var.get())
            eff_declip = bool(self.auto_declip_var.get())
            eff_mono = bool(self.auto_monobass_var.get())
            eff_fade = bool(self.auto_fade_var.get())
            eff_fix_tags = bool(self.fix_tags_var.get())
            eff_warmth = self.analog_warmth_var.get().strip()
            eff_ultra_smooth = bool(self.ultra_smooth_var.get())
            rule_tag = ""
            if bool(self.auto_rules_var.get()):
                ov, rname = smart_rules.resolve_file_overrides(src)
                if ov:
                    eff_clean = str(ov.get("clean", eff_clean))
                    eff_fmt = str(ov.get("output_format", eff_fmt))
                    eff_norm = bool(ov.get("normalize", eff_norm))
                    eff_lufs = float(ov.get("target_lufs", eff_lufs))
                    eff_bpm = bool(ov.get("auto_bpm_key", eff_bpm))
                    eff_pod = bool(ov.get("podcast_polish", eff_pod))
                    eff_dehum = bool(ov.get("auto_dehum", eff_dehum))
                    eff_declip = bool(ov.get("auto_declip", eff_declip))
                    eff_mono = bool(ov.get("auto_monobass", eff_mono))
                    eff_fade = bool(ov.get("auto_fade", eff_fade))
                    eff_fix_tags = bool(ov.get("fix_tags", eff_fix_tags))
                    eff_warmth = str(ov.get("analog_warmth", eff_warmth))
                    eff_ultra_smooth = bool(ov.get("ultra_smooth", eff_ultra_smooth))
                    rule_tag = f"Rule({rname})"
            if batch_modal_url:
                dest = modal_client.offload_upsample(
                    src, target_out, batch_modal_url, batch_modal_key,
                    sample_rate=rate, overwrite=overwrite, clean=eff_clean,
                    normalize=eff_norm, info_out=notes, output_format=eff_fmt,
                    cancel_event=self._cancel_event, progress_cb=on_prog,
                    skip_existing=resume, ai_shifts=ai_shifts, reference=ref_path,
                    package_rar=package_rar, target_lufs=eff_lufs,
                    trim_silence=bool(self.trim_silence_var.get()),
                    run_qa=bool(self.qa_var.get()), auto_fade=eff_fade,
                    fix_tags=eff_fix_tags,
                    auto_stereo_fix=bool(self.auto_stereo_fix_var.get()),
                    auto_mood_tag=bool(self.auto_mood_tag_var.get()),
                    podcast_polish=eff_pod, auto_dehum=eff_dehum,
                    auto_declip=eff_declip, auto_monobass=eff_mono,
                    analog_warmth=eff_warmth, ultra_smooth=eff_ultra_smooth,
                    auto_bpm_key=eff_bpm, timeout=batch_modal_timeout,
                )
            else:
                dest = upsample_with_smart_retry(
                    src, target_out, rate, overwrite, eff_clean, eff_norm, notes, eff_fmt,
                    smart_retry=bool(self.smart_retry_var.get()),
                    cancel_event=self._cancel_event,
                    proc_registry=self._active_procs,
                    proc_lock=self._proc_lock,
                    progress_cb=on_prog,
                    skip_existing=resume,
                    export_stems=export_stems,
                    ai_shifts=ai_shifts,
                    reference=ref_path,
                    package_rar=package_rar,
                    target_lufs=eff_lufs,
                    trim_silence=bool(self.trim_silence_var.get()),
                    run_qa=bool(self.qa_var.get()),
                    smart_organize=bool(self.smart_org_var.get()),
                    auto_cover=bool(self.auto_cover_var.get()),
                    auto_bpm_key=eff_bpm,
                    companion_format=self._companion_key(),
                    auto_lyrics=bool(self.auto_lyrics_var.get()),
                    name_template=self.name_template_var.get().strip(),
                    auto_quarantine=bool(self.auto_quarantine_var.get()),
                    auto_fade=eff_fade,
                    fix_tags=eff_fix_tags,
                    auto_stereo_fix=bool(self.auto_stereo_fix_var.get()),
                    auto_mood_tag=bool(self.auto_mood_tag_var.get()),
                    podcast_polish=eff_pod,
                    auto_dehum=eff_dehum,
                    auto_declip=eff_declip,
                    auto_monobass=eff_mono,
                    analog_warmth=eff_warmth,
                    ultra_smooth=eff_ultra_smooth,
                )
            if dest is not None and rule_tag and notes:
                notes[0] = f"{rule_tag}, {notes[0]}"
            return dest, notes, time.monotonic() - item_t0

        if out_dir is not None:
            smart_system.cleanup_orphan_part_files(out_dir)
        smart_system.prevent_sleep(True)
        safe_workers = (
            min(4, max(1, total))
            if batch_modal_url
            else smart_throttle.recommend_safe_workers(
                clean, smart_system.get_available_ram_gb(), _batch_max_workers(clean)
            )
        )
        try:
            with ThreadPoolExecutor(max_workers=safe_workers) as pool:
                futs = {
                    pool.submit(run_one, pos_i, row_i, p, root): (pos_i, row_i, p)
                    for pos_i, (row_i, (p, root)) in enumerate(indexed_entries)
                }
                for fut in as_completed(futs):
                    pos_idx, row_idx, src = futs[fut]
                    try:
                        dest, notes, item_sec = fut.result()
                        if dest is None:
                            skip += 1
                            skip_lines.append(f"BỎ QUA: {src}")
                            self.after(0, lambda r=row_idx, dt=item_sec: self._set_row_state(r, "Bỏ qua", tag="skip", elapsed=f"{dt:.1f}s"))
                        else:
                            ok += 1
                            created_outputs.append(dest)
                            if dest.is_file() and dest.suffix.lower() != ".rar":
                                if bool(self.export_previews_var.get()):
                                    try:
                                        smart_preview.export_preview_clip(dest)
                                    except Exception:
                                        pass
                                if bool(self.auto_chapters_var.get()):
                                    try:
                                        chaps = smart_autochapter.detect_chapter_boundaries(dest)
                                        if chaps:
                                            smart_autochapter.write_cue_from_chapters(dest, chaps)
                                            smart_autochapter.write_ffmetadata_chapters(chaps, dest.with_suffix(".ffmeta"))
                                    except Exception:
                                        pass
                            if dest.suffix.lower() == ".flac":
                                created_flacs.append(dest)
                            sz = dest.stat().st_size
                            total_bytes += sz
                            self._last_output_dir = dest.parent
                            note_raw = notes[0] if notes else ""
                            note_s = f" | {note_raw}" if note_raw else ""
                            ok_lines.append(f"OK: {src.name} -> {dest} ({sz / 1048576:.2f} MB{note_s})")
                            qa_badge = note_raw.split(" | ")[-1] if ("QA:" in note_raw) else ""
                            qa_part = f" | {qa_badge}" if qa_badge else ""
                            try:
                                src_fp = smart_meta.quick_content_fingerprint(src)
                            except Exception:
                                src_fp = ""
                            smart_history.get_default_history().record(
                                dest, fingerprint=src_fp, mode=clean, qa_badge=qa_badge
                            )
                            if bool(self.archive_src_var.get()) and "QA:FAIL" not in qa_badge:
                                try:
                                    smart_archive.archive_processed_source(src)
                                except Exception:
                                    pass
                            ok_items.append({
                                "path": dest,
                                "source": src.name,
                                "output": dest.name,
                                "size_mb": sz / 1048576,
                                "elapsed": f"{item_sec:.1f}s",
                                "notes": note_raw,
                                "qa": qa_badge,
                            })
                            out_lbl = f"{dest.name} ({sz / 1048576:.1f} MB{qa_part})"
                            self.after(0, lambda r=row_idx, dt=item_sec, ol=out_lbl: self._set_row_state(r, "Xong", tag="done", elapsed=f"{dt:.1f}s", output=ol))
                    except InterruptedError:
                        skip += 1
                        skip_lines.append(f"HỦY: {src}")
                        self.after(0, lambda r=row_idx: self._set_row_state(r, "Đã hủy", tag="skip"))
                    except Exception as exc:
                        err_txt = str(exc)
                        err.append(f"{src.name}: {err_txt}")
                        self.after(0, lambda r=row_idx, em=err_txt[:60]: self._set_row_state(r, f"Lỗi: {em}", tag="error"))
                    with prog_lock:
                        progress_map[pos_idx] = 100.0
                        overall = sum(progress_map.values())
                    self.after(0, lambda v=overall: self.bar.configure(value=v))
        finally:
            smart_system.prevent_sleep(False)

        total_mb = total_bytes / (1024 * 1024)
        total_sec = time.monotonic() - batch_start
        prefix = "Đã hủy. " if self._cancel_event.is_set() else ""
        summary = f"{prefix}Hoàn tất trong {total_sec:.1f}s: {ok} thành công ({total_mb:.1f} MB), {skip} bỏ qua, {len(err)} lỗi."
        if bool(self.album_rg_var.get()) and not normalize and len(created_flacs) >= 2 and not self._cancel_event.is_set():
            _rg_cnt, rg_msg = apply_album_replaygain(created_flacs)
            summary += f"\n{rg_msg}"
        report_dir = out_dir or self._last_output_dir
        if total >= 2 and report_dir is not None and report_dir.exists():
            rpt = _write_batch_report(report_dir, summary, ok_lines, skip_lines, err)
            smart_report.write_html_batch_report(report_dir, summary, ok_items, skip_lines, err)
            summary += f"\nBáo cáo: {rpt}"
        if len(created_outputs) >= 2 and report_dir is not None and report_dir.exists():
            smart_report.write_m3u8_playlist(report_dir, created_outputs)
        if bool(self.auto_manifest_var.get()) and ok_items and report_dir is not None and report_dir.exists():
            smart_manifest.write_batch_manifest(report_dir, ok_items)
        self._dispatch_post_notifications(summary, ok, skip, len(err), total_mb, total_sec, report_dir)
        if yt_after is not None and not self._cancel_event.is_set():
            yt_urls, yt_invalid = yt_after
            target_dir = out_dir.expanduser().resolve() if out_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
            self.after(0, lambda n=len(yt_urls): self.bar.configure(maximum=n * 100, value=0))
            skip_note = f" (bỏ qua {len(yt_invalid)} dòng lỗi)" if yt_invalid else ""
            self.after(
                0,
                lambda m=f"Đang xử lý {len(yt_urls)} link YouTube{skip_note}...": self.status_var.set(m),
            )
            self._youtube_worker(
                yt_urls, yt_invalid, target_dir, rate, overwrite, clean,
                normalize, fmt, resume, export_stems, ai_shifts, ref_path, package_rar,
                local_summary=summary,
                use_modal=use_modal,
            )
            return

        detail = summary if not err else summary + "\n\n" + "\n".join(err[:6])

        def finish() -> None:
            self._running = False
            self.status_var.set(summary)
            self.start_btn.configure(state="normal")
            self.start_modal_btn.configure(state="normal")
            self.pause_btn.configure(text="Tạm dừng", state="disabled")
            self.retry_btn.configure(
                state="normal" if any(v == "error" for v in self._row_states.values()) else "disabled"
            )
            self.yt_load_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            self._save_session()
            if total_sec >= 10.0 and not self._cancel_event.is_set():
                smart_system.notify_batch_complete(hwnd=self.winfo_id(), beep=True)
            messagebox.showinfo("Kết quả", detail)
            self._run_post_batch_action(ok, total_sec)

        self.after(0, finish)


