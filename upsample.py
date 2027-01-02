"""Audio Upsampler & AI Restoration CLI / GUI entrypoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import tempfile
import time

_ROOT_DIR = Path(__file__).resolve().parent
_CORE_DIR = str(_ROOT_DIR / "core")
for _p in (str(_ROOT_DIR), _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audio_metrics import (
    analyze_signal,
    compute_dr14,
    detect_effective_bit_depth,
    format_audio_inspection,
    inspect_audio,
    verify_flac_integrity,
)
from pipeline import (
    CLEAN_DESCRIPTIONS,
    CLEAN_LABEL_TO_KEY,
    CLEAN_PRESETS,
    FORMAT_LABEL_TO_KEY,
    LUFS_PRESETS,
    OUTPUT_FORMATS,
    POST_LIMITER_FILTER,
    QUICK_PRESETS,
    RNNOISE_MODEL_PATH,
    SUPPORTED_EXTENSIONS,
    _batch_max_workers,
    _resolve_batch_output_dir,
    _write_batch_report,
    apply_album_replaygain,
    build_ai_denoise_filter,
    build_auto_filters,
    collect_audio_entries,
    collect_audio_files,
    detect_soxr_support,
    get_ai_runtime_summary,
    upsample_to_flac,
    upsample_with_smart_retry,
)
from ui.app import UpsampleApp

__all__ = [
    "CLEAN_DESCRIPTIONS",
    "CLEAN_LABEL_TO_KEY",
    "CLEAN_PRESETS",
    "FORMAT_LABEL_TO_KEY",
    "LUFS_PRESETS",
    "OUTPUT_FORMATS",
    "POST_LIMITER_FILTER",
    "QUICK_PRESETS",
    "RNNOISE_MODEL_PATH",
    "SUPPORTED_EXTENSIONS",
    "UpsampleApp",
    "analyze_signal",
    "apply_album_replaygain",
    "build_ai_denoise_filter",
    "build_auto_filters",
    "collect_audio_entries",
    "collect_audio_files",
    "compute_dr14",
    "detect_effective_bit_depth",
    "detect_soxr_support",
    "format_audio_inspection",
    "get_ai_runtime_summary",
    "inspect_audio",
    "main",
    "upsample_to_flac",
    "verify_flac_integrity",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upsample, phục chế AI và chuẩn hóa âm thanh gọn nhẹ.")
    parser.add_argument("inputs", nargs="*", type=str, help="Tệp, thư mục nguồn hoặc link YouTube (bỏ trống để mở GUI)")
    parser.add_argument("--youtube", action="append", default=None, help="Link YouTube cần tải audio gốc (kèm ảnh bìa 4K) rồi tự upsample")
    parser.add_argument("--youtube-file", type=Path, help="Tệp .txt chứa danh sách link YouTube (mỗi dòng 1 link)")
    parser.add_argument(
        "--yt-cookies",
        choices=("chrome", "edge", "firefox", "brave"),
        default=None,
        help="Dùng cookies từ trình duyệt khi tải YouTube (giảm lỗi 403 / lấy stream Premium)",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=tuple(OUTPUT_FORMATS.keys()),
        default="flac16",
        help="Định dạng đầu ra (flac16/flac24/alac/wav24/m4a/opus, mặc định: flac16)",
    )
    parser.add_argument("--rate", type=int, default=48000, help="Sample rate đích (mặc định: 48000, 0 = giữ nguyên, -1 = tự động tối ưu)")
    parser.add_argument(
        "--clean",
        choices=tuple(CLEAN_PRESETS.keys()),
        default="off",
        help="Chế độ xử lý (off/transparent/auto/master_ai/stem_hq/stem_roformer/stem_pro/stem_demucs/musical_4stem/restore_pro/ultra_clean/dereverb/ai/deep/ai_novasr/ai_apbwe/ai_apollo/ai_sr/dj/master/music/enhance/hiss/voice/vinyl)",
    )
    parser.add_argument("--normalize", action="store_true", help="Chuẩn hóa âm lượng tuyến tính (mặc định -14 LUFS)")
    parser.add_argument("--target-lufs", type=float, default=-14.0, help="Mức LUFS mục tiêu khi bật --normalize (mặc định: -14.0, 0 = tự động theo thể loại)")
    parser.add_argument("-o", "--output-dir", type=Path, help="Thư mục xuất (mặc định cạnh tệp nguồn)")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè tệp đích nếu đã tồn tại")
    parser.add_argument(
        "--keep-tree",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Giữ cấu trúc thư mục con khi xuất hàng loạt (mặc định: bật)",
    )
    parser.add_argument("--resume", action="store_true", help="Bỏ qua tệp đầu ra đã tồn tại (Resume)")
    parser.add_argument("--export-stems", action="store_true", help="Lưu riêng các lớp AI (chỉ dùng với master_ai/stem_hq/stem_pro/stem_demucs)")
    parser.add_argument(
        "--ai-shifts",
        type=int,
        choices=(1, 2),
        default=1,
        help="Số lượt dịch pha AI (2 = siêu nét, khử vết nối chunk, chậm gấp đôi)",
    )
    parser.add_argument("--report", action="store_true", help="Xuất báo cáo batch_report.txt")
    parser.add_argument("--reference", type=Path, help="Tệp nhạc mẫu chuẩn để khớp phổ EQ & không gian (MatchRef)")
    parser.add_argument(
        "--package-rar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Đóng gói đầu ra thành tệp .rar (<Tên bài> - <Ca sĩ chính>.rar chứa Nhạc + Lyric + Cover, mặc định: bật)",
    )
    parser.add_argument("--inspect", action="store_true", help="Chỉ phân tích thông số kỹ thuật (codec, cutoff, DR14, true peak) rồi thoát")
    parser.add_argument("--trim-silence", action="store_true", help="Tự cắt khoảng lặng thừa đầu/cuối bài (<= 15 phút)")
    parser.add_argument("--sponsorblock", action="store_true", help="Tự bỏ đoạn intro/outro không phải nhạc trên YouTube (SponsorBlock)")
    parser.add_argument("--split-chapters", action="store_true", help="Tự tách video YouTube theo danh sách Chapter thành từng bài riêng")
    parser.add_argument("--qa", action="store_true", help="Kiểm định chất lượng đầu ra sau upsample (True Peak, Clipping, DR14, FLAC MD5)")
    parser.add_argument("--album-replaygain", action="store_true", help="Tính & ghi REPLAYGAIN_ALBUM_GAIN/PEAK cho các FLAC xuất cùng đợt (khi không dùng --normalize)")
    parser.add_argument("--smart-organize", action="store_true", help="Tự lọc rác tên file xuất và tự động xếp vào thư mục con theo tên Nghệ sĩ")
    parser.add_argument("--auto-cover", action="store_true", help="Tự tải ảnh bìa HD từ iTunes nếu tệp nguồn thiếu ảnh bìa")
    parser.add_argument("--split-cue", type=Path, help="Tự tách file ảnh album theo .cue sheet thành từng bài FLAC rồi xử lý")
    parser.add_argument("--split-silence", action="store_true", help="Tự tách file nhạc dài thành từng bài FLAC dựa theo khoảng lặng (>= 2s) trước khi xử lý")
    parser.add_argument("--auto-bpm-key", action="store_true", help="Tự phân tích và ghi thẻ BPM / INITIALKEY (Camelot) vào tệp đầu ra")
    parser.add_argument("--companion-format", choices=("", "m4a", "opus", "mp3"), default="", help="Xuất thêm bản phụ di động (m4a/opus/mp3) vào Portable_<FMT>/")
    parser.add_argument("--archive-originals", action="store_true", help="Tự chuyển tệp nguồn cục bộ sang _originals_done/ sau khi upsample đạt chuẩn")
    parser.add_argument("--save-spectrum-png", action="store_true", help="Tự xuất ảnh phổ Trước/Sau (<tên>_spectrum_qa.png) sau mỗi bài upsample")
    parser.add_argument("--merge-mix", type=Path, help="Gộp tất cả tệp đầu ra thành 1 file Mix mượt kèm .cue tại đường dẫn chỉ định")
    parser.add_argument("--crossfade-sec", type=float, default=3.0, help="Thời lượng chuyển cảnh crossfade (giây) khi dùng --merge-mix (mặc định: 3.0)")
    parser.add_argument("--auto-rules", action="store_true", help="Tự áp dụng luật chọn chế độ AI/LUFS/Format riêng cho từng bài (Podcast, DJ, Vinyl, Classical, MP3)")
    parser.add_argument("--rules-file", type=Path, help="Đường dẫn file JSON luật tùy chỉnh cho --auto-rules")
    parser.add_argument("--auto-lyrics", action="store_true", help="Tự tìm & nhúng thẻ LYRICS từ LRCLIB vào tệp xuất")
    parser.add_argument(
        "--smart-retry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự giải phóng bộ nhớ & hạ cấp sang chế độ nhẹ hơn nếu AI/GPU gặp lỗi (mặc định: bật)",
    )
    parser.add_argument("--auto-quarantine", action="store_true", help="Tự chuyển tệp lỗi QA (QA:FAIL) vào _quarantine/")
    parser.add_argument("--manifest", action="store_true", help="Tự xuất batch_manifest.json, batch_summary.csv và checksums.sha256")
    parser.add_argument("--verify-manifest", type=Path, help="Kiểm tra toàn vẹn SHA-256 từ tệp checksums.sha256 rồi thoát")
    parser.add_argument("--harmonic-sort", action="store_true", help="Tự sắp xếp hàng đợi theo Hòa âm DJ (Camelot/BPM)")
    parser.add_argument(
        "--name-template",
        type=str,
        default="",
        help="Mẫu đặt tên & thư mục xuất (artist_album_track/dj_bpm_key/flat_clean/year_album hoặc {artist}/{album}/{track} - {title})",
    )
    parser.add_argument("--webhook-url", type=str, default="", help="Gửi thông báo JSON Webhook (Discord/Slack) khi hoàn tất batch")
    parser.add_argument("--post-cmd", type=str, default="", help="Chạy lệnh/script cục bộ sau khi hoàn tất batch")
    parser.add_argument("--min-free-ram-gb", type=float, default=1.5, help="Ngưỡng RAM trống tối thiểu (GiB) để tự giải phóng cache AI (mặc định: 1.5)")
    parser.add_argument("--delay-min", type=float, default=0.0, help="Trì hoãn bắt đầu batch sau N phút")
    parser.add_argument("--run-at", type=str, default="", help="Hẹn giờ tự chạy batch theo định dạng HH:MM (24h)")
    parser.add_argument("--loudness-audit", action="store_true", help="Quét và báo cáo EBU R128 (LUFS / True Peak / LRA) + độ đồng đều Album rồi thoát")
    parser.add_argument("--auto-fade", action="store_true", help="Tự thêm micro-fade đầu/cuối bài chống tiếng lách tách (pop/click)")
    parser.add_argument("--fix-tags", action="store_true", help="Tự sửa lỗi font Mojibake & chuẩn hóa Title Case cho thẻ metadata")
    parser.add_argument("--sync-dir", type=Path, help="Đồng bộ thông minh từ thư mục nguồn sang -o (chỉ chạy bài mới hoặc mới sửa)")
    parser.add_argument("--prune-orphans", action="store_true", help="Khi dùng --sync-dir, tự cách ly tệp đích thừa vào _quarantine/")
    parser.add_argument("--auto-chapters", action="store_true", help="Tự tạo tệp .cue & .ffmeta phân chương cho tệp đầu ra")
    parser.add_argument("--export-previews", action="store_true", help="Tự xuất đoạn Highlight preview (_previews/) cho mỗi bài xong")
    parser.add_argument("--preview-sec", type=float, default=30.0, help="Thời lượng đoạn preview Highlight (giây, mặc định: 30)")
    parser.add_argument("--benchmark", action="store_true", help="Đo tốc độ máy (xRT FFmpeg / GPU AI / RAM) và gợi ý cấu hình tối ưu rồi thoát")
    parser.add_argument(
        "--init-watch-profiles",
        type=Path,
        nargs="?",
        const=Path("upsample_watch_profiles.json"),
        help="Tạo tệp mẫu upsample_watch_profiles.json cho theo dõi đa thư mục rồi thoát",
    )
    parser.add_argument("--auto-stereo-fix", action="store_true", help="Tự phát hiện & sửa lỗi DC offset, ngược pha, lệch kênh L/R khi upsample")
    parser.add_argument("--stereo-audit", action="store_true", help="Quét & báo cáo lỗi Stereo (DC offset / ngược pha / lệch kênh / dual-mono) rồi thoát")
    parser.add_argument("--auto-mood-tag", action="store_true", help="Tự phân loại và ghi thẻ GENRE / MOOD vào tệp đầu ra")
    parser.add_argument("--build-playlists", action="store_true", help="Tự tạo các playlist .m3u8 thông minh trong _playlists/")
    parser.add_argument("--clean-library", type=Path, help="Quét tệp tạm / audio 0-byte / rác OS / thư mục rỗng trong thư mục chỉ định")
    parser.add_argument("--apply-clean", action="store_true", help="Thực thi xóa thực sự khi dùng cùng --clean-library")
    parser.add_argument("--backup-config", type=Path, nargs="?", const=Path(""), help="Sao lưu cấu hình/luật/lịch sử ra file .zip rồi thoát")
    parser.add_argument("--restore-config", type=Path, help="Khôi phục cấu hình từ file .zip sao lưu rồi thoát")
    parser.add_argument("--run-jobs", type=Path, help="Chạy hàng loạt tác vụ tự động từ tệp JSON jobs.json")
    parser.add_argument("--init-jobs", type=Path, nargs="?", const=Path("upsample_jobs.json"), help="Tạo tệp mẫu upsample_jobs.json rồi thoát")
    parser.add_argument("--optimize-covers", type=Path, help="Tối ưu cắt vuông 1:1 HD toàn bộ ảnh bìa trong thư mục chỉ định rồi thoát")
    parser.add_argument("--stats", type=Path, nargs="?", const=Path(""), help="Xem thống kê thư viện & lịch sử AI (xuất library_dashboard.html nếu chỉ định thư mục)")
    parser.add_argument("--podcast-polish", action="store_true", help="Tự nén khoảng lặng chết & cân bằng giọng nói Podcast/Audiobook")
    parser.add_argument("--auto-dehum", action="store_true", help="Tự dò và lọc nhiễu điện lưới 50Hz/60Hz (kèm hài bậc 2/3) bằng notch hẹp")
    parser.add_argument("--auto-declip", action="store_true", help="Tự phát hiện và phục hồi đỉnh cắt biên (hard clipping) bằng adeclip")
    parser.add_argument("--hum-audit", action="store_true", help="Quét nhiễu điện 50Hz/60Hz cho các tệp đầu vào rồi thoát")
    parser.add_argument("--grade-quality", action="store_true", help="Chấm điểm chất lượng Master (A+ đến F, 0-100) cho các tệp đầu vào rồi thoát")
    parser.add_argument("--organize-dir", type=Path, help="Tự sắp xếp thư viện nhạc theo mẫu tên (mặc định dry-run)")
    parser.add_argument("--apply-organize", action="store_true", help="Thực thi di chuyển tệp và ghi nhật ký hoàn tác organize_undo.json")
    parser.add_argument("--undo-organize", type=Path, help="Hoàn tác sắp xếp thư viện từ tệp organize_undo.json rồi thoát")
    parser.add_argument("--shift-lrc", type=Path, help="Dịch thời gian cho tệp .lrc hoặc thư mục chứa .lrc rồi thoát")
    parser.add_argument("--lrc-offset-sec", type=float, default=0.0, help="Độ lệch thời gian (giây) cho --shift-lrc")
    parser.add_argument("--auto-profile", type=Path, help="Phân tích thư mục nhạc mẫu và tự tạo Profile cấu hình tối ưu rồi thoát")
    parser.add_argument("--auto-monobass", action="store_true", help="Tự kiểm tra & siết dải trầm <120Hz chống triệt pha khi phát mono/club")
    parser.add_argument(
        "--analog-warmth",
        choices=("", "subtle", "warm", "tape"),
        default="",
        help="Làm ấm analog & dịu dải chói 3-7kHz (subtle/warm/tape)",
    )
    parser.add_argument(
        "--ultra-smooth",
        action="store_true",
        help="Bật chế độ siêu mượt: lọc đa tầng không bơm nền, resampling độ chính xác cực đại (128-tap/33-bit) và limiter mềm",
    )
    parser.add_argument("--modal-url", default="", help="URL endpoint cố định của Modal Serverless GPU (sau khi chạy modal deploy)")
    parser.add_argument("--modal-api-key", default="", help="API Key xác thực (header X-API-Key) cho Modal Serverless GPU")
    parser.add_argument("--use-modal", action="store_true", help="Dùng cấu hình Modal Endpoint URL & API Key đã lưu trong upsample_settings.json")
    parser.add_argument("--modal-timeout", type=float, default=660.0, help="Timeout chờ Modal GPU khởi động & xử lý (giây, mặc định: 660)")
    parser.add_argument("--album-seq", type=Path, help="Kiểm tra số thứ tự track trong thư mục album (thiếu/trùng số) rồi thoát")
    parser.add_argument("--export-gallery", type=Path, help="Xuất trang nghe nhạc HTML5 chế độ tối (gallery.html) cho thư mục chỉ định rồi thoát")
    parser.add_argument("--export-catalog", type=Path, help="Xuất danh mục kho nhạc (catalog.csv, CATALOG.md, catalog.json) rồi thoát")
    parser.add_argument("--find-upgrades", type=Path, help="Quét thư viện tìm các tệp chất lượng thấp cần nâng cấp AI & xuất upgrade_queue.m3u8 rồi thoát")
    parser.add_argument("--package-release", type=Path, help="Đóng gói thư mục album thành bản phát hành .zip sạch kèm SHA-256 rồi thoát")
    parser.add_argument("--list-recipes", action="store_true", help="Liệt kê các kịch bản tự động hóa (Recipes) kèm lệnh CLI mẫu rồi thoát")
    parser.add_argument("--preset", choices=tuple(QUICK_PRESETS.keys()), default=None, help="Áp dụng nhanh 1 Preset chuẩn GUI (smart_auto/yt_single/dj_mixset/mp3_restore/master_studio/album_hifi/apple_alac/podcast_voice)")
    parser.add_argument("--recipe", type=str, default=None, help="Áp dụng nhanh 1 Kịch bản tự động hóa (Recipe) theo tên")
    parser.add_argument("--doctor", action="store_true", help="Chẩn đoán nhanh FFmpeg, yt-dlp, WinRAR, GPU AI, RAM và ổ đĩa rồi thoát")
    parser.add_argument(
        "--schedule-minutes",
        type=float,
        default=0.0,
        help="Lặp tự động theo chu kỳ N phút, lượt đầu chạy ngay và không chạy chồng lượt",
    )
    parser.add_argument("--schedule", action="store_true", help="Lặp tự động mỗi 30 phút")
    parser.add_argument(
        "--schedule-runs",
        type=int,
        default=0,
        help="Số lượt tự động, 0 = chạy liên tục đến khi Ctrl+C",
    )
    parser.add_argument(
        "--schedule-settle-seconds",
        type=float,
        default=3.0,
        help="Số giây file mới phải giữ nguyên kích thước trước khi nối hàng đợi, mặc định 3",
    )
    parser.add_argument(
        "--install-schedule",
        action="store_true",
        help="Đăng ký Windows Task Scheduler chạy một lượt mỗi 30 phút",
    )
    parser.add_argument(
        "--uninstall-schedule",
        action="store_true",
        help="Xóa Windows Task Scheduler đã đăng ký",
    )
    parser.add_argument(
        "--schedule-task-name",
        default="AudioUpsampler-30min",
        help="Tên Windows Task Scheduler (mặc định: AudioUpsampler-30min)",
    )
    parser.add_argument("--_schedule-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gui", action="store_true", help="Mở giao diện đồ họa")
    args = parser.parse_args(argv)

    if args.schedule and args.schedule_minutes <= 0:
        args.schedule_minutes = 30.0

    if args.schedule_runs < 0:
        parser.error("--schedule-runs không được âm")
    if args.schedule_runs and args.schedule_minutes <= 0:
        parser.error("--schedule-runs cần đi cùng --schedule-minutes lớn hơn 0")
    if args.schedule_settle_seconds < 0:
        parser.error("--schedule-settle-seconds không được âm")

    if args.preset or args.recipe:
        raw_argv = list(argv) if argv is not None else sys.argv[1:]

        def _has_flag(*flags: str) -> bool:
            return any(tok == fl or tok.startswith(f"{fl}=") for tok in raw_argv for fl in flags)

        cfg_src: dict[str, object] = {}
        if args.preset:
            cfg_src.update(QUICK_PRESETS[args.preset])
        if args.recipe:
            import smart_recipes

            try:
                rec_payload, _ = smart_recipes.get_recipe_payload(args.recipe)
                # Map GUI recipe labels to CLI keys
                if "format" in rec_payload:
                    rec_payload["format"] = FORMAT_LABEL_TO_KEY.get(str(rec_payload["format"]), "flac16")
                if "clean" in rec_payload:
                    rec_payload["clean"] = CLEAN_LABEL_TO_KEY.get(str(rec_payload["clean"]), "auto")
                if "lufs_target" in rec_payload:
                    rec_payload["lufs"] = rec_payload["lufs_target"]
                cfg_src.update(rec_payload)
            except KeyError as exc:
                parser.exit(1, f"Lỗi: {exc}\n")

        if "format" in cfg_src and not _has_flag("--format"):
            args.output_format = str(cfg_src["format"])
        if "clean" in cfg_src and not _has_flag("--clean"):
            args.clean = str(cfg_src["clean"])
        if "rate" in cfg_src and not _has_flag("--rate"):
            r_lbl = str(cfg_src["rate"])
            if r_lbl == "Tự động (Tối ưu)":
                args.rate = -1
            elif r_lbl == "Giữ nguyên":
                args.rate = 0
            else:
                try:
                    args.rate = int(r_lbl.split()[0])
                except ValueError:
                    pass
        if "normalize" in cfg_src and not _has_flag("--normalize"):
            args.normalize = bool(cfg_src["normalize"])
        if "lufs" in cfg_src and not _has_flag("--target-lufs"):
            args.target_lufs = float(LUFS_PRESETS.get(str(cfg_src["lufs"]), -14.0))
        if "ai_shifts" in cfg_src and not _has_flag("--ai-shifts"):
            args.ai_shifts = 2 if bool(cfg_src["ai_shifts"]) else 1

        bool_map = (
            ("package_rar", "package_rar", ("--package-rar", "--no-package-rar")),
            ("trim_silence", "trim_silence", ("--trim-silence",)),
            ("sponsorblock", "sponsorblock", ("--sponsorblock",)),
            ("split_chapters", "split_chapters", ("--split-chapters",)),
            ("qa", "qa", ("--qa",)),
            ("album_rg", "album_replaygain", ("--album-replaygain",)),
            ("smart_organize", "smart_organize", ("--smart-organize",)),
            ("auto_cover", "auto_cover", ("--auto-cover",)),
            ("auto_bpm_key", "auto_bpm_key", ("--auto-bpm-key",)),
            ("auto_rules", "auto_rules", ("--auto-rules",)),
            ("auto_lyrics", "auto_lyrics", ("--auto-lyrics",)),
            ("smart_retry", "smart_retry", ("--smart-retry", "--no-smart-retry")),
            ("auto_quarantine", "auto_quarantine", ("--auto-quarantine",)),
            ("auto_manifest", "manifest", ("--manifest",)),
            ("auto_fade", "auto_fade", ("--auto-fade",)),
            ("fix_tags", "fix_tags", ("--fix-tags",)),
            ("auto_stereo_fix", "auto_stereo_fix", ("--auto-stereo-fix",)),
            ("auto_mood_tag", "auto_mood_tag", ("--auto-mood-tag",)),
            ("podcast_polish", "podcast_polish", ("--podcast-polish",)),
            ("auto_dehum", "auto_dehum", ("--auto-dehum",)),
            ("auto_declip", "auto_declip", ("--auto-declip",)),
            ("auto_monobass", "auto_monobass", ("--auto-monobass",)),
            ("auto_chapters", "auto_chapters", ("--auto-chapters",)),
            ("export_previews", "export_previews", ("--export-previews",)),
            ("ultra_smooth", "ultra_smooth", ("--ultra-smooth",)),
        )
        for cfg_k, arg_k, flags in bool_map:
            if cfg_k in cfg_src and not _has_flag(*flags):
                setattr(args, arg_k, bool(cfg_src[cfg_k]))
        if "analog_warmth" in cfg_src and not _has_flag("--analog-warmth"):
            args.analog_warmth = str(cfg_src["analog_warmth"])
        if "name_template" in cfg_src and not _has_flag("--name-template"):
            args.name_template = str(cfg_src["name_template"])

    if args.install_schedule or args.uninstall_schedule:
        import smart_schedule
        import yt_download as _schedule_yt

        if args.install_schedule and args.uninstall_schedule:
            parser.error("Chỉ chọn một trong --install-schedule hoặc --uninstall-schedule")
        try:
            if args.uninstall_schedule:
                print(smart_schedule.uninstall_windows_task(args.schedule_task_name))
                launcher = smart_schedule.windows_task_launcher_path(args.schedule_task_name)
                try:
                    launcher.unlink()
                    print(f"Đã xóa launcher: {launcher}")
                except FileNotFoundError:
                    pass
                return 0
            if not args.inputs:
                parser.error("--install-schedule cần ít nhất một tệp hoặc thư mục")
            if any(_schedule_yt.is_youtube_url(item) for item in args.inputs):
                parser.error("--install-schedule chỉ nhận tệp hoặc thư mục cục bộ")
            command = smart_schedule.build_windows_task_command(
                python_exe=sys.executable,
                script_path=_ROOT_DIR / "upsample.py",
                inputs=[Path(item) for item in args.inputs],
                output_dir=args.output_dir,
                clean=args.clean,
                output_format=args.output_format,
                sample_rate=args.rate if args.rate > 0 else 48000,
                normalize=args.normalize,
                target_lufs=args.target_lufs,
                run_qa=True,
            )
            task_command = command
            if len(task_command) > 240:
                launcher = smart_schedule.windows_task_launcher_path(args.schedule_task_name)
                smart_schedule.write_windows_task_launcher(launcher, task_command)
                task_command = f'cmd.exe /d /c "{launcher}"'
                print(f"Launcher: {launcher}")
            print(smart_schedule.install_windows_task(
                task_name=args.schedule_task_name,
                command=task_command,
                interval_minutes=30,
            ))
            print(f"Task: {args.schedule_task_name}")
            print(f"Lệnh: {task_command}")
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Lỗi lịch Windows: {exc}\n")

    if args.schedule_minutes > 0 and not args._schedule_child:
        if not args.inputs and not args.youtube and not args.youtube_file and not args.split_cue:
            parser.error("--schedule-minutes cần ít nhất một tệp, thư mục hoặc nguồn YouTube")
        schedule_argv = list(argv) if argv is not None else sys.argv[1:]
        filtered_argv: list[str] = []
        idx = 0
        while idx < len(schedule_argv):
            token = schedule_argv[idx]
            if token == "--schedule-minutes" and idx + 1 < len(schedule_argv):
                idx += 2
                continue
            if token.startswith("--schedule-minutes="):
                idx += 1
                continue
            if token == "--schedule-runs" and idx + 1 < len(schedule_argv):
                idx += 2
                continue
            if token.startswith("--schedule-runs="):
                idx += 1
                continue
            if token != "--_schedule-child":
                filtered_argv.append(token)
            idx += 1
        filtered_argv.append("--_schedule-child")
        if "--overwrite" not in filtered_argv and not any(tok.startswith("--overwrite=") for tok in filtered_argv):
            filtered_argv.append("--resume")

        import smart_schedule

        watch_paths: list[Path] = []
        import yt_download as _schedule_yt

        for raw_input in args.inputs:
            if _schedule_yt.is_youtube_url(raw_input):
                continue
            candidate = Path(raw_input).expanduser()
            if candidate.is_dir() or (candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS):
                watch_paths.append(candidate)

        def _scan_local_inputs() -> dict[str, tuple[int, int]]:
            if not watch_paths:
                return {}
            try:
                found: dict[str, tuple[int, int]] = {}
                for path, _root in collect_audio_entries(watch_paths):
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    found[str(path.resolve()).casefold()] = (int(stat.st_size), int(stat.st_mtime_ns))
                return found
            except (FileNotFoundError, ValueError, OSError):
                return {}

        known_local_inputs = _scan_local_inputs()
        settling_local_inputs: dict[str, tuple[tuple[int, int], float]] = {}

        def _wait_for_initial_inputs() -> None:
            settle_seconds = float(args.schedule_settle_seconds)
            if not watch_paths or settle_seconds <= 0.0:
                return
            previous = _scan_local_inputs()
            stable_since = time.monotonic()
            while True:
                time.sleep(min(0.5, settle_seconds))
                current = _scan_local_inputs()
                now = time.monotonic()
                if current != previous:
                    previous = current
                    stable_since = now
                if now - stable_since >= settle_seconds:
                    return

        def _has_new_local_input() -> bool:
            current = _scan_local_inputs()
            now = time.monotonic()
            for item, signature in current.items():
                if item in known_local_inputs:
                    settling_local_inputs.pop(item, None)
                    continue
                previous = settling_local_inputs.get(item)
                if previous is None or previous[0] != signature:
                    settling_local_inputs[item] = (signature, now)
                    continue
                if now - previous[1] >= float(args.schedule_settle_seconds):
                    return True
            for item in tuple(settling_local_inputs):
                if item not in current:
                    settling_local_inputs.pop(item, None)
            return False

        def _run_scheduled_batch(run_no: int) -> int:
            nonlocal known_local_inputs
            if run_no == 1:
                _wait_for_initial_inputs()
            known_local_inputs = _scan_local_inputs()
            settling_local_inputs.clear()
            print(f"Lịch nâng cấp: bắt đầu lượt #{run_no}...")
            try:
                return int(main(filtered_argv) or 0)
            except SystemExit as exc:
                return int(exc.code or 0) if isinstance(exc.code, int) else 1

        try:
            return smart_schedule.run_chained_schedule(
                _run_scheduled_batch,
                interval_minutes=args.schedule_minutes,
                max_runs=args.schedule_runs,
                status_cb=print,
                wake_cb=_has_new_local_input if watch_paths else None,
                poll_seconds=1.0,
            )
        except KeyboardInterrupt:
            print("Đã dừng lịch nâng cấp.")
            return 130

    if args.doctor:
        import smart_doctor

        diag = smart_doctor.run_system_diagnostics(args.output_dir)
        print(diag["report"])
        return 0 if diag["ok"] else 1

    if args.verify_manifest:
        import smart_manifest

        res = smart_manifest.verify_sha256_manifest(args.verify_manifest)
        print(
            f"SHA-256 Verify: total={res['total']}, matched={len(res['matched'])}, "
            f"mismatched={len(res['mismatched'])}, missing={len(res['missing'])}"
        )
        for bad in res["mismatched"]:
            print(f"MISMATCH: {bad}")
        for miss in res["missing"]:
            print(f"MISSING: {miss}")
        return 0 if res["ok"] else 1

    if args.benchmark:
        import smart_bench

        b = smart_bench.run_local_benchmark()
        print(b["report"])
        return 0

    if args.init_watch_profiles is not None:
        import smart_watch_profiles

        saved_p = smart_watch_profiles.save_watch_profiles(
            smart_watch_profiles.STARTER_WATCH_PROFILES, args.init_watch_profiles
        )
        print(f"Đã tạo tệp cấu hình theo dõi đa thư mục: {saved_p}")
        return 0

    if args.clean_library is not None:
        import smart_cleaner

        scan_res = smart_cleaner.scan_library_junk(args.clean_library)
        print(scan_res["summary"])
        act = smart_cleaner.clean_library_junk(scan_res, dry_run=(not args.apply_clean))
        mode_lbl = "Đã xóa" if args.apply_clean else "Dry-run (thêm --apply-clean để xóa)"
        print(f"{mode_lbl}: {act['files_removed']} tệp, {act['dirs_removed']} thư mục rỗng.")
        return 0

    if args.backup_config is not None:
        import smart_backup

        dest_z = args.backup_config if str(args.backup_config).strip() else None
        zp, inc = smart_backup.export_config_backup(_ROOT_DIR, dest_z)
        print(f"Đã sao lưu {len(inc)} tệp cấu hình vào: {zp}")
        return 0

    if args.restore_config is not None:
        import smart_backup

        restored = smart_backup.restore_config_backup(args.restore_config, _ROOT_DIR)
        print(f"Đã khôi phục {len(restored)} tệp cấu hình: {', '.join(restored)}")
        return 0

    if args.init_jobs is not None:
        import smart_jobs

        jp = smart_jobs.save_job_manifest(smart_jobs.STARTER_JOB_SPEC, args.init_jobs)
        print(f"Đã tạo tệp mẫu jobs: {jp}")
        return 0

    if args.run_jobs is not None:
        import smart_jobs

        jobs = smart_jobs.load_job_manifest(args.run_jobs)
        jres = smart_jobs.execute_job_manifest(jobs)
        print(
            f"Hoàn tất Jobs: {jres['ok_jobs']}/{jres['total_jobs']} thành công, "
            f"{jres['skipped_jobs']} bỏ qua, {jres['failed_jobs']} lỗi."
        )
        return 1 if jres["failed_jobs"] else 0

    if args.optimize_covers is not None:
        import smart_cover_opt

        outs = smart_cover_opt.batch_optimize_covers(args.optimize_covers)
        print(f"Đã tối ưu 1:1 cho {len(outs)} ảnh bìa.")
        return 0

    if args.stats is not None:
        import smart_stats

        target_lib = args.stats if str(args.stats).strip() else args.output_dir
        st = smart_stats.collect_library_stats(target_lib)
        print(smart_stats.format_stats_text(st))
        if target_lib is not None and Path(target_lib).expanduser().is_dir():
            dash = smart_stats.write_stats_html_dashboard(st, Path(target_lib).expanduser().resolve() / "library_dashboard.html")
            print(f"Dashboard: {dash}")
        return 0

    if args.organize_dir is not None:
        import smart_organizer

        org_src = args.organize_dir.expanduser().resolve()
        org_dst = args.output_dir.expanduser().resolve() if args.output_dir else org_src
        plan = smart_organizer.plan_library_organization(
            org_src, org_dst, template=(args.name_template or "artist_album_track")
        )
        journal = org_dst / "organize_undo.json"
        res = smart_organizer.apply_library_organization(
            plan, dry_run=(not args.apply_organize), journal_path=journal
        )
        print(f"Sắp xếp thư viện: {res['planned']} kế hoạch, đã di chuyển {res['moved']} tệp.")
        if res["journal"]:
            print(f"Journal hoàn tác: {res['journal']}")
        return 0

    if args.undo_organize is not None:
        import smart_organizer

        u_res = smart_organizer.undo_library_organization(args.undo_organize)
        print(f"Hoàn tác sắp xếp: đã khôi phục {u_res['restored']} tệp, bỏ qua {u_res['skipped']}.")
        return 0

    if args.shift_lrc is not None:
        import smart_lrc_sync

        lrc_t = args.shift_lrc.expanduser().resolve()
        if lrc_t.is_dir():
            mods = smart_lrc_sync.batch_shift_lrc_folder(lrc_t, args.lrc_offset_sec)
            print(f"Đã dịch {args.lrc_offset_sec:+.2f}s cho {len(mods)} tệp .lrc.")
        elif lrc_t.is_file():
            shifted = smart_lrc_sync.shift_lrc_timestamps(
                lrc_t.read_text(encoding="utf-8", errors="replace"), args.lrc_offset_sec
            )
            lrc_t.write_text(shifted, encoding="utf-8")
            print(f"Đã dịch {args.lrc_offset_sec:+.2f}s cho {lrc_t.name}.")
        else:
            parser.exit(1, f"Không tìm thấy: {lrc_t}\n")
        return 0

    if args.auto_profile is not None:
        import json
        import smart_profiles

        prof, reason = smart_profiles.synthesize_profile_from_folder(args.auto_profile)
        print(reason)
        print(json.dumps(prof, ensure_ascii=False, indent=2))
        return 0

    if args.album_seq is not None:
        import smart_album_seq

        seq = smart_album_seq.inspect_album_sequence(args.album_seq)
        print(seq["summary"])
        return 0

    if args.export_gallery is not None:
        import smart_gallery

        g_p, g_cnt = smart_gallery.build_audio_gallery_html(args.export_gallery)
        print(f"Đã xuất Web Gallery ({g_cnt} bài): {g_p}")
        return 0

    if args.export_catalog is not None:
        import smart_catalog

        cat_items = smart_catalog.scan_music_catalog(args.export_catalog)
        cat_out = args.output_dir or args.export_catalog
        cat_files = smart_catalog.export_music_catalog(cat_items, cat_out)
        print(f"Đã xuất danh mục {len(cat_items)} bài: {', '.join(str(v.name) for v in cat_files.values())}")
        return 0

    if args.find_upgrades is not None:
        import smart_upgrade_finder

        up_res = smart_upgrade_finder.scan_upgrade_candidates(args.find_upgrades)
        print(up_res["summary"])
        if up_res["all_candidates"]:
            pl_out = (args.output_dir or args.find_upgrades) / "upgrade_queue.m3u8"
            smart_upgrade_finder.write_upgrade_playlist(up_res["all_candidates"], pl_out)
            print(f"Playlist nâng cấp: {pl_out}")
        return 0

    if args.package_release is not None:
        import smart_deliver

        rel = smart_deliver.build_release_package(args.package_release)
        print(f"Đã đóng gói Release: {rel['zip_path']} ({rel['file_count']} tệp, {rel['size_mb']:.2f} MB)")
        return 0

    if args.list_recipes:
        import smart_recipes

        for rk, rcfg in smart_recipes.AUTOMATION_RECIPES.items():
            cli_s = smart_recipes.build_cli_command_from_settings(rcfg["settings"], ["<input>"])
            print(f"[{rk}] {rcfg['title']}: {rcfg['desc']}")
            print(f"  {cli_s}\n")
        return 0

    if args.gui or (not args.inputs and not args.youtube and not args.youtube_file and not args.split_cue and not args.sync_dir):
        UpsampleApp().mainloop()
        return 0

    import yt_download

    yt_urls: list[str] = []
    if args.youtube:
        parsed_yt, _ = yt_download.parse_youtube_urls("\n".join(args.youtube))
        yt_urls.extend(parsed_yt)
    if args.youtube_file:
        try:
            file_yt, _ = yt_download.load_youtube_urls_from_file(args.youtube_file.expanduser().resolve())
            yt_urls.extend(file_yt)
        except OSError as exc:
            parser.exit(1, f"Lỗi đọc tệp YouTube: {exc}\n")

    local_inputs: list[Path] = []
    import smart_playlist_in
    import smart_unpack

    for raw_in in args.inputs:
        if yt_download.is_youtube_url(raw_in):
            yt_urls.append(raw_in)
        else:
            p_in = Path(raw_in)
            if p_in.is_file() and p_in.suffix.lower() in smart_playlist_in.PLAYLIST_EXTENSIONS:
                local_inputs.extend(smart_playlist_in.parse_playlist_file(p_in))
            elif p_in.is_file() and p_in.suffix.lower() in smart_unpack.ARCHIVE_EXTENSIONS:
                unpacked = smart_unpack.unpack_audio_archive(p_in, audio_exts=SUPPORTED_EXTENSIONS)
                for item_p in unpacked:
                    if item_p.suffix.lower() == ".cue":
                        import smart_cue

                        cue_out = p_in.parent / f"{item_p.stem}_tracks"
                        local_inputs.extend(smart_cue.split_cue_tracks(item_p, cue_out))
                    else:
                        local_inputs.append(item_p)
            else:
                local_inputs.append(p_in)
    yt_urls = list(dict.fromkeys(yt_urls))

    entries: list[tuple[Path, Path | None]] = []
    if args.split_cue:
        import smart_cue

        cue_p = args.split_cue.expanduser().resolve()
        cue_out = (args.output_dir.expanduser().resolve() if args.output_dir else cue_p.parent) / f"{cue_p.stem}_tracks"
        split_tracks = smart_cue.split_cue_tracks(cue_p, cue_out)
        for tr_p in split_tracks:
            entries.append((tr_p, None))
    if local_inputs:
        try:
            raw_entries = collect_audio_entries(local_inputs)
            if args.split_silence:
                import smart_split

                for src_p, root_dir in raw_entries:
                    split_out = src_p.parent / f"{src_p.stem}_split"
                    parts = smart_split.split_audio_by_silence(src_p, split_out)
                    if parts:
                        for pt in parts:
                            entries.append((pt, None))
                    else:
                        entries.append((src_p, root_dir))
            else:
                entries.extend(raw_entries)
        except (FileNotFoundError, ValueError, OSError) as exc:
            parser.exit(1, f"Lỗi: {exc}\n")

    if args.sync_dir:
        import smart_sync

        sync_src = args.sync_dir.expanduser().resolve()
        sync_target = (args.output_dir.expanduser().resolve() if args.output_dir else (sync_src / "_synced_out"))
        sync_res = smart_sync.scan_library_sync(sync_src, sync_target, source_exts=SUPPORTED_EXTENSIONS)
        print(sync_res["summary"])
        for sp in sync_res["new_sources"] + sync_res["updated_sources"]:
            entries.append((sp, sync_src))
        if args.prune_orphans and sync_res["orphaned_outputs"]:
            pruned = smart_sync.prune_orphaned_outputs(
                sync_res["orphaned_outputs"], dry_run=False, quarantine_root=sync_target
            )
            print(f"Đã cách ly {len(pruned)} tệp đích thừa vào _quarantine/.")
        if not entries and not yt_urls:
            print("Thư viện đã đồng bộ 100%.")
            return 0

    if args.inspect:
        for src_p, _ in entries:
            print(format_audio_inspection(src_p))
            print("-" * 50)
        return 0

    if args.loudness_audit:
        import smart_loudness

        plan = smart_loudness.compute_album_gain_plan(
            [p for p, _ in entries],
            target_lufs=args.target_lufs if args.target_lufs != 0.0 else -14.0,
        )
        print(smart_loudness.format_loudness_report(plan))
        return 0

    if args.stereo_audit:
        import smart_stereo

        st_items = [smart_stereo.analyze_stereo_health(p) for p, _ in entries]
        print(smart_stereo.format_stereo_report(st_items))
        return 0

    if args.hum_audit:
        import smart_hum

        for p, _ in entries:
            hi = smart_hum.detect_mains_hum(p)
            lbl = f"NHIỄU {hi['hum_hz']}Hz (+{hi['prominence_db']:.1f} dB)" if hi["has_hum"] else "Sạch"
            print(f"- {p.name}: {lbl}")
        return 0

    if args.grade_quality:
        import smart_grader

        _items, rep = smart_grader.grade_batch_report([p for p, _ in entries])
        print(rep)
        return 0

    ok, skip, err = 0, 0, 0
    ok_lines: list[str] = []
    ok_items: list[dict[str, object]] = []
    created_outputs: list[Path] = []
    skip_lines: list[str] = []
    err_lines: list[str] = []

    yt_entries: dict[Path, str] = {}
    yt_tmp_ctx = tempfile.TemporaryDirectory(prefix="yt_dl_") if (yt_urls and args.package_rar) else None
    yt_out_dir = args.output_dir.expanduser().resolve() if args.output_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
    yt_dl_dir = Path(yt_tmp_ctx.name) if yt_tmp_ctx is not None else yt_out_dir

    import smart_history
    import smart_meta
    import smart_report
    import smart_system

    if args.output_dir is not None:
        smart_system.cleanup_orphan_part_files(args.output_dir.expanduser().resolve())
    smart_system.prevent_sleep(True)
    try:
        if yt_urls:
            for idx, url in enumerate(yt_urls, 1):
                if args.resume and not args.overwrite:
                    prev = smart_history.get_default_history().is_yt_done(url)
                    if prev is not None:
                        skip += 1
                        skip_lines.append(f"BỎ QUA (Lịch sử): {url} -> {prev.get('output', '')}")
                        print(f"BỎ QUA [{idx}/{len(yt_urls)}] (đã có trong lịch sử): {url}")
                        continue
                try:
                    dl_paths = yt_download.download_youtube_mp3(
                        url,
                        yt_dl_dir,
                        sponsorblock=args.sponsorblock,
                        cookies_from_browser=args.yt_cookies,
                        split_chapters=args.split_chapters,
                    )
                    for dl_audio in dl_paths:
                        print(f"ĐÃ TẢI [{idx}/{len(yt_urls)}] [{dl_audio.name}] -> {dl_audio}")
                        entries.append((dl_audio, None))
                        yt_entries[dl_audio] = url
                except Exception as exc:
                    err += 1
                    err_lines.append(f"{url}: {exc}")
                    print(f"LỖI TẢI [{idx}/{len(yt_urls)}] [{url}]: {exc}", file=sys.stderr)

        if not entries and not err and not skip:
            parser.exit(1, "Lỗi: Không tìm thấy tệp âm thanh hợp lệ.\n")
        import smart_harmonic
        import smart_rules
        import smart_schedule
        import smart_throttle

        if args.delay_min > 0 or (args.run_at or "").strip():
            delay_sec = smart_schedule.compute_delay_seconds(
                delay_minutes=args.delay_min,
                run_at_hhmm=args.run_at,
            )
            if delay_sec > 0:
                print(f"Hẹn giờ: chờ {smart_schedule.format_countdown(delay_sec)} trước khi bắt đầu...")
                smart_schedule.wait_until_ready(delay_sec)

        if args.harmonic_sort and len(entries) >= 2:
            entry_map = {p: root for p, root in entries}
            ordered_paths, harm_msg = smart_harmonic.reorder_paths_harmonically([p for p, _ in entries])
            entries = [(p, entry_map.get(p)) for p in ordered_paths]
            print(harm_msg)

        active_rules = smart_rules.load_rules(args.rules_file) if args.auto_rules else None
        modal_url, modal_key, modal_timeout = ("", "", max(600.0, float(args.modal_timeout)))
        if args.modal_url or args.use_modal:
            import modal_client

            saved_modal = modal_client.load_saved_modal_config()
            modal_url = modal_client.normalize_endpoint_url(args.modal_url or str(saved_modal.get("modal_url") or ""))
            modal_key = (args.modal_api_key or str(saved_modal.get("modal_api_key") or "")).strip()
            modal_timeout = max(600.0, float(args.modal_timeout or saved_modal.get("modal_timeout") or 660.0))
            if modal_url:
                print(f"Modal Serverless GPU Offload: {modal_url} (timeout={modal_timeout:.0f}s)")
        safe_workers = (
            1
            if modal_url or args._schedule_child
            else smart_throttle.recommend_safe_workers(
                args.clean,
                smart_system.get_available_ram_gb(),
                _batch_max_workers(args.clean),
            )
        )

        with ThreadPoolExecutor(max_workers=safe_workers) as pool:
            def run_one(p: Path, root_dir: Path | None) -> tuple[Path | None, list[str]]:
                notes: list[str] = []
                smart_throttle.check_memory_pressure(args.min_free_ram_gb)
                target_out = yt_out_dir if p in yt_entries else _resolve_batch_output_dir(p, root_dir, args.output_dir, args.keep_tree)
                eff_clean, eff_fmt, eff_norm, eff_lufs = args.clean, args.output_format, args.normalize, args.target_lufs
                eff_bpm = args.auto_bpm_key
                eff_pod = args.podcast_polish
                eff_dehum = args.auto_dehum
                eff_declip = args.auto_declip
                eff_mono = args.auto_monobass
                eff_fade = args.auto_fade
                eff_fix_tags = args.fix_tags
                eff_warmth = args.analog_warmth
                rule_tag = ""
                if args.auto_rules:
                    ov, rname = smart_rules.resolve_file_overrides(p, rules=active_rules)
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
                        rule_tag = f"Rule({rname})"
                if modal_url:
                    import modal_client

                    dest = modal_client.offload_upsample(
                        p,
                        target_out,
                        modal_url,
                        modal_key,
                        sample_rate=args.rate,
                        overwrite=args.overwrite,
                        clean=eff_clean,
                        normalize=eff_norm,
                        info_out=notes,
                        output_format=eff_fmt,
                        skip_existing=args.resume,
                        ai_shifts=args.ai_shifts,
                        reference=args.reference,
                        package_rar=args.package_rar,
                        target_lufs=eff_lufs,
                        trim_silence=args.trim_silence,
                        run_qa=args.qa,
                        auto_fade=eff_fade,
                        fix_tags=eff_fix_tags,
                        auto_stereo_fix=args.auto_stereo_fix,
                        auto_mood_tag=args.auto_mood_tag,
                        podcast_polish=eff_pod,
                        auto_dehum=eff_dehum,
                        auto_declip=eff_declip,
                        auto_monobass=eff_mono,
                        analog_warmth=eff_warmth,
                        ultra_smooth=bool(args.ultra_smooth),
                        auto_bpm_key=eff_bpm,
                        timeout=modal_timeout,
                    )
                else:
                    dest = upsample_with_smart_retry(
                        p,
                        target_out,
                        args.rate,
                        args.overwrite,
                        eff_clean,
                        eff_norm,
                        notes,
                        eff_fmt,
                        smart_retry=args.smart_retry,
                        skip_existing=args.resume,
                        export_stems=args.export_stems,
                        ai_shifts=args.ai_shifts,
                        reference=args.reference,
                        package_rar=args.package_rar,
                        target_lufs=eff_lufs,
                        trim_silence=args.trim_silence,
                        run_qa=args.qa,
                        smart_organize=args.smart_organize,
                        auto_cover=args.auto_cover,
                        auto_bpm_key=eff_bpm,
                        companion_format=args.companion_format,
                        auto_lyrics=args.auto_lyrics,
                        name_template=args.name_template,
                        auto_quarantine=args.auto_quarantine,
                        auto_fade=eff_fade,
                        fix_tags=eff_fix_tags,
                        auto_stereo_fix=args.auto_stereo_fix,
                        auto_mood_tag=args.auto_mood_tag,
                        podcast_polish=eff_pod,
                        auto_dehum=eff_dehum,
                        auto_declip=eff_declip,
                        auto_monobass=eff_mono,
                        analog_warmth=eff_warmth,
                        ultra_smooth=bool(args.ultra_smooth),
                    )
                if dest is not None and rule_tag and notes:
                    notes[0] = f"{rule_tag}, {notes[0]}"
                return dest, notes

            futs = {pool.submit(run_one, p, root): p for p, root in entries}
            for fut in as_completed(futs):
                src = futs[fut]
                try:
                    dest, notes = fut.result()
                    if dest is None:
                        skip += 1
                        skip_lines.append(f"BỎ QUA: {src}")
                        print(f"BỎ QUA [{src.name}]: đã tồn tại hoặc không cần xử lý")
                    else:
                        ok += 1
                        created_outputs.append(dest)
                        size_mb = dest.stat().st_size / (1024 * 1024)
                        note_raw = notes[0] if notes else ""
                        suffix = f" | {note_raw}" if note_raw else ""
                        qa_badge = note_raw.split(" | ")[-1] if ("QA:" in note_raw) else ""
                        yt_u = yt_entries.get(src, "")
                        try:
                            src_fp = "" if yt_u else smart_meta.quick_content_fingerprint(src)
                        except Exception:
                            src_fp = ""
                        smart_history.get_default_history().record(
                            dest, yt_url=yt_u, fingerprint=src_fp, mode=args.clean, qa_badge=qa_badge
                        )
                        if args.save_spectrum_png and dest.is_file():
                            try:
                                import smart_specsheet

                                smart_specsheet.render_before_after_spectrum_png(
                                    src, dest, dest.with_name(f"{dest.stem}_spectrum_qa.png")
                                )
                            except Exception:
                                pass
                        if args.archive_originals and not yt_u and "QA:FAIL" not in qa_badge:
                            try:
                                import smart_archive

                                smart_archive.archive_processed_source(src)
                            except Exception:
                                pass
                        if args.export_previews and dest.is_file() and dest.suffix.lower() != ".rar":
                            try:
                                import smart_preview

                                smart_preview.export_preview_clip(dest, clip_sec=args.preview_sec)
                            except Exception:
                                pass
                        if args.auto_chapters and dest.is_file() and dest.suffix.lower() != ".rar":
                            try:
                                import smart_autochapter

                                chaps = smart_autochapter.detect_chapter_boundaries(dest)
                                if chaps:
                                    smart_autochapter.write_cue_from_chapters(dest, chaps)
                                    smart_autochapter.write_ffmetadata_chapters(chaps, dest.with_suffix(".ffmeta"))
                            except Exception:
                                pass
                        ok_items.append({
                            "path": dest,
                            "source": src.name,
                            "output": dest.name,
                            "size_mb": size_mb,
                            "elapsed": "-",
                            "notes": note_raw,
                            "qa": qa_badge,
                        })
                        ok_lines.append(f"OK: {src.name} -> {dest} ({size_mb:.2f} MB{suffix})")
                        print(f"OK [{src.name}] -> {dest} ({size_mb:.2f} MB{suffix})")
                except Exception as exc:
                    err += 1
                    err_lines.append(f"{src}: {exc}")
                    print(f"LỖI [{src}]: {exc}", file=sys.stderr)
    finally:
        smart_system.prevent_sleep(False)
        if yt_tmp_ctx is not None:
            yt_tmp_ctx.cleanup()

    created_flacs = [
        Path(line.split(" -> ", 1)[1].split(" (", 1)[0])
        for line in ok_lines
        if " -> " in line and ".flac (" in line
    ]
    if args.album_replaygain and not args.normalize and len(created_flacs) >= 2:
        _rg_cnt, rg_msg = apply_album_replaygain(created_flacs)
        print(rg_msg)

    summary = f"Hoàn tất: {ok} thành công, {skip} bỏ qua, {err} lỗi."
    print(summary)
    if args.output_dir is not None:
        rpt_dir = args.output_dir.expanduser().resolve()
        if args.report or len(entries) >= 2:
            rpt = _write_batch_report(rpt_dir, summary, ok_lines, skip_lines, err_lines)
            smart_report.write_html_batch_report(rpt_dir, summary, ok_items, skip_lines, err_lines)
            print(f"Báo cáo: {rpt}")
        if ok_items and (args.manifest or len(ok_items) >= 2):
            import smart_manifest

            mf = smart_manifest.write_batch_manifest(rpt_dir, ok_items)
            if args.manifest:
                print(f"Manifest: {mf['json']} | SHA-256: {mf['sha256']}")
        if len(created_outputs) >= 2:
            smart_report.write_m3u8_playlist(rpt_dir, created_outputs)
        if args.build_playlists and rpt_dir.exists():
            import smart_playlists

            pls = smart_playlists.scan_and_build_playlists(rpt_dir)
            print(f"Smart Playlists: đã tạo {len(pls)} playlist trong {rpt_dir / '_playlists'}")
    if args.merge_mix and len(created_outputs) >= 2:
        import smart_mix

        mix_p, cue_p = smart_mix.build_crossfade_mix(
            created_outputs, args.merge_mix, crossfade_sec=args.crossfade_sec
        )
        print(f"Đã gộp Mix: {mix_p} (+ {cue_p.name})")
    if args.webhook_url or args.post_cmd:
        import smart_notify

        total_mb = sum(float(it.get("size_mb", 0.0) or 0.0) for it in ok_items)
        if args.webhook_url:
            payload = smart_notify.build_batch_payload(
                summary,
                ok=ok,
                skip=skip,
                err=err,
                total_mb=total_mb,
                elapsed_sec=0.0,
                output_dir=str(args.output_dir or ""),
            )
            wh_ok, wh_msg = smart_notify.send_webhook_notification(args.webhook_url, payload)
            print(f"Webhook: {'OK' if wh_ok else 'LỖI'} ({wh_msg})")
        if args.post_cmd:
            cmd_ok, cmd_msg = smart_notify.run_post_hook_command(
                args.post_cmd,
                env_extra={
                    "UPSAMPLE_OK": str(ok),
                    "UPSAMPLE_SKIP": str(skip),
                    "UPSAMPLE_ERR": str(err),
                    "UPSAMPLE_OUT_DIR": str(args.output_dir or ""),
                    "UPSAMPLE_SUMMARY": summary,
                },
            )
            print(f"Post-Cmd: {'OK' if cmd_ok else 'LỖI'} ({cmd_msg})")
    return 1 if err else 0


if __name__ == "__main__":
    raise SystemExit(main())
