"""Library analytics & self-contained dark-mode HTML5 dashboard generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
import time
from typing import Any

import smart_history

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_playlists"})


def collect_library_stats(
    output_dir: Path | None = None,
    *,
    history_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate SmartHistory metrics and optional output_dir file/format/artist statistics."""
    h_path = Path(history_path).expanduser().resolve() if history_path is not None else smart_history.DEFAULT_HISTORY_PATH
    yt_cnt = 0
    fp_cnt = 0
    qa_counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "OTHER": 0}
    mode_counts: dict[str, int] = {}

    if h_path.is_file():
        try:
            raw = json.loads(h_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                yt_map = raw.get("yt") if isinstance(raw.get("yt"), dict) else {}
                fp_map = raw.get("fp") if isinstance(raw.get("fp"), dict) else {}
                yt_cnt = len(yt_map)
                fp_cnt = len(fp_map)
                for bucket in (yt_map, fp_map):
                    for rec in bucket.values():
                        if not isinstance(rec, dict):
                            continue
                        mode = str(rec.get("mode") or "unknown")
                        mode_counts[mode] = mode_counts.get(mode, 0) + 1
                        qa = str(rec.get("qa") or "").upper()
                        if "FAIL" in qa:
                            qa_counts["FAIL"] += 1
                        elif "WARN" in qa:
                            qa_counts["WARN"] += 1
                        elif "PASS" in qa:
                            qa_counts["PASS"] += 1
                        else:
                            qa_counts["OTHER"] += 1
        except Exception:
            pass

    total_files = 0
    total_bytes = 0
    ext_counts: dict[str, int] = {}
    folder_counts: dict[str, int] = {}

    if output_dir is not None:
        root = Path(output_dir).expanduser().resolve()
        if root.is_dir():
            for p in root.rglob("*"):
                if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
                    continue
                rel_parts = p.relative_to(root).parts[:-1]
                if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
                    continue
                total_files += 1
                try:
                    total_bytes += p.stat().st_size
                except OSError:
                    pass
                ext = p.suffix.lower()
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
                parent_lbl = rel_parts[0] if rel_parts else "(Thư mục gốc)"
                folder_counts[parent_lbl] = folder_counts.get(parent_lbl, 0) + 1

    top_modes = sorted(mode_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    top_exts = sorted(ext_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_folders = sorted(folder_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    return {
        "history_total": yt_cnt + fp_cnt,
        "history_yt": yt_cnt,
        "history_fp": fp_cnt,
        "qa_counts": qa_counts,
        "top_modes": top_modes,
        "total_files": total_files,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "ext_counts": top_exts,
        "top_folders": top_folders,
    }


def format_stats_text(stats: dict[str, Any]) -> str:
    """Format library and AI history statistics as concise Vietnamese text."""
    qa = stats.get("qa_counts") or {}
    lines = [
        "Thống kê thư viện & Lịch sử AI:",
        f"- Lịch sử đã xử lý: {stats['history_total']} mục (Local: {stats['history_fp']}, YouTube: {stats['history_yt']})",
        f"- QA History: PASS={qa.get('PASS', 0)}, WARN={qa.get('WARN', 0)}, FAIL={qa.get('FAIL', 0)}",
        f"- Thư viện đầu ra: {stats['total_files']} tệp ({stats['total_mb']:.2f} MB)",
    ]
    if stats.get("ext_counts"):
        ext_s = ", ".join(f"{e}: {c}" for e, c in stats["ext_counts"])
        lines.append(f"- Định dạng: {ext_s}")
    if stats.get("top_modes"):
        mode_s = ", ".join(f"{m}: {c}" for m, c in stats["top_modes"][:5])
        lines.append(f"- Chế độ AI hay dùng: {mode_s}")
    return "\n".join(lines)


def write_stats_html_dashboard(stats: dict[str, Any], out_html: Path) -> Path:
    """Write a self-contained dark-mode HTML5 analytics dashboard."""
    target = Path(out_html).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    qa = stats.get("qa_counts") or {}

    def _bars_html(items: list[tuple[str, int]], empty_lbl: str) -> str:
        if not items:
            return f'<div class="empty">{html.escape(empty_lbl)}</div>'
        mx = max(c for _, c in items) or 1
        rows = []
        for k, v in items:
            pct = max(4, int(round((v / mx) * 100)))
            rows.append(
                f'<div class="bar-row"><span class="lbl">{html.escape(str(k))}</span>'
                f'<div class="track"><div class="fill" style="width:{pct}%"></div></div>'
                f'<span class="cnt">{v}</span></div>'
            )
        return "\n".join(rows)

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Audio Upsampler — Library Dashboard</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .kpi .t {{ font-size: 12px; color: #94a3b8; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }}
  .card h2 {{ font-size: 15px; margin: 0 0 12px 0; color: #f8fafc; }}
  .bar-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; font-size: 13px; }}
  .bar-row .lbl {{ width: 130px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-row .track {{ flex: 1; height: 10px; background: #0b1220; border-radius: 999px; overflow: hidden; }}
  .bar-row .fill {{ height: 100%; background: linear-gradient(90deg, #38bdf8, #818cf8); border-radius: 999px; }}
  .bar-row .cnt {{ width: 42px; text-align: right; color: #cbd5e1; }}
  .empty {{ color: #64748b; font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Audio Upsampler — Thống kê Thư viện &amp; AI</h1>
  <div class="meta">Cập nhật: {html.escape(ts)}</div>
  <div class="kpis">
    <div class="kpi"><div class="t">Tổng tệp thư viện</div><div class="v">{stats['total_files']}</div></div>
    <div class="kpi"><div class="t">Dung lượng thư viện</div><div class="v">{stats['total_mb']:.1f} MB</div></div>
    <div class="kpi"><div class="t">Lịch sử xử lý</div><div class="v">{stats['history_total']}</div></div>
    <div class="kpi"><div class="t">QA Pass / Warn / Fail</div><div class="v">{qa.get('PASS',0)}/{qa.get('WARN',0)}/{qa.get('FAIL',0)}</div></div>
  </div>
  <div class="grid">
    <div class="card"><h2>Phân bổ định dạng</h2>{_bars_html(stats.get('ext_counts') or [], 'Chưa quét thư mục đầu ra.')}</div>
    <div class="card"><h2>Chế độ AI hay dùng</h2>{_bars_html(stats.get('top_modes') or [], 'Chưa có dữ liệu lịch sử.')}</div>
  </div>
</div>
</body>
</html>
"""
    target.write_text(doc, encoding="utf-8")
    return target
