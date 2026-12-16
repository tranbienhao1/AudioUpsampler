"""Smart playlist (.m3u8) and dark-mode HTML batch report generator."""

from __future__ import annotations

import html
from pathlib import Path
import time
from typing import Any


def write_m3u8_playlist(
    output_dir: Path,
    tracks: list[Path],
    filename: str = "playlist.m3u8",
) -> Path | None:
    """Write a UTF-8 M3U8 playlist referencing existing output audio tracks."""
    base_dir = Path(output_dir).expanduser().resolve()
    valid_tracks: list[Path] = []
    seen: set[Path] = set()
    for t in tracks:
        try:
            rp = Path(t).expanduser().resolve()
        except Exception:
            continue
        if rp not in seen and rp.is_file() and rp.stat().st_size > 0:
            seen.add(rp)
            valid_tracks.append(rp)
    if not valid_tracks:
        return None

    base_dir.mkdir(parents=True, exist_ok=True)
    playlist_path = base_dir / filename
    lines: list[str] = ["#EXTM3U"]
    for track in valid_tracks:
        lines.append(f"#EXTINF:-1,{track.stem}")
        try:
            rel = track.relative_to(base_dir).as_posix()
            lines.append(rel)
        except ValueError:
            lines.append(track.as_posix())
    playlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist_path


def _qa_badge_class(qa: str) -> str:
    up = (qa or "").upper()
    if "FAIL" in up:
        return "badge-fail"
    if "WARN" in up:
        return "badge-warn"
    if "PASS" in up:
        return "badge-pass"
    return "badge-muted"


def write_html_batch_report(
    report_dir: Path,
    summary: str,
    ok_items: list[dict[str, Any]],
    skip_lines: list[str],
    err_lines: list[str],
    filename: str = "batch_report.html",
) -> Path:
    """Write a self-contained dark-mode HTML5 batch summary report."""
    out_dir = Path(report_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / filename
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    total_mb = sum(float(it.get("size_mb", 0.0) or 0.0) for it in ok_items)

    rows_html: list[str] = []
    for idx, it in enumerate(ok_items, 1):
        src = html.escape(str(it.get("source", "")))
        out_name = html.escape(str(it.get("output", "")))
        size_s = f"{float(it.get('size_mb', 0.0) or 0.0):.2f} MB"
        elapsed = html.escape(str(it.get("elapsed", "-")))
        notes = html.escape(str(it.get("notes", "")))
        qa = str(it.get("qa", "") or "")
        qa_cls = _qa_badge_class(qa)
        qa_html = f'<span class="badge {qa_cls}">{html.escape(qa or "-")}</span>'
        rows_html.append(
            f"<tr><td>{idx}</td><td>{src}</td><td>{out_name}</td>"
            f"<td class=\"num\">{size_s}</td><td class=\"num\">{elapsed}</td>"
            f"<td class=\"mono\">{notes}</td><td>{qa_html}</td></tr>"
        )

    table_body = (
        "\n".join(rows_html)
        if rows_html
        else '<tr><td colspan="7" class="empty">Không có tệp nào hoàn thành.</td></tr>'
    )
    skip_html = "".join(f"<li>{html.escape(s)}</li>" for s in skip_lines) or "<li class=\"empty\">Không có.</li>"
    err_html = "".join(f"<li>{html.escape(e)}</li>" for e in err_lines) or "<li class=\"empty\">Không có.</li>"

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Audio Upsampler Batch Report</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #94a3b8; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .ok {{ color: #4ade80; }} .warn {{ color: #fbbf24; }} .err {{ color: #f87171; }} .acc {{ color: #38bdf8; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; margin-bottom: 18px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }}
  th {{ background: #0b1220; color: #cbd5e1; font-weight: 600; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  td.mono {{ font-family: Consolas, monospace; font-size: 12px; color: #cbd5e1; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-pass {{ background: rgba(74,222,128,.15); color: #4ade80; border: 1px solid rgba(74,222,128,.4); }}
  .badge-warn {{ background: rgba(251,191,36,.15); color: #fbbf24; border: 1px solid rgba(251,191,36,.4); }}
  .badge-fail {{ background: rgba(248,113,113,.15); color: #f87171; border: 1px solid rgba(248,113,113,.4); }}
  .badge-muted {{ background: #334155; color: #cbd5e1; }}
  details {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; }}
  summary {{ cursor: pointer; font-weight: 600; color: #cbd5e1; }}
  ul {{ margin: 8px 0 0 18px; padding: 0; font-size: 13px; color: #cbd5e1; }}
  .empty {{ color: #64748b; list-style: none; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Audio Upsampler &amp; Phục chế AI — Báo cáo Batch</h1>
  <div class="meta">Thời gian: {html.escape(ts)} &bull; {html.escape(summary)}</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Thành công</div><div class="val ok">{len(ok_items)}</div></div>
    <div class="kpi"><div class="lbl">Bỏ qua</div><div class="val warn">{len(skip_lines)}</div></div>
    <div class="kpi"><div class="lbl">Lỗi</div><div class="val err">{len(err_lines)}</div></div>
    <div class="kpi"><div class="lbl">Tổng dung lượng xuất</div><div class="val acc">{total_mb:.2f} MB</div></div>
  </div>
  <table>
    <thead><tr><th>#</th><th>Nguồn</th><th>Đầu ra</th><th>Dung lượng</th><th>Thời gian</th><th>Chi tiết AI / DSP</th><th>QA</th></tr></thead>
    <tbody>{table_body}</tbody>
  </table>
  <details><summary>Mục bỏ qua ({len(skip_lines)})</summary><ul>{skip_html}</ul></details>
  <details><summary>Mục lỗi ({len(err_lines)})</summary><ul>{err_html}</ul></details>
</div>
</body>
</html>
"""
    report_path.write_text(doc, encoding="utf-8")
    return report_path
