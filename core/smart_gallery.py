"""Self-contained dark-mode HTML5 Web Audio Gallery & Playlist Player generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".alac",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_playlists"})


def _find_folder_cover(folder: Path, root: Path) -> str:
    for cand_name in ("cover.jpg", "folder.jpg", "cover.png", "folder.png"):
        cp = folder / cand_name
        if cp.is_file():
            return cp.relative_to(root).as_posix()
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.endswith("_spectrum_qa.png"):
            return p.relative_to(root).as_posix()
    return ""


def build_audio_gallery_html(
    output_dir: Path,
    *,
    title: str = "Audio Upsampler Library",
    filename: str = "gallery.html",
) -> tuple[Path, int]:
    """Generate a self-contained dark-mode HTML5 audio gallery player in output_dir."""
    root = Path(output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    tracks: list[dict[str, Any]] = []
    cover_cache: dict[Path, str] = {}

    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
            continue
        if p.parent not in cover_cache:
            cover_cache[p.parent] = _find_folder_cover(p.parent, root)
        tracks.append({
            "title": p.stem,
            "src": p.relative_to(root).as_posix(),
            "ext": p.suffix.lstrip(".").upper(),
            "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
            "cover": cover_cache[p.parent],
        })

    tracks_json = json.dumps(tracks, ensure_ascii=False)
    out_html = root / filename
    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  .hero {{ display: flex; gap: 16px; align-items: center; background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .hero img {{ width: 84px; height: 84px; object-fit: cover; border-radius: 8px; background: #0f172a; }}
  .hero-info {{ flex: 1; }}
  h1 {{ margin: 0 0 6px 0; font-size: 19px; }}
  .now {{ color: #38bdf8; font-size: 14px; font-weight: 600; margin-bottom: 8px; }}
  audio {{ width: 100%; height: 36px; }}
  .bar {{ display: flex; gap: 8px; margin-bottom: 12px; }}
  input {{ flex: 1; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px; font-size: 14px; }}
  button {{ background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 600; }}
  .list {{ display: grid; gap: 6px; }}
  .row {{ display: flex; align-items: center; justify-content: space-between; background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; cursor: pointer; }}
  .row.active {{ border-color: #38bdf8; background: #172554; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #334155; color: #cbd5e1; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <img id="cov" alt="" style="display:none">
    <div class="hero-info">
      <h1>{html.escape(title)} ({len(tracks)} bài)</h1>
      <div class="now" id="now">Chọn một bài để phát...</div>
      <audio id="player" controls preload="metadata"></audio>
    </div>
  </div>
  <div class="bar">
    <input id="q" placeholder="Tìm theo tên bài hát...">
    <button onclick="step(-1)">Trước</button>
    <button onclick="step(1)">Tiếp</button>
  </div>
  <div class="list" id="list"></div>
</div>
<script>
const TRACKS = {tracks_json};
let cur = -1;
const player = document.getElementById('player');
const cov = document.getElementById('cov');
const nowEl = document.getElementById('now');
const listEl = document.getElementById('list');
const qEl = document.getElementById('q');
function render() {{
  const q = qEl.value.trim().toLowerCase();
  listEl.innerHTML = '';
  TRACKS.forEach((t, idx) => {{
    if (q && !t.title.toLowerCase().includes(q)) return;
    const div = document.createElement('div');
    div.className = 'row' + (idx === cur ? ' active' : '');
    div.innerHTML = `<span>${{idx + 1}}. ${{t.title}}</span><span class="badge">${{t.ext}} &bull; ${{t.size_mb}} MB</span>`;
    div.onclick = () => playIdx(idx);
    listEl.appendChild(div);
  }});
}}
function playIdx(idx) {{
  if (idx < 0 || idx >= TRACKS.length) return;
  cur = idx;
  const t = TRACKS[idx];
  player.src = encodeURI(t.src);
  player.play().catch(() => {{}});
  nowEl.textContent = t.title;
  if (t.cover) {{ cov.src = encodeURI(t.cover); cov.style.display = 'block'; }} else {{ cov.style.display = 'none'; }}
  render();
}}
function step(d) {{ if (TRACKS.length) playIdx((cur + d + TRACKS.length) % TRACKS.length); }}
player.addEventListener('ended', () => step(1));
qEl.addEventListener('input', render);
document.addEventListener('keydown', (e) => {{
  if (e.code === 'Space' && document.activeElement !== qEl) {{
    e.preventDefault();
    if (player.paused) player.play(); else player.pause();
  }}
}});
render();
</script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html, len(tracks)
