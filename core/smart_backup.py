"""Portable ZIP backup & allowlisted restore for upsample settings, rules, history & profiles."""

from __future__ import annotations

from pathlib import Path
import time
import zipfile

MANAGED_CONFIG_FILES = (
    "upsample_settings.json",
    "upsample_rules.json",
    "upsample_history.json",
    "upsample_session.json",
    "upsample_watch_profiles.json",
)
_ALLOWLIST = frozenset(MANAGED_CONFIG_FILES)


def export_config_backup(root_dir: Path, dest_zip: Path | None = None) -> tuple[Path, list[str]]:
    """Package existing managed config JSON files into a ZIP archive."""
    base = Path(root_dir).expanduser().resolve()
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_zip = (
        Path(dest_zip).expanduser().resolve()
        if dest_zip is not None and str(dest_zip).strip()
        else (base / f"upsample_config_backup_{ts}.zip")
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    included: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in MANAGED_CONFIG_FILES:
            src = base / fname
            if src.is_file():
                zf.write(src, arcname=fname)
                included.append(fname)
    return out_zip, included


def restore_config_backup(backup_zip: Path, root_dir: Path) -> list[str]:
    """Safely restore only allowlisted config files from backup_zip into root_dir."""
    arc = Path(backup_zip).expanduser().resolve()
    if not arc.is_file():
        raise FileNotFoundError(arc)
    if not zipfile.is_zipfile(arc):
        raise ValueError(f"Tệp sao lưu không hợp lệ: {arc.name}")

    base = Path(root_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)

    restored: list[str] = []
    with zipfile.ZipFile(arc, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = info.filename
            # Strict allowlist: reject any path separators, traversal, or unknown names
            if "/" in member_name or "\\" in member_name or member_name not in _ALLOWLIST:
                continue
            data = zf.read(info)
            target = (base / member_name).resolve()
            if not target.is_relative_to(base):
                continue
            tmp = target.with_name(f"{target.name}.tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
            restored.append(member_name)
    return restored
