"""Auto-quarantine failed outputs or bad source files into _quarantine/ with reason logs."""

from __future__ import annotations

from pathlib import Path
import shutil
import time

QUARANTINE_DIR_NAME = "_quarantine"


def quarantine_failed_output(dest: Path, reason: str, root_dir: Path | None = None) -> Path:
    """Move a failed output file into _quarantine/ and record a sibling .reason.txt file."""
    src = Path(dest).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    base = Path(root_dir).expanduser().resolve() if root_dir is not None else src.parent
    q_dir = base if base.name == QUARANTINE_DIR_NAME else (base / QUARANTINE_DIR_NAME)
    q_dir.mkdir(parents=True, exist_ok=True)

    target = q_dir / src.name
    if target.exists():
        idx = 1
        while True:
            cand = q_dir / f"{src.stem}_{idx}{src.suffix}"
            if not cand.exists():
                target = cand
                break
            idx += 1

    shutil.move(str(src), str(target))
    reason_path = target.with_name(f"{target.name}.reason.txt")
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    reason_body = (
        f"Timestamp: {ts}\n"
        f"Original: {src}\n"
        f"Reason: {(reason or 'QA_FAIL').strip()}\n"
    )
    reason_path.write_text(reason_body, encoding="utf-8")
    return target


def quarantine_bad_source(source: Path, reason: str) -> Path:
    """Move a corrupted or unreadable source file into _quarantine/ with SOURCE_ERROR prefix."""
    return quarantine_failed_output(source, f"SOURCE_ERROR: {(reason or 'invalid source').strip()}")


def list_quarantined(base_dir: Path) -> list[dict[str, str]]:
    """Return metadata for quarantined files in base_dir/_quarantine (or base_dir if already _quarantine)."""
    base = Path(base_dir).expanduser().resolve()
    q_dir = base if base.name == QUARANTINE_DIR_NAME else (base / QUARANTINE_DIR_NAME)
    if not q_dir.is_dir():
        return []

    out: list[dict[str, str]] = []
    for p in sorted(q_dir.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.name.endswith(".reason.txt"):
            continue
        reason_p = p.with_name(f"{p.name}.reason.txt")
        reason_txt = ""
        if reason_p.is_file():
            try:
                reason_txt = reason_p.read_text(encoding="utf-8").strip()
            except OSError:
                reason_txt = ""
        out.append({"file": str(p), "name": p.name, "reason": reason_txt})
    return out
