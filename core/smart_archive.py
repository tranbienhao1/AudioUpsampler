"""Safe post-upsample source archival into _originals_done/ without overwriting collisions."""

from __future__ import annotations

from pathlib import Path
import shutil


def archive_processed_source(source: Path, archive_root: Path | None = None) -> Path:
    """Move a processed source file into _originals_done/ with collision-safe renaming."""
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    dest_dir = Path(archive_root).expanduser().resolve() if archive_root is not None else (src.parent / "_originals_done")
    dest_dir.mkdir(parents=True, exist_ok=True)

    target = dest_dir / src.name
    if target.exists():
        idx = 2
        while (dest_dir / f"{src.stem} ({idx}){src.suffix}").exists():
            idx += 1
        target = dest_dir / f"{src.stem} ({idx}){src.suffix}"

    shutil.move(str(src), str(target))
    return target
