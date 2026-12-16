"""Batch manifest (JSON + CSV) and SHA-256 checksum generator & verifier."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any


def compute_file_sha256(path: Path, chunk_size: int = 1048576) -> str:
    """Compute lowercase SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_batch_manifest(
    output_dir: Path,
    items: list[dict[str, Any]],
    *,
    write_sha256: bool = True,
    write_csv: bool = True,
) -> dict[str, Path]:
    """Write batch_manifest.json and optional checksums.sha256 / batch_summary.csv into output_dir."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sha_lines: list[str] = []

    for idx, it in enumerate(items, 1):
        raw_p = it.get("path")
        file_p = Path(raw_p).expanduser().resolve() if raw_p else None
        rel_path = ""
        digest = ""
        if file_p is not None and file_p.is_file():
            try:
                rel_path = file_p.relative_to(out_dir).as_posix()
            except ValueError:
                rel_path = file_p.name
            digest = compute_file_sha256(file_p)
            sha_lines.append(f"{digest}  {rel_path}")
        else:
            rel_path = str(it.get("output") or "")

        records.append({
            "index": idx,
            "source": str(it.get("source") or ""),
            "output": str(it.get("output") or (file_p.name if file_p else "")),
            "rel_path": rel_path,
            "size_mb": round(float(it.get("size_mb") or 0.0), 3),
            "elapsed": str(it.get("elapsed") or "-"),
            "qa": str(it.get("qa") or ""),
            "sha256": digest,
            "notes": str(it.get("notes") or ""),
        })

    written: dict[str, Path] = {}
    json_path = out_dir / "batch_manifest.json"
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(records),
        "items": records,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    written["json"] = json_path

    if write_sha256:
        sha_path = out_dir / "checksums.sha256"
        content = ("\n".join(sha_lines) + "\n") if sha_lines else ""
        sha_path.write_text(content, encoding="utf-8")
        written["sha256"] = sha_path

    if write_csv:
        csv_path = out_dir / "batch_summary.csv"
        cols = ["index", "source", "output", "size_mb", "elapsed", "qa", "sha256", "notes"]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for rec in records:
                writer.writerow({c: rec[c] for c in cols})
        written["csv"] = csv_path

    return written


def verify_sha256_manifest(sha_path: Path) -> dict[str, Any]:
    """Verify a checksums.sha256 manifest file and report matched/mismatched/missing entries."""
    manifest = Path(sha_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    base_dir = manifest.parent.resolve()
    total = 0
    matched: list[str] = []
    mismatched: list[str] = []
    missing: list[str] = []

    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected_hash = parts[0].strip().lower()
        rel = parts[1].strip()
        if rel.startswith("*"):
            rel = rel[1:]
        total += 1

        try:
            target = (base_dir / rel).resolve()
            if not target.is_relative_to(base_dir):
                mismatched.append(rel)
                continue
        except Exception:
            mismatched.append(rel)
            continue

        if not target.is_file():
            missing.append(rel)
            continue

        actual = compute_file_sha256(target)
        if actual == expected_hash:
            matched.append(rel)
        else:
            mismatched.append(rel)

    ok = (total > 0) and (not mismatched) and (not missing)
    return {
        "ok": ok,
        "total": total,
        "matched": matched,
        "mismatched": mismatched,
        "missing": missing,
    }
