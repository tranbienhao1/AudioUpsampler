"""Declarative multi-job JSON batch runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

STARTER_JOB_SPEC: list[dict[str, Any]] = [
    {
        "name": "podcast_batch",
        "enabled": True,
        "inputs": ["./inbox/podcasts"],
        "output_dir": "./out/podcasts",
        "clean": "restore_pro",
        "output_format": "flac16",
        "sample_rate": 48000,
        "normalize": True,
        "target_lufs": -16.0,
        "auto_fade": True,
        "fix_tags": True,
    },
    {
        "name": "music_hires_batch",
        "enabled": True,
        "inputs": ["./inbox/music"],
        "output_dir": "./out/music",
        "clean": "auto",
        "output_format": "flac24",
        "sample_rate": 96000,
        "normalize": False,
        "target_lufs": -14.0,
        "auto_rules": True,
        "auto_fade": True,
        "fix_tags": True,
    },
]


def load_job_manifest(path: Path) -> list[dict[str, Any]]:
    """Load and normalize a declarative jobs JSON manifest."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    raw = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Tệp jobs JSON phải là danh sách [...]")

    jobs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            continue
        raw_inputs = item.get("inputs")
        if not isinstance(raw_inputs, list) or not raw_inputs:
            raise ValueError(f"Job #{idx} thiếu danh sách 'inputs'.")
        jobs.append({
            "name": str(item.get("name") or f"job_{idx}"),
            "enabled": bool(item.get("enabled", True)),
            "inputs": [str(x) for x in raw_inputs if str(x).strip()],
            "output_dir": str(item.get("output_dir") or ""),
            "clean": str(item.get("clean") or "auto"),
            "output_format": str(item.get("output_format") or "flac16"),
            "sample_rate": int(item.get("sample_rate", 48000)),
            "normalize": bool(item.get("normalize", False)),
            "target_lufs": float(item.get("target_lufs", -14.0)),
            "overwrite": bool(item.get("overwrite", False)),
            "auto_rules": bool(item.get("auto_rules", False)),
            "auto_fade": bool(item.get("auto_fade", False)),
            "fix_tags": bool(item.get("fix_tags", False)),
            "name_template": str(item.get("name_template") or ""),
        })
    return jobs


def save_job_manifest(jobs: list[dict[str, Any]], path: Path) -> Path:
    """Save job manifest list atomically to JSON."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _default_job_runner(job: dict[str, Any]) -> dict[str, Any]:
    import pipeline

    in_paths = [Path(p) for p in job["inputs"]]
    out_dir = Path(job["output_dir"]).expanduser().resolve() if job.get("output_dir") else None
    entries = pipeline.collect_audio_entries(in_paths)
    ok_cnt = 0
    for src_p, _root in entries:
        dest = pipeline.upsample_with_smart_retry(
            src_p,
            out_dir,
            sample_rate=job["sample_rate"],
            overwrite=job["overwrite"],
            clean=job["clean"],
            normalize=job["normalize"],
            output_format=job["output_format"],
            target_lufs=job["target_lufs"],
            auto_fade=job["auto_fade"],
            fix_tags=job["fix_tags"],
            name_template=job["name_template"],
        )
        if dest is not None:
            ok_cnt += 1
    return {"processed": ok_cnt, "total": len(entries)}


def execute_job_manifest(
    jobs: list[dict[str, Any]],
    *,
    runner_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute enabled jobs sequentially with isolated per-job error handling."""
    fn = runner_fn or _default_job_runner
    ok_jobs = 0
    failed_jobs = 0
    skipped_jobs = 0
    results: list[dict[str, Any]] = []

    for job in jobs:
        name = str(job.get("name") or "unnamed")
        if not job.get("enabled", True):
            skipped_jobs += 1
            results.append({"name": name, "status": "skipped"})
            continue
        try:
            detail = fn(job)
            ok_jobs += 1
            results.append({"name": name, "status": "ok", "detail": detail})
        except Exception as exc:
            failed_jobs += 1
            results.append({"name": name, "status": "failed", "error": str(exc)})

    return {
        "total_jobs": len(jobs),
        "ok_jobs": ok_jobs,
        "failed_jobs": failed_jobs,
        "skipped_jobs": skipped_jobs,
        "results": results,
    }
