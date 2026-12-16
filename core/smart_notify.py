"""Post-batch webhook notifications (Discord/Slack/HTTP JSON) and local command hooks."""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def build_batch_payload(
    summary: str,
    *,
    ok: int,
    skip: int,
    err: int,
    total_mb: float,
    elapsed_sec: float,
    output_dir: str = "",
) -> dict[str, Any]:
    """Build a Discord/Slack/generic JSON webhook payload summarizing batch execution."""
    return {
        "content": f"[Audio Upsampler] {summary}",
        "text": f"[Audio Upsampler] {summary}",
        "summary": summary,
        "stats": {
            "ok": int(ok),
            "skip": int(skip),
            "err": int(err),
            "total_mb": round(float(total_mb), 2),
            "elapsed_sec": round(float(elapsed_sec), 1),
        },
        "output_dir": str(output_dir),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def send_webhook_notification(
    url: str,
    payload: dict[str, Any],
    timeout_sec: float = 8.0,
) -> tuple[bool, str]:
    """POST JSON payload to an HTTP/HTTPS webhook URL; returns (success, status_or_error)."""
    clean_url = (url or "").strip()
    parsed = urllib_parse.urlparse(clean_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False, f"URL webhook không hợp lệ: {clean_url!r}"

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib_request.Request(
        clean_url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "AudioUpsampler/1.0",
        },
    )
    try:
        with urllib_request.urlopen(req, timeout=float(timeout_sec)) as resp:
            status = getattr(resp, "status", None) or resp.getcode() or 200
            return (200 <= int(status) < 300), f"HTTP {status}"
    except Exception as exc:
        return False, str(exc)


def run_post_hook_command(
    command: str,
    *,
    env_extra: dict[str, str] | None = None,
    timeout_sec: float = 30.0,
) -> tuple[bool, str]:
    """Execute a local post-batch shell command safely with optional UPSAMPLE_* env vars."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "empty command"

    env = dict(os.environ)
    if env_extra:
        for k, v in env_extra.items():
            env[str(k)] = str(v)

    try:
        res = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
            env=env,
            creationflags=_SUBPROCESS_FLAGS,
        )
        msg = (res.stdout or res.stderr or f"exit {res.returncode}").strip()[:300]
        return (res.returncode == 0), msg
    except Exception as exc:
        return False, str(exc)[:300]
