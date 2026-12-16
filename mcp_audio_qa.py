"""Local stdio MCP server for Audio Upsampler QA auditing & benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent
_CORE_DIR = str(_ROOT_DIR / "core")
for _p in (str(_ROOT_DIR), _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_qa

_SERVER_INFO = {"name": "audio-upsampler-qa", "version": "1.0.0"}
_PROTOCOL_VERSION = "2024-11-05"

_TOOLS = [
    {
        "name": "audit_audio",
        "description": "Audit a single audio file for True Peak (dBTP), clipping, DR14, effective bit depth, HF cutoff, FLAC MD5 integrity, and DNSMOS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the audio file."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "audit_upsample_pair",
        "description": "Compare a source audio file and an upsampled output file side-by-side with objective PASS/WARN/FAIL QA verdict.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "before_path": {"type": "string", "description": "Absolute path to the original source file."},
                "after_path": {"type": "string", "description": "Absolute path to the upsampled output file."},
            },
            "required": ["before_path", "after_path"],
        },
    },
    {
        "name": "run_upsample_benchmark",
        "description": "Run upsample_to_flac across multiple clean modes (e.g. off, auto, ai_apollo, ai_apbwe, master_ai) into a temp directory and audit each output.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Absolute path to the test input audio file."},
                "modes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of clean modes to benchmark (default: ['off', 'auto']).",
                },
                "output_format": {"type": "string", "default": "flac16"},
                "sample_rate": {"type": "integer", "default": 48000},
                "normalize": {"type": "boolean", "default": True},
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "triage_audio_authenticity",
        "description": "Detect Fake-Lossless (upsampled MP3/AAC in FLAC/WAV), Fake-24bit (zero-padded 16-bit), True Hi-Res, or heavy lossy compression.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the audio file."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "recommend_upsample_preset",
        "description": "Analyze one or more audio file paths and recommend the best Audio Upsampler quick preset with explanation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of audio file paths to inspect.",
                }
            },
            "required": ["paths"],
        },
    },
    {
        "name": "analyze_bpm_and_key",
        "description": "Analyze tempo (BPM) and musical key / Camelot Wheel code of an audio file using NumPy spectral flux & Krumhansl-Schmuckler profiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the audio file."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "system_health_check",
        "description": "Run one-click diagnostics for FFmpeg, FLAC, yt-dlp, WinRAR, ONNX Runtime GPU providers, RAM, and disk space.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "output_dir": {"type": "string", "description": "Optional directory path to check free disk space."}
            },
        },
    },
    {
        "name": "render_spectrum_comparison",
        "description": "Render a stacked Before vs After spectrogram PNG image comparing source and upsampled audio files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "before_path": {"type": "string", "description": "Absolute path to the source audio file."},
                "after_path": {"type": "string", "description": "Absolute path to the upsampled output file."},
                "out_png": {"type": "string", "description": "Output PNG path."},
            },
            "required": ["before_path", "after_path", "out_png"],
        },
    },
]


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "audit_audio":
        res = audio_qa.audit_audio_file(Path(args["path"]))
        txt = f"{audio_qa.format_qa_badge(res)}\n" + json.dumps(res, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "audit_upsample_pair":
        pair = audio_qa.audit_upsample_pair(Path(args["before_path"]), Path(args["after_path"]))
        txt = audio_qa.format_qa_report(pair) + "\n\n" + json.dumps(pair, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "run_upsample_benchmark":
        bench = audio_qa.run_upsample_benchmark(
            Path(args["input_path"]),
            modes=args.get("modes"),
            output_format=str(args.get("output_format", "flac16")),
            sample_rate=int(args.get("sample_rate", 48000)),
            normalize=bool(args.get("normalize", True)),
        )
        txt = json.dumps(bench, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "triage_audio_authenticity":
        import smart_triage

        res = smart_triage.assess_source_authenticity(Path(args["path"]))
        txt = f"{res['label_vi']}\n" + json.dumps(res, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "recommend_upsample_preset":
        import auto_router

        paths = [Path(p) for p in (args.get("paths") or [])]
        key, reason = auto_router.recommend_preset_for_files(paths)
        txt = json.dumps({"preset": key, "reason": reason}, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "analyze_bpm_and_key":
        import smart_dj

        res = smart_dj.analyze_bpm_and_key(Path(args["path"]))
        txt = f"{res.get('label') or 'Unknown'}\n" + json.dumps(res, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "system_health_check":
        import smart_doctor

        raw_out = str(args.get("output_dir") or "").strip()
        res = smart_doctor.run_system_diagnostics(Path(raw_out) if raw_out else None)
        txt = f"{res['report']}\n\n" + json.dumps(res, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": txt}]}

    if name == "render_spectrum_comparison":
        import smart_specsheet

        png_p = smart_specsheet.render_before_after_spectrum_png(
            Path(args["before_path"]), Path(args["after_path"]), Path(args["out_png"])
        )
        return {"content": [{"type": "text", "text": f"Saved spectrum PNG: {png_p} ({png_p.stat().st_size} bytes)"}]}

    raise ValueError(f"Unknown tool: {name}")


def _write_msg(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            msg = json.loads(line)
            req_id = msg.get("id")
            method = msg.get("method", "")
            params = msg.get("params") or {}

            if method == "notifications/initialized" or req_id is None:
                continue
            if method == "initialize":
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": _PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": _SERVER_INFO,
                    },
                })
            elif method == "ping":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOLS}})
            elif method == "tools/call":
                t_name = str(params.get("name", ""))
                t_args = params.get("arguments") or {}
                try:
                    res = _handle_tool_call(t_name, t_args)
                    _write_msg({"jsonrpc": "2.0", "id": req_id, "result": res})
                except Exception as exc:
                    _write_msg({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    })
            else:
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                })
        except Exception as exc:
            if req_id is not None:
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                })
            else:
                sys.stderr.write(f"mcp_audio_qa parse error: {exc}\n")
                sys.stderr.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
