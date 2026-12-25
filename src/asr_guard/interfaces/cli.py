"""Command-line interface for ASR-Guard (`audit`, `redact`, `demo-benchmark`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
import sys
from typing import Any

from asr_guard.application.use_cases import AuditAndRedactAudioUseCase
from asr_guard.domain.entities import AudioAuditReport, RedactionMode
from asr_guard.infrastructure.spoken_pii_detector import SpokenPiiDetector
from asr_guard.infrastructure.wav_processor import WavAudioProcessor
from asr_guard.infrastructure.whisper_adapter import (
    FasterWhisperTranscriber,
    WhisperJsonTranscriber,
)
from asr_guard.interfaces.benchmark import run_demo_benchmark


def _serialize_report(report: AudioAuditReport) -> dict[str, Any]:
    def _convert(obj: Any) -> Any:
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        return obj

    return _convert(asdict(report))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-guard",
        description=(
            "Audio & Speech-to-Text Privacy Waveform Redactor, Whisper "
            "Hallucination Detector & Audio-to-LLM Prompt-Injection Guard."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser(
        "audit",
        help="Audit a WAV recording + Whisper JSON transcript without writing a new WAV.",
    )
    p_audit.add_argument("--audio", required=True, help="Path to input 16-bit PCM WAV file.")
    p_audit.add_argument(
        "--transcript",
        default=None,
        help="Path to Whisper verbose JSON file (auto-discovers sidecar if omitted).",
    )
    p_audit.add_argument(
        "--use-faster-whisper",
        action="store_true",
        help="Transcribe audio live with faster-whisper instead of reading a JSON file.",
    )
    p_audit.add_argument(
        "--model-size",
        default="small",
        help="Model size when --use-faster-whisper is set (default: small).",
    )
    p_audit.add_argument(
        "--pad-ms",
        type=float,
        default=40.0,
        help="Guard padding in milliseconds around detected PII timestamps (default: 40).",
    )
    p_audit.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save full JSON audit report.",
    )

    # redact
    p_redact = sub.add_parser(
        "redact",
        help="Audit and physically overwrite PII waveform intervals in a WAV file.",
    )
    p_redact.add_argument("--audio", required=True, help="Path to input 16-bit PCM WAV file.")
    p_redact.add_argument(
        "--out",
        required=True,
        help="Path to output physically redacted 16-bit PCM WAV file.",
    )
    p_redact.add_argument(
        "--transcript",
        default=None,
        help="Path to Whisper verbose JSON file (auto-discovers sidecar if omitted).",
    )
    p_redact.add_argument(
        "--mode",
        choices=[m.value for m in RedactionMode],
        default=RedactionMode.BEEP_1KHZ.value,
        help="Waveform replacement signal (default: beep_1khz).",
    )
    p_redact.add_argument(
        "--use-faster-whisper",
        action="store_true",
        help="Transcribe audio live with faster-whisper instead of reading a JSON file.",
    )
    p_redact.add_argument(
        "--model-size",
        default="small",
        help="Model size when --use-faster-whisper is set (default: small).",
    )
    p_redact.add_argument(
        "--pad-ms",
        type=float,
        default=40.0,
        help="Guard padding in milliseconds around detected PII timestamps (default: 40).",
    )
    p_redact.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save full JSON audit report.",
    )

    # demo-benchmark
    p_bench = sub.add_parser(
        "demo-benchmark",
        help="Run deterministic synthetic WAV verification suite and generate reports.",
    )
    p_bench.add_argument(
        "--report-dir",
        default="reports",
        help="Directory to write asr_guard_report.md and asr_guard_metrics.json.",
    )

    return parser


def _build_use_case(args: argparse.Namespace) -> AuditAndRedactAudioUseCase:
    transcriber = (
        FasterWhisperTranscriber(model_size=args.model_size)
        if args.use_faster_whisper
        else WhisperJsonTranscriber(args.transcript)
    )
    return AuditAndRedactAudioUseCase(
        audio_redactor=WavAudioProcessor(),
        pii_detector=SpokenPiiDetector(),
        transcriber=transcriber,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo-benchmark":
        metrics = run_demo_benchmark(args.report_dir)
        dm = metrics["detection_metrics"]
        dsp = metrics["dsp_waveform_verification"]
        print(
            f"ASR-Guard benchmark complete: {metrics['scenarios_count']} scenarios, "
            f"{metrics['total_audio_duration_sec']}s audio in {metrics['total_wall_time_ms']} ms "
            f"(RTF={metrics['real_time_factor']})"
        )
        print(
            f"  Spoken PII F1={dm['spoken_pii']['f1']:.4f} | "
            f"Hallucination F1={dm['whisper_hallucination']['f1']:.4f} | "
            f"Prompt-Injection F1={dm['audio_prompt_injection']['f1']:.4f}"
        )
        print(
            f"  DSP 1000 Hz mean={dsp['beep_1khz_mean_peak_hz']} Hz "
            f"(max err ±{dsp['beep_1khz_max_error_hz']} Hz) | "
            f"Non-redacted byte-identical={dsp['non_redacted_byte_identical_pct']}%"
        )
        print(f"  Reports written to: {Path(args.report_dir).resolve()}")
        return 0

    use_case = _build_use_case(args)
    output_wav = args.out if args.command == "redact" else None
    mode = RedactionMode(args.mode) if args.command == "redact" else RedactionMode.BEEP_1KHZ

    report = use_case.execute(
        audio_path=args.audio,
        output_wav_path=output_wav,
        redaction_mode=mode,
        pad_ms=args.pad_ms,
    )
    serialized = _serialize_report(report)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    print(json.dumps(serialized, indent=2))
    return 0 if report.passed_security_gates else 2


if __name__ == "__main__":
    sys.exit(main())
