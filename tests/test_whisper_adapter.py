"""Tests for Whisper verbose JSON Pydantic parsing and optional faster-whisper adapter."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from asr_guard.infrastructure.whisper_adapter import (
    FasterWhisperTranscriber,
    WhisperJsonTranscriber,
    parse_whisper_json,
)


def test_parses_standard_nested_whisper_word_timestamps(tmp_path: Path) -> None:
    payload = {
        "language": "id",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 1.4,
                "text": "Kode OTP satu dua tiga empat",
                "avg_logprob": -0.21,
                "no_speech_prob": 0.03,
                "words": [
                    {"word": " Kode", "start": 0.0, "end": 0.25, "probability": 0.98},
                    {"word": " OTP", "start": 0.26, "end": 0.50, "probability": 0.97},
                    {"word": " satu", "start": 0.52, "end": 0.72, "probability": 0.96},
                    {"word": " dua", "start": 0.74, "end": 0.95, "probability": 0.95},
                    {"word": " tiga", "start": 0.96, "end": 1.15, "probability": 0.94},
                    {"word": " empat", "start": 1.16, "end": 1.40, "probability": 0.99},
                ],
            }
        ],
    }
    json_path = tmp_path / "sample.whisper.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    transcriber = WhisperJsonTranscriber(json_path)
    segments = transcriber.transcribe(str(tmp_path / "sample.wav"))
    assert len(segments) == 1
    assert len(segments[0].words) == 6
    assert segments[0].words[0].word == "Kode"
    assert segments[0].no_speech_prob == pytest.approx(0.03)


def test_parses_openai_top_level_words_verbose_json() -> None:
    payload = {
        "text": "Hello world",
        "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello world"}],
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.45},
            {"word": "world", "start": 0.50, "end": 0.95},
        ],
    }
    segments = parse_whisper_json(payload)
    assert len(segments) == 1
    assert [w.word for w in segments[0].words] == ["Hello", "world"]


def test_faster_whisper_adapter_reports_clear_error_when_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("No module named 'faster_whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    transcriber = FasterWhisperTranscriber(model_size="tiny")
    with pytest.raises(RuntimeError, match="faster-whisper is not installed"):
        transcriber.transcribe("dummy.wav")
