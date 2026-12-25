"""Whisper / faster-whisper / OpenAI verbose JSON parser and optional live adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from asr_guard.domain.entities import TranscriptSegment, WordTimestamp


class WhisperWordSchema(BaseModel):
    """Pydantic schema supporting OpenAI Whisper & faster-whisper word timestamp entries."""

    model_config = ConfigDict(extra="ignore")

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float | None = Field(default=None)
    confidence: float | None = Field(default=None)

    def to_domain(self) -> WordTimestamp:
        conf = (
            self.probability
            if self.probability is not None
            else (self.confidence if self.confidence is not None else 1.0)
        )
        end_val = max(self.start, self.end)
        return WordTimestamp(
            word=self.word.strip(),
            start_sec=float(self.start),
            end_sec=float(end_val),
            confidence=float(conf),
        )


class WhisperSegmentSchema(BaseModel):
    """Pydantic schema supporting standard Whisper / faster-whisper segment entries."""

    model_config = ConfigDict(extra="ignore")

    id: int | None = None
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[WhisperWordSchema] = Field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class WhisperOutputSchema(BaseModel):
    """Top-level Whisper verbose JSON schema (supports nested or top-level word timestamps)."""

    model_config = ConfigDict(extra="ignore")

    text: str | None = None
    language: str | None = None
    segments: list[WhisperSegmentSchema] = Field(default_factory=list)
    words: list[WhisperWordSchema] = Field(default_factory=list)


def parse_whisper_json(payload: dict[str, Any] | str) -> tuple[TranscriptSegment, ...]:
    """Validate and convert Whisper verbose JSON payload into domain TranscriptSegments."""
    if isinstance(payload, str):
        parsed = WhisperOutputSchema.model_validate_json(payload)
    else:
        parsed = WhisperOutputSchema.model_validate(payload)

    top_level_words = [w.to_domain() for w in parsed.words if w.word.strip()]
    segments: list[TranscriptSegment] = []

    if parsed.segments:
        for idx, seg in enumerate(parsed.segments):
            seg_end = max(seg.start, seg.end)
            seg_words = tuple(w.to_domain() for w in seg.words if w.word.strip())
            # OpenAI verbose JSON may provide top-level `words` instead of nested `segments[i].words`.
            if not seg_words and top_level_words:
                seg_words = tuple(
                    w
                    for w in top_level_words
                    if seg.start - 0.05 <= ((w.start_sec + w.end_sec) * 0.5) <= seg_end + 0.05
                )
            segments.append(
                TranscriptSegment(
                    segment_id=seg.id if seg.id is not None else idx,
                    start_sec=float(seg.start),
                    end_sec=float(seg_end),
                    text=seg.text.strip(),
                    words=seg_words,
                    avg_logprob=seg.avg_logprob,
                    no_speech_prob=seg.no_speech_prob,
                )
            )
    elif top_level_words:
        text = (parsed.text or " ".join(w.word for w in top_level_words)).strip()
        segments.append(
            TranscriptSegment(
                segment_id=0,
                start_sec=top_level_words[0].start_sec,
                end_sec=top_level_words[-1].end_sec,
                text=text,
                words=tuple(top_level_words),
            )
        )

    return tuple(segments)


class WhisperJsonTranscriber:
    """TranscriberPort implementation loading pre-computed Whisper verbose JSON files."""

    def __init__(self, transcript_json_path: str | Path | None = None) -> None:
        self._explicit_path = (
            Path(transcript_json_path) if transcript_json_path is not None else None
        )

    def transcribe(self, audio_path: str) -> tuple[TranscriptSegment, ...]:
        """Load word-timestamped Whisper JSON from explicit or sidecar path."""
        target = self._resolve_json_path(audio_path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        return parse_whisper_json(raw)

    def _resolve_json_path(self, audio_path: str) -> Path:
        if self._explicit_path is not None:
            if not self._explicit_path.is_file():
                raise FileNotFoundError(
                    f"Whisper transcript JSON not found: {self._explicit_path}"
                )
            return self._explicit_path

        audio = Path(audio_path)
        candidates = (
            audio.with_suffix(".whisper.json"),
            audio.with_suffix(".json"),
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"No Whisper JSON sidecar found next to {audio}. "
            f"Checked: {', '.join(str(c) for c in candidates)}"
        )


class FasterWhisperTranscriber:
    """Optional live TranscriberPort backed by faster-whisper when installed."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._model: Any = None

    def transcribe(self, audio_path: str) -> tuple[TranscriptSegment, ...]:
        """Run local faster-whisper transcription with word_timestamps=True."""
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install optional extra with "
                "`pip install -e \".[whisper]\"` or pass a Whisper verbose JSON file."
            ) from exc

        if self._model is None:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )

        raw_segments, _info = self._model.transcribe(
            audio_path,
            language=self._language,
            word_timestamps=True,
            vad_filter=False,
        )

        results: list[TranscriptSegment] = []
        for idx, seg in enumerate(raw_segments):
            words = tuple(
                WordTimestamp(
                    word=str(w.word).strip(),
                    start_sec=max(0.0, float(w.start)),
                    end_sec=max(float(w.start), float(w.end)),
                    confidence=float(getattr(w, "probability", 1.0)),
                )
                for w in (seg.words or [])
                if str(w.word).strip()
            )
            results.append(
                TranscriptSegment(
                    segment_id=idx,
                    start_sec=max(0.0, float(seg.start)),
                    end_sec=max(float(seg.start), float(seg.end)),
                    text=str(seg.text).strip(),
                    words=words,
                    avg_logprob=getattr(seg, "avg_logprob", None),
                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                )
            )
        return tuple(results)
