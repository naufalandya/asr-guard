"""Domain port protocols defining boundaries between core logic and adapters."""

from __future__ import annotations

from typing import Protocol

from asr_guard.domain.entities import (
    AudioPiiSpan,
    AudioWindowMetrics,
    RedactionMode,
    RedactionSummary,
    TranscriptSegment,
    WavMetadata,
)


class TranscriberPort(Protocol):
    """Produces word-timestamped transcript segments from an audio source."""

    def transcribe(self, audio_path: str) -> tuple[TranscriptSegment, ...]:
        """Return ordered transcript segments with optional word timestamps."""
        ...


class AudioRedactorPort(Protocol):
    """Performs acoustic window inspection and physical PCM waveform redaction."""

    def inspect_metadata(self, audio_path: str) -> WavMetadata:
        """Read header metadata for a WAV recording."""
        ...

    def analyze_windows(
        self,
        audio_path: str,
        windows: tuple[tuple[float, float], ...],
    ) -> tuple[AudioWindowMetrics, ...]:
        """Measure RMS/VAD acoustic features for each (start_sec, end_sec) window."""
        ...

    def redact_audio(
        self,
        input_wav_path: str,
        output_wav_path: str,
        spans: tuple[AudioPiiSpan, ...],
        mode: RedactionMode = RedactionMode.BEEP_1KHZ,
        pad_ms: float = 40.0,
    ) -> RedactionSummary:
        """Overwrite sensitive intervals in PCM audio and write output WAV."""
        ...


class SpokenPiiDetectorPort(Protocol):
    """Detects spoken and formatted PII spans aligned to word timestamps."""

    def detect(
        self,
        segments: tuple[TranscriptSegment, ...],
        pad_ms: float = 40.0,
        audio_duration_sec: float | None = None,
    ) -> tuple[AudioPiiSpan, ...]:
        """Return detected PII spans ordered by start timestamp."""
        ...
