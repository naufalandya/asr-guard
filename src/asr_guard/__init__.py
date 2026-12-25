"""ASR-Guard: Audio PII waveform redactor, Whisper hallucination detector & audio prompt-injection guard."""

from asr_guard.domain.entities import (
    AudioAuditReport,
    AudioInjectionFinding,
    AudioPiiSpan,
    AudioWindowMetrics,
    HallucinationFinding,
    HallucinationReason,
    InjectionSeverity,
    PiiEntityType,
    RedactionMode,
    RedactionSummary,
    TranscriptSegment,
    WavMetadata,
    WordTimestamp,
)

__all__ = [
    "AudioAuditReport",
    "AudioInjectionFinding",
    "AudioPiiSpan",
    "AudioWindowMetrics",
    "HallucinationFinding",
    "HallucinationReason",
    "InjectionSeverity",
    "PiiEntityType",
    "RedactionMode",
    "RedactionSummary",
    "TranscriptSegment",
    "WavMetadata",
    "WordTimestamp",
]
__version__ = "0.1.0"
