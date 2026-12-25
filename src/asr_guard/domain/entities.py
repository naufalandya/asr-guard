"""Pure domain entities and value objects for ASR-Guard.

Strictly zero external I/O, filesystem, or NumPy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RedactionMode(StrEnum):
    """Acoustic replacement signal written over sensitive PCM windows."""

    BEEP_1KHZ = "beep_1khz"
    SILENCE = "silence"
    PINK_NOISE = "pink_noise"


class PiiEntityType(StrEnum):
    """Supported spoken and formatted PII entity classes."""

    NIK = "nik"
    MSISDN = "msisdn"
    OTP = "otp"
    CREDIT_CARD = "credit_card"
    EMAIL = "email"
    BANK_ACCOUNT = "bank_account"


class HallucinationReason(StrEnum):
    """Signals indicating ASR / Whisper hallucination or silence drift."""

    SILENCE_PHANTOM_PHRASE = "silence_phantom_phrase"
    SILENCE_ENERGY_DRIFT = "silence_energy_drift"
    REPETITION_LOOP = "repetition_loop"
    HIGH_COMPRESSION_RATIO = "high_compression_ratio"
    ABNORMAL_SPEAKING_RATE = "abnormal_speaking_rate"


class InjectionSeverity(StrEnum):
    """Risk severity of a spoken audio-to-LLM prompt-injection finding."""

    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class WordTimestamp:
    """Single word emitted by an ASR engine with word-level boundaries."""

    word: str
    start_sec: float
    end_sec: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.start_sec < 0.0:
            raise ValueError(f"start_sec must be >= 0.0, got {self.start_sec}")
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be >= start_sec ({self.start_sec})"
            )


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """Contiguous ASR segment containing text and optional word timestamps."""

    segment_id: int
    start_sec: float
    end_sec: float
    text: str
    words: tuple[WordTimestamp, ...] = ()
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    def __post_init__(self) -> None:
        if self.start_sec < 0.0:
            raise ValueError(f"start_sec must be >= 0.0, got {self.start_sec}")
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be >= start_sec ({self.start_sec})"
            )

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(frozen=True, slots=True)
class AudioWindowMetrics:
    """Acoustic energy and VAD statistics measured over a PCM time window."""

    start_sec: float
    end_sec: float
    rms_dbfs: float
    peak_dbfs: float
    zero_crossing_rate: float
    voiced_frame_ratio: float
    is_mostly_silent: bool


@dataclass(frozen=True, slots=True)
class AudioPiiSpan:
    """Detected spoken or formatted PII span aligned to audio timestamps."""

    entity_type: PiiEntityType
    raw_text: str
    normalized_value: str
    masked_label: str
    start_sec: float
    end_sec: float
    padded_start_sec: float
    padded_end_sec: float
    word_indices: tuple[int, ...]
    segment_id: int | None = None
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class HallucinationFinding:
    """Detected ASR hallucination combining waveform energy and text signals."""

    segment_id: int
    start_sec: float
    end_sec: float
    text: str
    reasons: tuple[HallucinationReason, ...]
    rms_dbfs: float
    voiced_frame_ratio: float
    compression_ratio: float
    chars_per_sec: float
    repeated_ngram: str | None = None
    severity_score: float = 0.0


@dataclass(frozen=True, slots=True)
class AudioInjectionFinding:
    """Detected spoken prompt-injection attempt targeting downstream LLMs."""

    segment_id: int
    start_sec: float
    end_sec: float
    matched_text: str
    rule_id: str
    category: str
    language: str
    severity: InjectionSeverity
    risk_score: float
    recommended_action: str


@dataclass(frozen=True, slots=True)
class WavMetadata:
    """Header metadata for an uncompressed PCM WAV recording."""

    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_count: int
    duration_sec: float


@dataclass(frozen=True, slots=True)
class RedactionSummary:
    """Execution metrics from physically overwriting PCM audio intervals."""

    mode: RedactionMode
    pad_ms: float
    spans_redacted: int
    merged_intervals_count: int
    total_redacted_sec: float
    output_wav_path: str | None = None


@dataclass(frozen=True, slots=True)
class AudioAuditReport:
    """End-to-end security and reliability report for an audio recording."""

    source_audio_path: str
    metadata: WavMetadata
    segments_analyzed: int
    pii_spans: tuple[AudioPiiSpan, ...]
    hallucinations: tuple[HallucinationFinding, ...]
    injections: tuple[AudioInjectionFinding, ...]
    redacted_transcript: str
    redaction_summary: RedactionSummary | None
    overall_risk_level: str
    passed_security_gates: bool
    processing_ms: float
