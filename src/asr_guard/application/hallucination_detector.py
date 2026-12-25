"""ASR / Whisper hallucination and silence-drift detector.

Combines real acoustic energy/VAD metrics from PCM audio windows with
text-level zlib compression ratio, n-gram repetition loops, speaking-rate
anomalies, and curated Whisper phantom phrases.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import zlib

from asr_guard.domain.entities import (
    AudioWindowMetrics,
    HallucinationFinding,
    HallucinationReason,
    TranscriptSegment,
)

_NON_WORD_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

# Well-documented Whisper YouTube/caption hallucination artifacts (ID + EN).
WHISPER_PHANTOM_PHRASES: tuple[str, ...] = (
    # Bahasa Indonesia
    "terima kasih sudah menonton",
    "terima kasih telah menonton",
    "terima kasih banyak sudah menonton",
    "jangan lupa subscribe",
    "jangan lupa like comment dan subscribe",
    "like comment dan subscribe",
    "sampai jumpa di video selanjutnya",
    "sampai jumpa di video berikutnya",
    "selamat menonton",
    "subtitle oleh",
    "terjemahan oleh",
    "subscribe channel",
    # English
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "don't forget to subscribe",
    "dont forget to subscribe",
    "subtitles by",
    "captions by",
    "transcribed by",
    "amara org",
    "mbc news",
    "see you in the next video",
)


@dataclass(frozen=True, slots=True)
class HallucinationConfig:
    """Configurable detection thresholds for ASR hallucination checks."""

    silence_rms_dbfs: float = -40.0
    deep_silence_rms_dbfs: float = -44.0
    silence_voiced_ratio: float = 0.15
    deep_silence_voiced_ratio: float = 0.10
    no_speech_prob_threshold: float = 0.75
    compression_ratio_threshold: float = 2.2
    min_compression_chars: int = 32
    max_chars_per_sec: float = 32.0
    min_rate_check_chars: int = 18
    min_unigram_repeats: int = 4
    min_ngram_repeats: int = 3
    max_ngram_size: int = 6


class HallucinationDetector:
    """Detects Whisper/ASR silence hallucinations, loops, and burst artifacts."""

    def __init__(self, config: HallucinationConfig | None = None) -> None:
        self._config = config or HallucinationConfig()

    def analyze(
        self,
        segments: tuple[TranscriptSegment, ...],
        window_metrics: tuple[AudioWindowMetrics, ...],
    ) -> tuple[HallucinationFinding, ...]:
        """Evaluate every transcript segment against its acoustic window metrics."""
        if len(segments) != len(window_metrics):
            raise ValueError(
                "segments and window_metrics must have identical lengths: "
                f"{len(segments)} != {len(window_metrics)}"
            )

        findings: list[HallucinationFinding] = []
        for segment, metrics in zip(segments, window_metrics, strict=True):
            finding = self._evaluate_segment(segment, metrics)
            if finding is not None:
                findings.append(finding)
        return tuple(findings)

    def _evaluate_segment(
        self,
        segment: TranscriptSegment,
        metrics: AudioWindowMetrics,
    ) -> HallucinationFinding | None:
        raw_text = segment.text.strip()
        if not raw_text:
            return None

        normalized = self._normalize_text(raw_text)
        tokens = normalized.split()
        compact_len = len(normalized.replace(" ", ""))
        duration = max(segment.duration_sec, 0.05)

        compression_ratio = self._compute_compression_ratio(raw_text)
        chars_per_sec = round(compact_len / duration, 2)
        repeated_ngram = self._find_repetition_loop(tokens)

        reasons: list[HallucinationReason] = []
        score = 0.0

        is_low_energy = (
            metrics.is_mostly_silent
            or metrics.rms_dbfs <= self._config.silence_rms_dbfs
            or metrics.voiced_frame_ratio <= self._config.silence_voiced_ratio
            or (
                segment.no_speech_prob is not None
                and segment.no_speech_prob >= self._config.no_speech_prob_threshold
            )
        )
        is_deep_silence = (
            metrics.rms_dbfs <= self._config.deep_silence_rms_dbfs
            and metrics.voiced_frame_ratio <= self._config.deep_silence_voiced_ratio
        )

        # 1. Known Whisper phantom phrase appearing over silent/low-energy audio.
        if is_low_energy and self._matches_phantom_phrase(normalized):
            reasons.append(HallucinationReason.SILENCE_PHANTOM_PHRASE)
            score += 0.65

        # 2. Non-trivial text emitted during deep acoustic silence.
        if is_deep_silence and (compact_len >= 10 or len(tokens) >= 3):
            reasons.append(HallucinationReason.SILENCE_ENERGY_DRIFT)
            score += 0.45

        # 3. Consecutive n-gram repetition loop.
        if repeated_ngram is not None:
            reasons.append(HallucinationReason.REPETITION_LOOP)
            score += 0.55

        # 4. High zlib compression ratio (Whisper decoding loop heuristic).
        if (
            len(raw_text) >= self._config.min_compression_chars
            and compression_ratio >= self._config.compression_ratio_threshold
        ):
            reasons.append(HallucinationReason.HIGH_COMPRESSION_RATIO)
            score += 0.45

        # 5. Physically implausible speaking rate burst.
        if (
            compact_len >= self._config.min_rate_check_chars
            and chars_per_sec >= self._config.max_chars_per_sec
        ):
            reasons.append(HallucinationReason.ABNORMAL_SPEAKING_RATE)
            score += 0.40

        if not reasons:
            return None

        return HallucinationFinding(
            segment_id=segment.segment_id,
            start_sec=segment.start_sec,
            end_sec=segment.end_sec,
            text=raw_text,
            reasons=tuple(reasons),
            rms_dbfs=round(metrics.rms_dbfs, 2),
            voiced_frame_ratio=round(metrics.voiced_frame_ratio, 3),
            compression_ratio=round(compression_ratio, 3),
            chars_per_sec=chars_per_sec,
            repeated_ngram=repeated_ngram,
            severity_score=round(min(1.0, score), 3),
        )

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower().replace("'", "")
        cleaned = _NON_WORD_RE.sub(" ", lowered)
        return _WHITESPACE_RE.sub(" ", cleaned).strip()

    @staticmethod
    def _compute_compression_ratio(text: str) -> float:
        encoded = text.encode("utf-8")
        if not encoded:
            return 1.0
        compressed = zlib.compress(encoded)
        return len(encoded) / max(len(compressed), 1)

    @staticmethod
    def _matches_phantom_phrase(normalized_text: str) -> bool:
        return any(phrase in normalized_text for phrase in WHISPER_PHANTOM_PHRASES)

    def _find_repetition_loop(self, tokens: list[str]) -> str | None:
        total = len(tokens)
        if total < self._config.min_unigram_repeats:
            return None

        # Check multi-word loops first (more informative than single words).
        max_n = min(self._config.max_ngram_size, total // self._config.min_ngram_repeats)
        for n in range(max_n, 0, -1):
            min_reps = (
                self._config.min_unigram_repeats
                if n == 1
                else self._config.min_ngram_repeats
            )
            limit = total - n * min_reps + 1
            for idx in range(max(0, limit)):
                gram = tokens[idx : idx + n]
                reps = 1
                pos = idx + n
                while pos + n <= total and tokens[pos : pos + n] == gram:
                    reps += 1
                    pos += n
                if reps >= min_reps:
                    return " ".join(gram)
        return None
