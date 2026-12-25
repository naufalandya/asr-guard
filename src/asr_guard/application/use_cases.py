"""Primary orchestration use case for auditing and redacting audio recordings."""

from __future__ import annotations

import time

from asr_guard.application.hallucination_detector import HallucinationDetector
from asr_guard.application.injection_guard import AudioInjectionGuard
from asr_guard.application.redaction_service import TranscriptRedactor
from asr_guard.domain.entities import (
    AudioAuditReport,
    AudioInjectionFinding,
    HallucinationFinding,
    InjectionSeverity,
    RedactionMode,
    RedactionSummary,
    TranscriptSegment,
)
from asr_guard.domain.ports import (
    AudioRedactorPort,
    SpokenPiiDetectorPort,
    TranscriberPort,
)


class AuditAndRedactAudioUseCase:
    """Runs the 3-stage ASR-Guard security & reliability pipeline on a WAV file.

    Stages:
      1. Audio-level spoken & formatted PII detection + optional PCM waveform redaction.
      2. Waveform energy/VAD + text-level Whisper hallucination & silence-drift detection.
      3. Bilingual (Indonesian + English) audio-to-LLM prompt-injection inspection.
    """

    def __init__(
        self,
        audio_redactor: AudioRedactorPort,
        pii_detector: SpokenPiiDetectorPort,
        hallucination_detector: HallucinationDetector | None = None,
        injection_guard: AudioInjectionGuard | None = None,
        transcript_redactor: TranscriptRedactor | None = None,
        transcriber: TranscriberPort | None = None,
    ) -> None:
        self._audio_redactor = audio_redactor
        self._pii_detector = pii_detector
        self._hallucination_detector = hallucination_detector or HallucinationDetector()
        self._injection_guard = injection_guard or AudioInjectionGuard()
        self._transcript_redactor = transcript_redactor or TranscriptRedactor()
        self._transcriber = transcriber

    def execute(
        self,
        audio_path: str,
        segments: tuple[TranscriptSegment, ...] | None = None,
        output_wav_path: str | None = None,
        redaction_mode: RedactionMode = RedactionMode.BEEP_1KHZ,
        pad_ms: float = 40.0,
    ) -> AudioAuditReport:
        """Audit an audio recording and optionally write a physically redacted WAV."""
        t0 = time.perf_counter()

        metadata = self._audio_redactor.inspect_metadata(audio_path)

        if segments is None:
            if self._transcriber is None:
                raise ValueError(
                    "Either 'segments' must be supplied or a 'transcriber' must be configured."
                )
            resolved_segments = self._transcriber.transcribe(audio_path)
        else:
            resolved_segments = tuple(segments)

        # Stage 1: Spoken & formatted PII span detection aligned to timestamps.
        pii_spans = self._pii_detector.detect(
            resolved_segments,
            pad_ms=pad_ms,
            audio_duration_sec=metadata.duration_sec,
        )

        # Stage 2: Acoustic energy/VAD window analysis + hallucination detection.
        windows = tuple((seg.start_sec, seg.end_sec) for seg in resolved_segments)
        window_metrics = self._audio_redactor.analyze_windows(audio_path, windows)
        hallucinations = self._hallucination_detector.analyze(
            resolved_segments, window_metrics
        )

        # Stage 3: Audio-to-LLM prompt-injection guard.
        injections = self._injection_guard.inspect(resolved_segments)

        # Optional physical waveform redaction of detected PII spans.
        redaction_summary: RedactionSummary | None = None
        if output_wav_path is not None:
            redaction_summary = self._audio_redactor.redact_audio(
                input_wav_path=audio_path,
                output_wav_path=output_wav_path,
                spans=pii_spans,
                mode=redaction_mode,
                pad_ms=pad_ms,
            )

        redacted_transcript = self._transcript_redactor.redact(
            resolved_segments, pii_spans
        )

        overall_risk_level, passed_gates = self._evaluate_risk(
            pii_count=len(pii_spans),
            pii_was_redacted=redaction_summary is not None,
            hallucinations=hallucinations,
            injections=injections,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AudioAuditReport(
            source_audio_path=audio_path,
            metadata=metadata,
            segments_analyzed=len(resolved_segments),
            pii_spans=pii_spans,
            hallucinations=hallucinations,
            injections=injections,
            redacted_transcript=redacted_transcript,
            redaction_summary=redaction_summary,
            overall_risk_level=overall_risk_level,
            passed_security_gates=passed_gates,
            processing_ms=elapsed_ms,
        )

    @staticmethod
    def _evaluate_risk(
        pii_count: int,
        pii_was_redacted: bool,
        hallucinations: tuple[HallucinationFinding, ...],
        injections: tuple[AudioInjectionFinding, ...],
    ) -> tuple[str, bool]:
        has_critical_injection = any(
            item.severity == InjectionSeverity.CRITICAL for item in injections
        )
        has_high_injection = any(
            item.severity == InjectionSeverity.HIGH for item in injections
        )
        unredacted_pii = pii_count > 0 and not pii_was_redacted

        if has_critical_injection:
            return "critical", False
        if has_high_injection or unredacted_pii:
            return "high", False
        if injections or hallucinations:
            return "medium", False
        return "low", True
