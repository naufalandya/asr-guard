"""Tests for Whisper hallucination, silence-drift, compression ratio, and loop detection."""

from __future__ import annotations

from asr_guard.application.hallucination_detector import HallucinationDetector
from asr_guard.domain.entities import (
    AudioWindowMetrics,
    HallucinationReason,
    TranscriptSegment,
)


def _silent_metrics(start: float, end: float) -> AudioWindowMetrics:
    return AudioWindowMetrics(
        start_sec=start,
        end_sec=end,
        rms_dbfs=-71.5,
        peak_dbfs=-58.0,
        zero_crossing_rate=0.02,
        voiced_frame_ratio=0.0,
        is_mostly_silent=True,
    )


def _voiced_metrics(start: float, end: float) -> AudioWindowMetrics:
    return AudioWindowMetrics(
        start_sec=start,
        end_sec=end,
        rms_dbfs=-18.2,
        peak_dbfs=-7.5,
        zero_crossing_rate=0.08,
        voiced_frame_ratio=0.92,
        is_mostly_silent=False,
    )


def test_whisper_silence_phantom_phrases_flagged_while_voiced_speech_passes() -> None:
    detector = HallucinationDetector()
    segments = (
        TranscriptSegment(0, 0.0, 2.5, "Halo terima kasih sudah menghubungi kami hari ini"),
        TranscriptSegment(1, 2.5, 5.0, "Terima kasih sudah menonton.", no_speech_prob=0.92),
        TranscriptSegment(2, 5.0, 7.5, "Thanks for watching. Please subscribe.", no_speech_prob=0.95),
        TranscriptSegment(3, 7.5, 10.0, "Thanks for watching our product walkthrough earlier"),
    )
    metrics = (
        _voiced_metrics(0.0, 2.5),
        _silent_metrics(2.5, 5.0),
        _silent_metrics(5.0, 7.5),
        _voiced_metrics(7.5, 10.0),
    )

    findings = detector.analyze(segments, metrics)
    assert [f.segment_id for f in findings] == [1, 2]
    assert HallucinationReason.SILENCE_PHANTOM_PHRASE in findings[0].reasons
    assert HallucinationReason.SILENCE_ENERGY_DRIFT in findings[0].reasons
    assert HallucinationReason.SILENCE_PHANTOM_PHRASE in findings[1].reasons


def test_repetition_loop_and_high_compression_ratio_detection() -> None:
    detector = HallucinationDetector()
    loop_seg = TranscriptSegment(
        segment_id=0,
        start_sec=0.0,
        end_sec=4.0,
        text="mohon tunggu sebentar mohon tunggu sebentar mohon tunggu sebentar mohon tunggu sebentar",
    )
    findings = detector.analyze((loop_seg,), (_voiced_metrics(0.0, 4.0),))
    assert len(findings) == 1
    f = findings[0]
    assert HallucinationReason.REPETITION_LOOP in f.reasons
    assert HallucinationReason.HIGH_COMPRESSION_RATIO in f.reasons
    assert f.repeated_ngram == "mohon tunggu sebentar"
    assert f.compression_ratio >= 2.2


def test_abnormal_speaking_rate_burst_detection() -> None:
    detector = HallucinationDetector()
    burst_seg = TranscriptSegment(
        segment_id=0,
        start_sec=1.0,
        end_sec=1.6,
        text="pelanggan mengonfirmasi pembaruan paket jaringan seluler prabayar aktif hari ini",
    )
    findings = detector.analyze((burst_seg,), (_voiced_metrics(1.0, 1.6),))
    assert len(findings) == 1
    assert HallucinationReason.ABNORMAL_SPEAKING_RATE in findings[0].reasons
    assert findings[0].chars_per_sec > 32.0
