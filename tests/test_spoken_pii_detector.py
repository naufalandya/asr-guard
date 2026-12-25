"""Tests for spoken Indonesian & English digit/PII normalization and timestamp alignment."""

from __future__ import annotations

from asr_guard.domain.entities import PiiEntityType, TranscriptSegment, WordTimestamp
from asr_guard.infrastructure.spoken_pii_detector import SpokenPiiDetector


def _make_timed_segment(segment_id: int, text: str, start: float = 0.0, step: float = 0.25) -> TranscriptSegment:
    tokens = text.split()
    words = tuple(
        WordTimestamp(
            word=tok,
            start_sec=round(start + idx * step, 4),
            end_sec=round(start + (idx + 1) * step - 0.01, 4),
            confidence=0.95,
        )
        for idx, tok in enumerate(tokens)
    )
    end = words[-1].end_sec if words else start + 0.5
    return TranscriptSegment(
        segment_id=segment_id,
        start_sec=start,
        end_sec=end,
        text=text,
        words=words,
    )


def test_spoken_indonesian_nik_msisdn_and_otp_timestamp_mapping() -> None:
    detector = SpokenPiiDetector()
    seg_nik = _make_timed_segment(
        0,
        "NIK saya tiga dua tujuh satu nol empat satu lima nol delapan sembilan dua nol nol nol satu terima kasih",
        start=1.0,
    )
    seg_hp = _make_timed_segment(
        1,
        "Nomor HP nol delapan satu dua tiga empat lima enam tujuh delapan sembilan nol",
        start=8.0,
    )
    seg_otp = _make_timed_segment(
        2,
        "Kode OTP verifikasi saya delapan empat sembilan dua kosong satu",
        start=14.0,
    )

    spans = detector.detect((seg_nik, seg_hp, seg_otp), pad_ms=40.0, audio_duration_sec=20.0)
    assert len(spans) == 3

    nik, msisdn, otp = spans
    assert nik.entity_type == PiiEntityType.NIK
    assert nik.normalized_value == "3271041508920001"
    assert nik.start_sec == seg_nik.words[2].start_sec
    assert nik.end_sec == seg_nik.words[17].end_sec
    assert abs(nik.padded_start_sec - (nik.start_sec - 0.04)) < 1e-4

    assert msisdn.entity_type == PiiEntityType.MSISDN
    assert msisdn.normalized_value == "081234567890"
    assert msisdn.start_sec == seg_hp.words[2].start_sec
    assert msisdn.end_sec == seg_hp.words[13].end_sec

    assert otp.entity_type == PiiEntityType.OTP
    assert otp.normalized_value == "849201"
    assert otp.masked_label == "[REDACTED_OTP]"


def test_spoken_english_credit_card_double_digit_and_contextual_oh() -> None:
    detector = SpokenPiiDetector()
    seg_card = _make_timed_segment(
        0,
        "My card is four five three two zero one five one one two eight three zero three double six",
        start=0.5,
    )
    seg_otp = _make_timed_segment(
        1,
        "My verification code is seven three oh one four two",
        start=6.0,
    )

    spans = detector.detect((seg_card, seg_otp), pad_ms=50.0)
    assert len(spans) == 2

    card, otp = spans
    assert card.entity_type == PiiEntityType.CREDIT_CARD
    assert card.normalized_value == "4532015112830366"
    assert otp.entity_type == PiiEntityType.OTP
    assert otp.normalized_value == "730142"


def test_spoken_and_formatted_email_detection() -> None:
    detector = SpokenPiiDetector()
    seg = _make_timed_segment(
        0,
        "Kirim faktur ke budi dot santoso at gmail dot com atau admin@contoh.co.id ya",
        start=0.0,
    )
    spans = detector.detect((seg,), pad_ms=30.0)
    assert len(spans) == 2
    assert all(s.entity_type == PiiEntityType.EMAIL for s in spans)
    assert {s.normalized_value for s in spans} == {
        "budi.santoso@gmail.com",
        "admin@contoh.co.id",
    }


def test_non_sensitive_numbers_do_not_trigger_false_positives() -> None:
    detector = SpokenPiiDetector()
    seg = _make_timed_segment(
        0,
        "Saya beli tiga paket kuota pada tahun 2025 pukul empat belas",
        start=0.0,
    )
    spans = detector.detect((seg,))
    assert spans == ()


def test_segment_without_word_timestamps_interpolates_bounds() -> None:
    detector = SpokenPiiDetector()
    seg = TranscriptSegment(
        segment_id=0,
        start_sec=2.0,
        end_sec=6.0,
        text="Nomor saya 081234567890 terima kasih",
        words=(),
    )
    spans = detector.detect((seg,), pad_ms=40.0, audio_duration_sec=10.0)
    assert len(spans) == 1
    assert spans[0].entity_type == PiiEntityType.MSISDN
    assert spans[0].normalized_value == "081234567890"
    assert 2.0 <= spans[0].start_sec < spans[0].end_sec <= 6.0
    assert spans[0].word_indices == ()
