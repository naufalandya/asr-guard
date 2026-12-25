"""Physical WAV PCM waveform redaction, FFT verification, and VAD acoustic tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asr_guard.domain.entities import AudioPiiSpan, PiiEntityType, RedactionMode
from asr_guard.infrastructure.wav_processor import (
    SyntheticAudioBuilder,
    WavAudioProcessor,
    _read_pcm16_wav,
    measure_dominant_frequency_hz,
)


def _make_span(start_sec: float, end_sec: float) -> AudioPiiSpan:
    return AudioPiiSpan(
        entity_type=PiiEntityType.OTP,
        raw_text="849201",
        normalized_value="849201",
        masked_label="[REDACTED_OTP]",
        start_sec=start_sec,
        end_sec=end_sec,
        padded_start_sec=start_sec,
        padded_end_sec=end_sec,
        word_indices=(0,),
        segment_id=0,
    )


def test_beep_1khz_redaction_produces_1000hz_tone_and_preserves_unredacted_bytes(
    tmp_path: Path,
) -> None:
    builder = SyntheticAudioBuilder(sample_rate=16000, channels=1, seed=11)
    builder.add_speech(1.5, fundamental_hz=175.0, rms_dbfs=-18.0)
    builder.add_speech(1.0, fundamental_hz=210.0, rms_dbfs=-18.0)
    builder.add_speech(1.5, fundamental_hz=165.0, rms_dbfs=-18.0)

    src_wav = tmp_path / "input.wav"
    out_wav = tmp_path / "redacted_beep.wav"
    builder.write(src_wav)

    # Confirm original window is NOT 1000 Hz before redaction.
    orig_peak_hz = measure_dominant_frequency_hz(src_wav, 1.5, 2.5)
    assert abs(orig_peak_hz - 1000.0) > 100.0

    processor = WavAudioProcessor()
    span = _make_span(1.5, 2.5)
    summary = processor.redact_audio(
        str(src_wav),
        str(out_wav),
        spans=(span,),
        mode=RedactionMode.BEEP_1KHZ,
        pad_ms=0.0,
    )

    assert summary.mode == RedactionMode.BEEP_1KHZ
    assert summary.spans_redacted == 1
    assert summary.merged_intervals_count == 1
    assert abs(summary.total_redacted_sec - 1.0) < 1e-3

    # FFT verification: redacted window must peak tightly at 1000 Hz.
    redacted_peak_hz = measure_dominant_frequency_hz(out_wav, 1.5, 2.5)
    assert abs(redacted_peak_hz - 1000.0) < 2.0, f"Expected ~1000 Hz, got {redacted_peak_hz} Hz"

    # Anti-click envelope verification: boundary sample starts near zero.
    orig_pcm, meta = _read_pcm16_wav(src_wav)
    red_pcm, _ = _read_pcm16_wav(out_wav)
    s_idx = int(round(1.5 * meta.sample_rate))
    e_idx = int(round(2.5 * meta.sample_rate))
    assert abs(int(red_pcm[s_idx, 0])) <= 10
    assert abs(int(red_pcm[e_idx - 1, 0])) <= 10

    # Byte-identity verification: all samples outside [s_idx, e_idx) must match exactly.
    assert np.array_equal(orig_pcm[:s_idx], red_pcm[:s_idx])
    assert np.array_equal(orig_pcm[e_idx:], red_pcm[e_idx:])


def test_silence_and_pink_noise_modes_and_byte_identity(tmp_path: Path) -> None:
    builder = SyntheticAudioBuilder(sample_rate=16000, channels=1, seed=22)
    builder.add_speech(3.0, fundamental_hz=180.0, rms_dbfs=-18.0)
    src_wav = tmp_path / "call.wav"
    sil_wav = tmp_path / "call_sil.wav"
    pink_wav = tmp_path / "call_pink.wav"
    builder.write(src_wav)

    processor = WavAudioProcessor()
    span = _make_span(0.8, 1.8)
    processor.redact_audio(str(src_wav), str(sil_wav), (span,), mode=RedactionMode.SILENCE)
    processor.redact_audio(str(src_wav), str(pink_wav), (span,), mode=RedactionMode.PINK_NOISE)

    orig_pcm, meta = _read_pcm16_wav(src_wav)
    sil_pcm, _ = _read_pcm16_wav(sil_wav)
    pink_pcm, _ = _read_pcm16_wav(pink_wav)

    s_idx = int(round(0.8 * meta.sample_rate))
    e_idx = int(round(1.8 * meta.sample_rate))

    # SILENCE mode: exact zero samples inside redacted window.
    assert int(np.max(np.abs(sil_pcm[s_idx:e_idx]))) == 0
    assert np.array_equal(orig_pcm[:s_idx], sil_pcm[:s_idx])
    assert np.array_equal(orig_pcm[e_idx:], sil_pcm[e_idx:])

    # PINK_NOISE mode: non-zero broadband energy, distinct from original speech, unredacted untouched.
    pink_slice = pink_pcm[s_idx:e_idx].astype(np.float64) / 32768.0
    pink_rms = float(np.sqrt(np.mean(pink_slice * pink_slice)))
    assert 0.03 < pink_rms < 0.12
    assert not np.array_equal(orig_pcm[s_idx:e_idx], pink_pcm[s_idx:e_idx])
    assert np.array_equal(orig_pcm[:s_idx], pink_pcm[:s_idx])
    assert np.array_equal(orig_pcm[e_idx:], pink_pcm[e_idx:])


def test_stereo_wav_redaction_and_overlapping_interval_merging(tmp_path: Path) -> None:
    builder = SyntheticAudioBuilder(sample_rate=16000, channels=2, seed=33)
    builder.add_speech(3.0, fundamental_hz=170.0, rms_dbfs=-18.0)
    src_wav = tmp_path / "stereo.wav"
    out_wav = tmp_path / "stereo_red.wav"
    builder.write(src_wav)

    processor = WavAudioProcessor()
    overlapping_spans = (_make_span(0.5, 1.2), _make_span(1.0, 1.7))
    summary = processor.redact_audio(
        str(src_wav),
        str(out_wav),
        overlapping_spans,
        mode=RedactionMode.BEEP_1KHZ,
    )

    assert summary.spans_redacted == 2
    assert summary.merged_intervals_count == 1
    assert abs(summary.total_redacted_sec - 1.2) < 1e-3

    orig_pcm, meta = _read_pcm16_wav(src_wav)
    red_pcm, red_meta = _read_pcm16_wav(out_wav)
    assert red_meta.channels == 2
    s_idx = int(round(0.5 * meta.sample_rate))
    e_idx = int(round(1.7 * meta.sample_rate))
    assert np.array_equal(orig_pcm[:s_idx], red_pcm[:s_idx])
    assert np.array_equal(orig_pcm[e_idx:], red_pcm[e_idx:])
    assert abs(measure_dominant_frequency_hz(out_wav, 0.5, 1.7) - 1000.0) < 2.0


def test_acoustic_window_vad_separates_voiced_speech_from_silence(tmp_path: Path) -> None:
    builder = SyntheticAudioBuilder(sample_rate=16000, channels=1, seed=44)
    w_speech = builder.add_speech(1.5, fundamental_hz=185.0, rms_dbfs=-18.0)
    w_silence = builder.add_silence(1.5, noise_floor_dbfs=-72.0)
    wav_path = tmp_path / "vad.wav"
    builder.write(wav_path)

    processor = WavAudioProcessor()
    metrics = processor.analyze_windows(str(wav_path), (w_speech, w_silence))
    assert len(metrics) == 2

    speech_m, silence_m = metrics
    assert speech_m.rms_dbfs > -24.0
    assert speech_m.voiced_frame_ratio > 0.80
    assert speech_m.is_mostly_silent is False

    assert silence_m.rms_dbfs < -60.0
    assert silence_m.voiced_frame_ratio < 0.05
    assert silence_m.is_mostly_silent is True
