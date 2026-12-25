"""16-bit PCM WAV reader/writer, NumPy RMS/VAD analyzer, waveform redactor, and synthetic test generator."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

from asr_guard.domain.entities import (
    AudioPiiSpan,
    AudioWindowMetrics,
    RedactionMode,
    RedactionSummary,
    WavMetadata,
)

_INT16_MAX = 32767.0
_INT16_NORM = 32768.0
_SILENCE_FLOOR_DBFS = -96.0


def _read_pcm16_wav(audio_path: str | Path) -> tuple[np.ndarray, WavMetadata]:
    """Read an uncompressed 16-bit signed PCM WAV into a (frames, channels) int16 array."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frame_count = wf.getnframes()
        comp_type = wf.getcomptype()
        raw_bytes = wf.readframes(frame_count)

    if comp_type != "NONE":
        raise ValueError(f"Compressed WAV not supported (comptype={comp_type})")
    if sample_width != 2:
        raise ValueError(
            f"Only 16-bit PCM WAV is supported, got {sample_width * 8}-bit ({sample_width} bytes)"
        )
    if sample_rate <= 0 or channels <= 0:
        raise ValueError(
            f"Invalid WAV header: sample_rate={sample_rate}, channels={channels}"
        )

    samples = np.frombuffer(raw_bytes, dtype="<i2")
    expected_samples = frame_count * channels
    if samples.size != expected_samples:
        frame_count = samples.size // channels
        samples = samples[: frame_count * channels]

    pcm = samples.reshape((frame_count, channels))
    metadata = WavMetadata(
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frame_count=frame_count,
        duration_sec=round(frame_count / sample_rate, 6),
    )
    return pcm, metadata


def _write_pcm16_wav(
    output_path: str | Path,
    pcm: np.ndarray,
    sample_rate: int,
) -> None:
    """Write a (frames, channels) int16 array to an uncompressed 16-bit PCM WAV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(pcm, dtype="<i2")
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    channels = arr.shape[1]

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(arr, dtype="<i2").tobytes())


def _apply_raised_cosine_envelope(
    signal: np.ndarray,
    sample_rate: int,
    fade_ms: float = 10.0,
) -> np.ndarray:
    """Apply smooth anti-click fade-in and fade-out strictly inside the buffer."""
    n = signal.shape[0]
    if n < 4:
        return signal

    fade_samples = min(int(round(sample_rate * (fade_ms / 1000.0))), n // 4)
    if fade_samples <= 1:
        return signal

    out = signal.copy()
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)))
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def _generate_beep_1khz(
    num_samples: int,
    sample_rate: int,
    frequency_hz: float = 1000.0,
    amplitude: float = 0.25,
) -> np.ndarray:
    """Generate a smooth 1000 Hz sine beep with raised-cosine anti-click envelope."""
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    tone = amplitude * np.sin(2.0 * np.pi * frequency_hz * t)
    return _apply_raised_cosine_envelope(tone, sample_rate, fade_ms=10.0)


def _generate_pink_noise(
    num_samples: int,
    sample_rate: int,
    target_rms: float = 0.063,
    seed: int = 1337,
) -> np.ndarray:
    """Generate deterministic 1/f pink noise via spectral shaping with smooth envelope."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / float(sample_rate))

    scale = np.ones_like(freqs)
    scale[0] = 0.0  # remove DC offset
    nonzero = freqs > 0.0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])

    pink = np.fft.irfft(spectrum * scale, n=num_samples)
    rms = float(np.sqrt(np.mean(pink * pink)))
    if rms > 1e-12:
        pink = pink * (target_rms / rms)
    pink = np.clip(pink, -0.95, 0.95)
    return _apply_raised_cosine_envelope(pink, sample_rate, fade_ms=10.0)


def _merge_intervals(
    intervals: list[tuple[float, float]],
    duration_sec: float,
) -> list[tuple[float, float]]:
    """Clamp intervals to [0, duration_sec] and merge overlapping/touching ranges."""
    cleaned: list[tuple[float, float]] = []
    for start_s, end_s in intervals:
        clamped_start = max(0.0, min(start_s, duration_sec))
        clamped_end = max(0.0, min(end_s, duration_sec))
        if clamped_end > clamped_start:
            cleaned.append((clamped_start, clamped_end))

    if not cleaned:
        return []

    cleaned.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for start_s, end_s in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start_s <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_s))
        else:
            merged.append((start_s, end_s))
    return merged


def measure_dominant_frequency_hz(
    wav_path: str | Path,
    start_sec: float,
    end_sec: float,
) -> float:
    """Compute dominant spectral peak frequency (Hz) in a WAV time window via Hann FFT."""
    pcm, meta = _read_pcm16_wav(wav_path)
    start_idx = max(0, min(int(round(start_sec * meta.sample_rate)), meta.frame_count))
    end_idx = max(start_idx, min(int(round(end_sec * meta.sample_rate)), meta.frame_count))
    if end_idx - start_idx < 8:
        return 0.0

    mono = pcm[start_idx:end_idx].astype(np.float64).mean(axis=1) / _INT16_NORM
    mono = mono - np.mean(mono)
    if float(np.max(np.abs(mono))) < 1e-7:
        return 0.0

    windowed = mono * np.hanning(mono.size)
    # Zero-pad to at least 4x length for crisp frequency bin resolution.
    n_fft = 1 << int(np.ceil(np.log2(max(mono.size * 4, 4096))))
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(meta.sample_rate))
    peak_idx = int(np.argmax(mag))
    return float(freqs[peak_idx])


class WavAudioProcessor:
    """Implements AudioRedactorPort using standard library wave + pure NumPy DSP."""

    def __init__(
        self,
        voiced_frame_rms_dbfs: float = -40.0,
        silence_rms_dbfs: float = -42.0,
        silence_voiced_ratio: float = 0.12,
        frame_ms: float = 20.0,
    ) -> None:
        self._voiced_frame_rms_linear = 10.0 ** (voiced_frame_rms_dbfs / 20.0)
        self._silence_rms_dbfs = silence_rms_dbfs
        self._silence_voiced_ratio = silence_voiced_ratio
        self._frame_ms = frame_ms

    def inspect_metadata(self, audio_path: str) -> WavMetadata:
        """Read header metadata for a 16-bit PCM WAV file."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"WAV file not found: {path}")
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frame_count = wf.getnframes()
        return WavMetadata(
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=sample_width,
            frame_count=frame_count,
            duration_sec=round(frame_count / float(sample_rate), 6),
        )

    def analyze_windows(
        self,
        audio_path: str,
        windows: tuple[tuple[float, float], ...],
    ) -> tuple[AudioWindowMetrics, ...]:
        """Compute RMS dBFS, peak dBFS, ZCR, and energy-VAD ratio per audio window."""
        pcm, meta = _read_pcm16_wav(audio_path)
        mono = pcm.astype(np.float64).mean(axis=1) / _INT16_NORM
        frame_len = max(1, int(round(meta.sample_rate * (self._frame_ms / 1000.0))))

        results: list[AudioWindowMetrics] = []
        for start_sec, end_sec in windows:
            start_idx = max(
                0, min(int(round(start_sec * meta.sample_rate)), meta.frame_count)
            )
            end_idx = max(
                start_idx, min(int(round(end_sec * meta.sample_rate)), meta.frame_count)
            )
            segment_audio = mono[start_idx:end_idx]

            if segment_audio.size == 0:
                results.append(
                    AudioWindowMetrics(
                        start_sec=start_sec,
                        end_sec=end_sec,
                        rms_dbfs=_SILENCE_FLOOR_DBFS,
                        peak_dbfs=_SILENCE_FLOOR_DBFS,
                        zero_crossing_rate=0.0,
                        voiced_frame_ratio=0.0,
                        is_mostly_silent=True,
                    )
                )
                continue

            rms = float(np.sqrt(np.mean(segment_audio * segment_audio)))
            peak = float(np.max(np.abs(segment_audio)))
            rms_dbfs = (
                _SILENCE_FLOOR_DBFS
                if rms <= 1e-6
                else max(_SILENCE_FLOOR_DBFS, float(20.0 * np.log10(rms)))
            )
            peak_dbfs = (
                _SILENCE_FLOOR_DBFS
                if peak <= 1e-6
                else max(_SILENCE_FLOOR_DBFS, float(20.0 * np.log10(peak)))
            )

            if segment_audio.size > 1:
                non_neg = segment_audio >= 0.0
                zcr = float(np.mean(non_neg[:-1] != non_neg[1:]))
            else:
                zcr = 0.0

            voiced_ratio = self._compute_voiced_frame_ratio(segment_audio, frame_len)
            is_silent = (
                rms_dbfs < self._silence_rms_dbfs
                or voiced_ratio < self._silence_voiced_ratio
            )

            results.append(
                AudioWindowMetrics(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    rms_dbfs=round(rms_dbfs, 2),
                    peak_dbfs=round(peak_dbfs, 2),
                    zero_crossing_rate=round(zcr, 4),
                    voiced_frame_ratio=round(voiced_ratio, 4),
                    is_mostly_silent=is_silent,
                )
            )

        return tuple(results)

    def _compute_voiced_frame_ratio(
        self,
        mono_slice: np.ndarray,
        frame_len: int,
    ) -> float:
        total = mono_slice.size
        if total < frame_len:
            rms = float(np.sqrt(np.mean(mono_slice * mono_slice)))
            return 1.0 if rms >= self._voiced_frame_rms_linear else 0.0

        num_frames = total // frame_len
        framed = mono_slice[: num_frames * frame_len].reshape((num_frames, frame_len))
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
        voiced_count = int(np.sum(frame_rms >= self._voiced_frame_rms_linear))
        return voiced_count / float(num_frames)

    def redact_audio(
        self,
        input_wav_path: str,
        output_wav_path: str,
        spans: tuple[AudioPiiSpan, ...],
        mode: RedactionMode = RedactionMode.BEEP_1KHZ,
        pad_ms: float = 40.0,
    ) -> RedactionSummary:
        """Physically overwrite PCM samples over PII intervals, keeping all other samples byte-identical."""
        pcm, meta = _read_pcm16_wav(input_wav_path)
        redacted = pcm.copy()

        raw_intervals = [
            (span.padded_start_sec, span.padded_end_sec) for span in spans
        ]
        merged_intervals = _merge_intervals(raw_intervals, meta.duration_sec)

        total_redacted_sec = 0.0
        for start_s, end_s in merged_intervals:
            start_idx = max(
                0, min(int(round(start_s * meta.sample_rate)), meta.frame_count)
            )
            end_idx = max(
                start_idx, min(int(round(end_s * meta.sample_rate)), meta.frame_count)
            )
            n = end_idx - start_idx
            if n <= 0:
                continue

            if mode == RedactionMode.BEEP_1KHZ:
                sig = _generate_beep_1khz(n, meta.sample_rate)
            elif mode == RedactionMode.SILENCE:
                sig = np.zeros(n, dtype=np.float64)
            elif mode == RedactionMode.PINK_NOISE:
                sig = _generate_pink_noise(n, meta.sample_rate, seed=1337 + start_idx)
            else:
                raise ValueError(f"Unsupported RedactionMode: {mode}")

            quantized = np.clip(np.round(sig * _INT16_MAX), -32768, 32767).astype("<i2")
            redacted[start_idx:end_idx, :] = quantized[:, np.newaxis]
            total_redacted_sec += n / float(meta.sample_rate)

        _write_pcm16_wav(output_wav_path, redacted, meta.sample_rate)
        return RedactionSummary(
            mode=mode,
            pad_ms=pad_ms,
            spans_redacted=len(spans),
            merged_intervals_count=len(merged_intervals),
            total_redacted_sec=round(total_redacted_sec, 4),
            output_wav_path=str(output_wav_path),
        )


class SyntheticAudioBuilder:
    """Deterministic NumPy generator for realistic multi-segment test/benchmark WAV files."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        seed: int = 42,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._rng = np.random.default_rng(seed)
        self._chunks: list[np.ndarray] = []

    @property
    def duration_sec(self) -> float:
        total_frames = sum(chunk.shape[0] for chunk in self._chunks)
        return total_frames / float(self._sample_rate)

    def add_speech(
        self,
        duration_sec: float,
        fundamental_hz: float = 175.0,
        rms_dbfs: float = -18.0,
    ) -> tuple[float, float]:
        """Append a speech-like formant harmonic burst with syllabic amplitude modulation."""
        start_sec = self.duration_sec
        n = max(1, int(round(duration_sec * self._sample_rate)))
        t = np.arange(n, dtype=np.float64) / float(self._sample_rate)

        # Voiced harmonic stack (fundamental + formant-like harmonics well away from 1000 Hz).
        pitch_contour = fundamental_hz * (1.0 + 0.04 * np.sin(2.0 * np.pi * 1.3 * t))
        phase = 2.0 * np.pi * np.cumsum(pitch_contour) / float(self._sample_rate)
        voiced = (
            0.55 * np.sin(phase)
            + 0.30 * np.sin(2.0 * phase)
            + 0.18 * np.sin(3.0 * phase)
            + 0.09 * np.sin(4.0 * phase)
            + 0.03 * self._rng.standard_normal(n)
        )
        # Syllabic modulation (~4 Hz) so amplitude varies realistically like human speech.
        syllable_env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.2 * t)
        sig = voiced * syllable_env
        sig = _apply_raised_cosine_envelope(sig, self._sample_rate, fade_ms=15.0)

        target_rms = 10.0 ** (rms_dbfs / 20.0)
        current_rms = float(np.sqrt(np.mean(sig * sig)))
        if current_rms > 1e-12:
            sig = sig * (target_rms / current_rms)

        self._append_mono_signal(sig)
        return round(start_sec, 4), round(self.duration_sec, 4)

    def add_silence(
        self,
        duration_sec: float,
        noise_floor_dbfs: float | None = -70.0,
    ) -> tuple[float, float]:
        """Append digital silence or ultra-low comfort room tone."""
        start_sec = self.duration_sec
        n = max(1, int(round(duration_sec * self._sample_rate)))
        if noise_floor_dbfs is None:
            sig = np.zeros(n, dtype=np.float64)
        else:
            rms = 10.0 ** (noise_floor_dbfs / 20.0)
            sig = self._rng.standard_normal(n) * rms
        self._append_mono_signal(sig)
        return round(start_sec, 4), round(self.duration_sec, 4)

    def _append_mono_signal(self, mono: np.ndarray) -> None:
        clipped = np.clip(mono, -0.98, 0.98)
        quantized = np.clip(np.round(clipped * _INT16_MAX), -32768, 32767).astype("<i2")
        multi = np.repeat(quantized[:, np.newaxis], self._channels, axis=1)
        self._chunks.append(multi)

    def write(self, output_path: str | Path) -> WavMetadata:
        """Write assembled waveform to a 16-bit PCM WAV file."""
        if self._chunks:
            pcm = np.vstack(self._chunks)
        else:
            pcm = np.zeros((0, self._channels), dtype="<i2")
        _write_pcm16_wav(output_path, pcm, self._sample_rate)
        return WavMetadata(
            sample_rate=self._sample_rate,
            channels=self._channels,
            sample_width_bytes=2,
            frame_count=pcm.shape[0],
            duration_sec=round(pcm.shape[0] / float(self._sample_rate), 6),
        )
