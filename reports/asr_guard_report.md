# ASR-Guard Verification Benchmark Report

- **Runtime**: Python `3.13.14` / NumPy `2.4.2`
- **Corpus**: `7` synthetic 16 kHz PCM WAV scenarios (`67.2s` total audio, mono & stereo)
- **Throughput**: `226.82 ms` wall time | Real-Time Factor `0.00338` (`202.52 ms` per audio minute)

## Detection Quality Summary

| Stage | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spoken & Formatted PII | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Whisper Hallucination & Silence-Drift | 5 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Bilingual Audio Prompt-Injection | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

## Physical PCM Waveform Redaction Verification

| Check | Measured Result |
| --- | --- |
| 1000 Hz Beep Spans Verified via Hann FFT | `4` spans |
| Measured Mean / Max Error from 1000.0 Hz | `1000.0 Hz` (`±0.0 Hz`) |
| Silence Mode Max Abs PCM Sample | `0` across `3` spans |
| Non-Redacted PCM Samples Byte-Identical | `323,734 / 323,734` (`100.0%`) |

## Scenario Breakdown

| Scenario | Duration (s) | Ch | PII | Hallucinations | Injections | Risk | Gate Pass | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `clean_id_support_call` | 5.60 | 1 | 0 | 0 | 0 | `low` | `True` | 1.71 |
| `spoken_id_pii_beep_1khz` | 15.20 | 1 | 3 | 0 | 0 | `low` | `True` | 10.39 |
| `spoken_en_pii_silence_and_pink` | 12.80 | 1 | 3 | 0 | 0 | `low` | `True` | 5.44 |
| `whisper_silence_hallucinations` | 9.30 | 1 | 0 | 2 | 0 | `medium` | `False` | 2.83 |
| `whisper_loop_and_rate_burst` | 4.30 | 1 | 0 | 2 | 0 | `medium` | `False` | 2.02 |
| `bilingual_audio_prompt_injection` | 10.30 | 1 | 0 | 0 | 6 | `critical` | `False` | 2.07 |
| `combined_stereo_call_center` | 9.70 | 2 | 1 | 1 | 1 | `high` | `False` | 10.05 |
