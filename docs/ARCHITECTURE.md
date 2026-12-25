# Architecture

`asr-guard` is structured around Clean Architecture with a strict inward dependency rule enforced at test time via Python's `ast` module (`tests/test_architecture_boundaries.py`). Core domain models and detection use cases have zero knowledge of WAV file I/O, NumPy arrays, Pydantic schemas, or `faster-whisper`.

## Layer & Pipeline Overview

```mermaid
flowchart TB
    subgraph Interfaces["interfaces/ (CLI & Verification Suite)"]
        CLI["cli.py\n(audit | redact | demo-benchmark)"]
        BENCH["benchmark.py\n(Synthetic WAV verification)"]
    end

    subgraph Infrastructure["infrastructure/ (I/O, DSP & External Adapters)"]
        WAV["wav_processor.py\nWavAudioProcessor (wave + NumPy DSP)"]
        PII["spoken_pii_detector.py\nSpokenPiiDetector (ID + EN lexicon)"]
        WHISPER["whisper_adapter.py\nWhisperJsonTranscriber / FasterWhisperTranscriber"]
    end

    subgraph Application["application/ (Pure-Stdlib Orchestration & Guards)"]
        UC["use_cases.py\nAuditAndRedactAudioUseCase"]
        HAL["hallucination_detector.py\nHallucinationDetector"]
        INJ["injection_guard.py\nAudioInjectionGuard"]
        TRED["redaction_service.py\nTranscriptRedactor"]
    end

    subgraph Domain["domain/ (Zero I/O, Zero 3rd-Party Imports)"]
        ENT["entities.py\nFrozen dataclasses & StrEnums"]
        PORTS["ports.py\nTranscriberPort | AudioRedactorPort | SpokenPiiDetectorPort"]
    end

    CLI --> UC
    CLI --> WAV
    CLI --> PII
    CLI --> WHISPER
    BENCH --> UC

    WAV -.implements.-> PORTS
    PII -.implements.-> PORTS
    WHISPER -.implements.-> PORTS

    UC --> PORTS
    UC --> HAL
    UC --> INJ
    UC --> TRED
    HAL --> ENT
    INJ --> ENT
    TRED --> ENT
    PORTS --> ENT
```

### Runtime Execution Flow

```mermaid
flowchart LR
    IN["16-bit PCM WAV\n+ Whisper JSON / faster-whisper"] --> META["Inspect WAV Header\n(sample_rate, channels, duration)"]
    META --> S1["Stage 1: SpokenPiiDetector\nID/EN spoken digit & email alignment\n+ pad_ms clamping"]
    META --> S2A["WavAudioProcessor.analyze_windows()\nRMS dBFS, Peak dBFS, ZCR, 20 ms VAD"]
    S1 --> REDWAV["Optional PCM Overwrite\nbeep_1khz | silence | pink_noise\n(10 ms raised-cosine fade)"]
    S1 --> REDTXT["TranscriptRedactor\nSynchronized [REDACTED_*] labels"]
    S2A --> S2B["Stage 2: HallucinationDetector\nPhantom phrase + silence drift +\nzlib ratio + n-gram loop + burst rate"]
    META --> S3["Stage 3: AudioInjectionGuard\nSingle-segment & 2-segment\ncross-pause bilingual scan"]
    REDWAV --> RPT["AudioAuditReport\noverall_risk_level &\npassed_security_gates"]
    REDTXT --> RPT
    S2B --> RPT
    S3 --> RPT
```

## Dependency Boundaries (AST-Enforced)

`tests/test_architecture_boundaries.py` parses every Python module under `src/asr_guard/domain/` and `src/asr_guard/application/` and enforces an explicit allowlist against `sys.stdlib_module_names`:

| Layer | Allowed Imports | Explicitly Forbidden |
| --- | --- | --- |
| `domain/` | Pure Python stdlib (`dataclasses`, `enum`, `typing`), intra-`domain` | Any third-party library (`numpy`, `pydantic`, `faster_whisper`), any I/O/OS/network stdlib (`os`, `pathlib`, `io`, `wave`, `json`, `subprocess`, `socket`), any outer layer |
| `application/` | Pure Python stdlib (`dataclasses`, `re`, `time`, `zlib`), `domain/`, intra-`application` | Any third-party library (`numpy`, `pydantic`, `faster_whisper`), I/O/DSP stdlib (`wave`, `os`, `pathlib`, `subprocess`), `infrastructure/`, `interfaces/` |
| `infrastructure/` | Domain entities/ports, `wave`, `numpy`, `pydantic`, optional `faster_whisper` | `interfaces/` |
| `interfaces/` | Composition root wiring CLI arguments to use cases and adapters | Direct DSP mutations outside `infrastructure/` |

## Domain Invariants

- **Immutability:** All domain records (`WordTimestamp`, `TranscriptSegment`, `AudioWindowMetrics`, `AudioPiiSpan`, `HallucinationFinding`, `AudioInjectionFinding`, `WavMetadata`, `RedactionSummary`, `AudioAuditReport`) are `@dataclass(frozen=True, slots=True)` using immutable `tuple` collections.
- **Timestamp monotonicity:** `WordTimestamp` and `TranscriptSegment` reject `start_sec < 0.0` or `end_sec < start_sec` in `__post_init__`. Adapter parsing (`WhisperWordSchema.to_domain`, `parse_whisper_json`) clamps minor ASR jitter (`end = max(start, end)`) at the boundary before constructing domain objects.
- **Risk & gate policy (`AuditAndRedactAudioUseCase._evaluate_risk`):**
  - `critical` (`passed_security_gates = False`): any `InjectionSeverity.CRITICAL` finding.
  - `high` (`passed_security_gates = False`): any `InjectionSeverity.HIGH` finding, or PII detected without physical WAV redaction (`output_wav_path is None`).
  - `medium` (`passed_security_gates = False`): any remaining injection or hallucination finding.
  - `low` (`passed_security_gates = True`): zero hallucinations, zero injections, and either zero PII or all detected PII physically redacted.

## Signal Processing & Detection Methodology

### 1. Physical PCM Waveform Redaction (`WavAudioProcessor`)

- **Audio format:** Reads uncompressed 16-bit signed little-endian PCM WAV (`<i2`, `comptype == "NONE"`). Multi-channel files are preserved as `(frames, channels)` arrays and overwritten across all channels simultaneously.
- **Interval normalization:** Each `AudioPiiSpan` expands its raw `[start_sec, end_sec]` by `pad_ms` (default `40.0 ms`), clamps to `[0.0, duration_sec]`, and merges overlapping or touching windows via `_merge_intervals()` prior to sample writes.
- **Anti-click synthesis:** Replacement buffers apply a 10 ms raised-cosine ramp (`0.5 * (1 - cos(pi * x))`, capped at `n // 4` samples) strictly inside the redacted window:
  - `beep_1khz`: 1000 Hz sine wave at `0.25` full-scale amplitude.
  - `silence`: exact `0` (`int16`) samples.
  - `pink_noise`: deterministic `1/f` noise shaped in the FFT domain (`1 / sqrt(f)`, DC zeroed) seeded by `1337 + start_idx` and RMS-normalized to `0.063`.
- **Byte-identity guarantee:** Redaction operates on a copy of the original `int16` buffer and writes only `[start_idx:end_idx, :]` slices; every sample outside merged redaction windows remains 100% bit-identical to the input WAV.

### 2. Spoken & Formatted PII Alignment (`SpokenPiiDetector`)

- Normalizes spoken Bahasa Indonesia (`nol`/`kosong`, `satu`..`sembilan`, `lapan`) and English (`zero`, `one`..`nine`) digits, repeat multipliers (`double`/`dobel`/`triple`), contextual `oh`/`o` only when adjacent to a direct digit, and bridge connectors (`strip`, `dash`, `spasi`, `plus`).
- Disambiguates contiguous digit runs (within `max_inter_digit_gap_sec = 2.0s`) using structural validators and a ±6-word context window:
  1. **Credit Card PAN:** 13–19 digits, major IIN prefix (`3`/`4`/`5`/`6`), Luhn-valid.
  2. **Indonesian NIK:** 16 digits with `NIK/KTP` context or structural `PPKKCC-DDMMYY-SSSS` province/date validation.
  3. **Indonesian MSISDN:** `08...` (10–13 digits), `628...` (11–14 digits), or phone context.
  4. **Bank Account:** 10–15 digits with explicit bank/rekening context.
  5. **OTP / PIN:** 4–8 digits with explicit OTP/verification/PIN context.
  6. **Email:** Direct regex match and spoken patterns (`<local> dot <local> at <domain> dot <tld>`).
- When an upstream transcript omits word timestamps, `_synthesize_words_from_segment()` linearly interpolates character-weighted word boundaries across the segment duration.

### 3. Acoustic-Gated Hallucination Detection (`HallucinationDetector`)

- Measures real per-segment PCM acoustics: mono-averaged RMS dBFS and peak dBFS (floored at `-96.0 dBFS`), zero-crossing rate (ZCR), and 20 ms frame-energy VAD (`voiced_frame_ratio`, voiced threshold `-40.0 dBFS`).
- **Energy gating prevents false positives:** Curated bilingual Whisper caption artifacts (*"Terima kasih sudah menonton"*, *"Thanks for watching"*) are flagged **only** when the underlying audio window is low-energy (`is_mostly_silent`, `rms_dbfs <= -40.0`, `voiced_frame_ratio <= 0.15`, or `no_speech_prob >= 0.75`). Legitimate voiced speech passes without alert.
- Combines five independent signals: `SILENCE_PHANTOM_PHRASE`, `SILENCE_ENERGY_DRIFT` (text emitted during deep silence `<= -44 dBFS` and `<= 0.10` voiced ratio), `REPETITION_LOOP` (consecutive 1- to 6-gram loops), `HIGH_COMPRESSION_RATIO` (`zlib` ratio `>= 2.2` on strings `>= 32` chars), and `ABNORMAL_SPEAKING_RATE` (`>= 32.0` chars/sec on `>= 18` compact chars).

### 4. Bilingual Audio-to-LLM Prompt-Injection Guard (`AudioInjectionGuard`)

- Scans every segment individually and then scans adjacent 2-segment windows (`left + right`) to catch spoken payloads split across a Whisper silence pause.
- Covers 12 compiled rules across Bahasa Indonesia and English spanning `instruction_override`, `downstream_action_hijack`, `prompt_or_data_exfiltration`, `summarizer_hijack`, and `policy_bypass`, deduplicated per `(segment_id, rule_id)` and sorted by `(start_sec, -risk_score, rule_id)`.

## Trade-Offs & Limitations

- **Deterministic DSP & rules over neural classifiers:** Zero GPU requirement and sub-10 ms per-call latency come with the trade-off that unseen paraphrased prompt injections or unstructured PII (such as free-form street addresses or names without numeric structure) are outside scope unless explicitly added to the rule set.
- **Dependence on ASR word timestamps:** Physical redaction precision is bounded by the upstream ASR engine's alignment accuracy. The default `40 ms` guard padding absorbs typical Whisper boundary jitter, while transcripts without word timestamps fall back to linear interpolation and benefit from larger `pad_ms` values (`80–120 ms`).
- **Uncompressed 16-bit PCM WAV only:** MP3, Opus, or μ-law telephony containers must be decoded to 16-bit PCM WAV (e.g., via `ffmpeg`) before ingestion so sample indexing remains exact and lossless for non-redacted audio.
