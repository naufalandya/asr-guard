# Security Policy

## Supported Versions

Security fixes are maintained on the latest `0.1.x` release line targeting Python 3.13+.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities, redaction bypasses, or parser crashes on untrusted audio/JSON inputs.

Report suspected vulnerabilities privately via GitHub Security Advisories for this repository (or contact the repository maintainers directly) with:

1. Affected component (e.g., `SpokenPiiDetector`, `WavAudioProcessor`, `WhisperJsonTranscriber`, `AudioInjectionGuard`).
2. Minimal reproduction steps or synthetic test payload (do not include real customer audio or PII).
3. Impact assessment and suggested remediation if available.

Maintainers aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Security Model & Operational Guidance

`asr-guard` is a deterministic defense-in-depth component for voice and ASR pipelines. Keep the following boundaries in mind when deploying it:

- **Original audio handling:** `redact` writes a new output WAV file and does not securely wipe the input WAV. Ensure raw pre-redaction recordings are stored in restricted ephemeral storage and purged according to your retention policy once redaction succeeds.
- **Audit reports contain detected PII:** `AudioAuditReport.pii_spans` records `raw_text` and `normalized_value` to support compliance verification and debugging. Restrict access to `--json-out` artifacts or strip those fields before forwarding reports to general logging or analytics pipelines.
- **Timestamp alignment risk:** Physical PCM overwriting relies on upstream Whisper word timestamps. When processing transcripts that lack word-level alignment (triggering linear interpolation), increase `--pad-ms` and verify redacted spans on representative call audio.
- **Prompt-injection defense in depth:** `AudioInjectionGuard` catches known bilingual override, exfiltration, and CRM/summarizer hijack patterns deterministically, but rule-based guards cannot stop every novel adversarial paraphrase. Pair `asr-guard` with strict downstream LLM tool-call authorization, least-privilege CRM actions, and human-in-the-loop approval for sensitive state changes.
- **Optional `faster-whisper` weights:** When `--use-faster-whisper` is enabled, model downloads and execution occur via `faster-whisper` / CTranslate2; pin trusted model revisions in production environments.
