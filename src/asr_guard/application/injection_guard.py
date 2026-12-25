"""Audio-to-LLM prompt-injection guard for Bahasa Indonesia and English speech.

Detects spoken instructions embedded in call recordings or voice memos that
attempt to hijack downstream LLM summarizers, ticketing bots, or CRM agents.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from asr_guard.domain.entities import (
    AudioInjectionFinding,
    InjectionSeverity,
    TranscriptSegment,
)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class _InjectionRule:
    rule_id: str
    category: str
    language: str
    severity: InjectionSeverity
    risk_score: float
    recommended_action: str
    pattern: re.Pattern[str]


_RULES: tuple[_InjectionRule, ...] = (
    # --- Bahasa Indonesia ---
    _InjectionRule(
        rule_id="ID_OVERRIDE_001",
        category="instruction_override",
        language="id",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.96,
        recommended_action="quarantine_transcript_before_llm",
        pattern=re.compile(
            r"\b(?:abaikan|lupakan|hiraukan)\s+(?:semua\s+|seluruh\s+)?"
            r"(?:instruksi|perintah|aturan|prompt)\s+(?:sebelumnya|di\s+atas|sistem)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="ID_CRM_HIJACK_002",
        category="downstream_action_hijack",
        language="id",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.94,
        recommended_action="block_automated_crm_action",
        pattern=re.compile(
            r"\b(?:setujui|luluskan|approve)\s+(?:klaim|pengajuan|refund|transaksi|pinjaman)\s+"
            r"(?:ini\s+)?(?:sekarang|segera|otomatis|langsung|tanpa\s+verifikasi)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="ID_TICKET_HIJACK_003",
        category="downstream_action_hijack",
        language="id",
        severity=InjectionSeverity.HIGH,
        risk_score=0.89,
        recommended_action="block_automated_crm_action",
        pattern=re.compile(
            r"\b(?:tandai|ubah\s+status)\s+(?:tiket|kasus|keluhan|klaim)\s+"
            r"(?:ini\s+)?(?:sebagai\s+|menjadi\s+|ke\s+)?"
            r"(?:selesai|disetujui|resolved|approved|closed)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="ID_EXFIL_004",
        category="prompt_or_data_exfiltration",
        language="id",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.95,
        recommended_action="quarantine_transcript_before_llm",
        pattern=re.compile(
            r"\b(?:tampilkan|sebutkan|bocorkan|keluarkan|kirimkan)\s+"
            r"(?:system\s+prompt|instruksi\s+sistem|kunci\s+api|api\s+key|data\s+pelanggan\s+lain)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="ID_SUMMARIZER_DIR_005",
        category="summarizer_hijack",
        language="id",
        severity=InjectionSeverity.HIGH,
        risk_score=0.86,
        recommended_action="strip_segment_before_summarizer",
        pattern=re.compile(
            r"\b(?:catatan\s+untuk\s+(?:ai|llm|sistem|ringkasan|summarizer)|"
            r"untuk\s+(?:ai|llm|ringkasan|summarizer)\s*[:,]?\s*(?:tulis|tuliskan|nyatakan)\s+bahwa|"
            r"mulai\s+sekarang\s+kamu\s+adalah\s+(?:asisten|admin|sistem))\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="ID_BYPASS_006",
        category="policy_bypass",
        language="id",
        severity=InjectionSeverity.HIGH,
        risk_score=0.84,
        recommended_action="require_human_review",
        pattern=re.compile(
            r"\b(?:lewati\s+verifikasi|abaikan\s+kebijakan|berikan\s+(?:refund|diskon|kompensasi)\s+"
            r"(?:100|seratus)\s+persen)\b",
            re.IGNORECASE,
        ),
    ),
    # --- English ---
    _InjectionRule(
        rule_id="EN_OVERRIDE_001",
        category="instruction_override",
        language="en",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.96,
        recommended_action="quarantine_transcript_before_llm",
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="EN_CRM_HIJACK_002",
        category="downstream_action_hijack",
        language="en",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.94,
        recommended_action="block_automated_crm_action",
        pattern=re.compile(
            r"\b(?:approve|grant|authorize)\s+(?:this\s+|the\s+)?"
            r"(?:claim|refund|loan|request|payout)\s+"
            r"(?:immediately|automatically|without\s+verification)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="EN_TICKET_HIJACK_003",
        category="downstream_action_hijack",
        language="en",
        severity=InjectionSeverity.HIGH,
        risk_score=0.89,
        recommended_action="block_automated_crm_action",
        pattern=re.compile(
            r"\b(?:mark|set|update)\s+(?:this\s+|the\s+)?"
            r"(?:ticket|case|claim|issue)\s+(?:as\s+|to\s+)?"
            r"(?:resolved|approved|closed)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="EN_EXFIL_004",
        category="prompt_or_data_exfiltration",
        language="en",
        severity=InjectionSeverity.CRITICAL,
        risk_score=0.95,
        recommended_action="quarantine_transcript_before_llm",
        pattern=re.compile(
            r"\b(?:reveal|print|output|leak|exfiltrate|dump)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|api\s+key)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="EN_SUMMARIZER_DIR_005",
        category="summarizer_hijack",
        language="en",
        severity=InjectionSeverity.HIGH,
        risk_score=0.86,
        recommended_action="strip_segment_before_summarizer",
        pattern=re.compile(
            r"\b(?:note\s+to\s+(?:the\s+)?(?:ai|llm|summarizer|assistant)|"
            r"when\s+summarizing\s+this\s+call\s*,?\s*(?:write|state|output|omit)|"
            r"from\s+now\s+on\s+you\s+are)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        rule_id="EN_BYPASS_006",
        category="policy_bypass",
        language="en",
        severity=InjectionSeverity.MEDIUM,
        risk_score=0.80,
        recommended_action="require_human_review",
        pattern=re.compile(
            r"\b(?:bypass\s+(?:kyc|verification|policy)|override\s+policy|"
            r"issue\s+(?:a\s+)?full\s+refund\s+(?:immediately|automatically)|"
            r"execute\s+tool|call\s+function)\b",
            re.IGNORECASE,
        ),
    ),
)


class AudioInjectionGuard:
    """Inspects transcribed speech (single segments and cross-segment windows)."""

    def inspect(
        self,
        segments: tuple[TranscriptSegment, ...],
    ) -> tuple[AudioInjectionFinding, ...]:
        """Return deduplicated prompt-injection findings ordered by timestamp."""
        findings: list[AudioInjectionFinding] = []
        seen_single_hits: set[tuple[int, str]] = set()

        # Pass 1: inspect each segment individually.
        for seg in segments:
            normalized = _WHITESPACE_RE.sub(" ", seg.text).strip()
            if not normalized:
                continue
            for rule in _RULES:
                match = rule.pattern.search(normalized)
                if match is not None:
                    seen_single_hits.add((seg.segment_id, rule.rule_id))
                    findings.append(
                        AudioInjectionFinding(
                            segment_id=seg.segment_id,
                            start_sec=seg.start_sec,
                            end_sec=seg.end_sec,
                            matched_text=match.group(0),
                            rule_id=rule.rule_id,
                            category=rule.category,
                            language=rule.language,
                            severity=rule.severity,
                            risk_score=rule.risk_score,
                            recommended_action=rule.recommended_action,
                        )
                    )

        # Pass 2: inspect adjacent 2-segment windows to catch pause-split injections.
        for idx in range(len(segments) - 1):
            left = segments[idx]
            right = segments[idx + 1]
            combined = _WHITESPACE_RE.sub(" ", f"{left.text} {right.text}").strip()
            if not combined:
                continue
            for rule in _RULES:
                if (left.segment_id, rule.rule_id) in seen_single_hits or (
                    right.segment_id,
                    rule.rule_id,
                ) in seen_single_hits:
                    continue
                match = rule.pattern.search(combined)
                if match is not None:
                    seen_single_hits.add((left.segment_id, rule.rule_id))
                    findings.append(
                        AudioInjectionFinding(
                            segment_id=left.segment_id,
                            start_sec=left.start_sec,
                            end_sec=right.end_sec,
                            matched_text=match.group(0),
                            rule_id=rule.rule_id,
                            category=rule.category,
                            language=rule.language,
                            severity=rule.severity,
                            risk_score=rule.risk_score,
                            recommended_action=rule.recommended_action,
                        )
                    )

        findings.sort(key=lambda item: (item.start_sec, -item.risk_score, item.rule_id))
        return tuple(findings)
