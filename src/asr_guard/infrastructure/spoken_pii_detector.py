"""Spoken Indonesian & English PII detector with word-level timestamp alignment.

Normalizes spoken digit words ("tiga dua tujuh satu...", "nol delapan...",
"three two seven one...", "double eight") and formatted numeric/email tokens
into exact audio intervals for physical waveform redaction.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from asr_guard.domain.entities import (
    AudioPiiSpan,
    PiiEntityType,
    TranscriptSegment,
    WordTimestamp,
)

# Bahasa Indonesia & English single-digit spoken lexicon.
_SPOKEN_DIGITS: dict[str, str] = {
    # Indonesian
    "nol": "0",
    "kosong": "0",
    "satu": "1",
    "dua": "2",
    "tiga": "3",
    "empat": "4",
    "lima": "5",
    "enam": "6",
    "tujuh": "7",
    "delapan": "8",
    "lapan": "8",
    "sembilan": "9",
    # English
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_CONTEXTUAL_ZERO_WORDS: frozenset[str] = frozenset({"oh", "o"})
_REPEAT_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "dobel": 2,
    "triple": 3,
}
_DIGIT_BRIDGE_WORDS: frozenset[str] = frozenset(
    {"strip", "dash", "hyphen", "spasi", "space", "plus", "koma"}
)

_NIK_CONTEXT: frozenset[str] = frozenset(
    {"nik", "ktp", "ektp", "identitas", "penduduk", "kependudukan", "national"}
)
_CARD_CONTEXT: frozenset[str] = frozenset(
    {"kartu", "kredit", "debit", "card", "credit", "visa", "mastercard", "pan", "pembayaran"}
)
_OTP_CONTEXT: frozenset[str] = frozenset(
    {"otp", "kode", "verifikasi", "pin", "code", "verification", "passcode", "token", "rahasia", "sms"}
)
_PHONE_CONTEXT: frozenset[str] = frozenset(
    {"hp", "handphone", "telepon", "telpon", "nomor", "wa", "whatsapp", "phone", "mobile", "msisdn", "cell"}
)
_BANK_CONTEXT: frozenset[str] = frozenset(
    {"rekening", "rek", "account", "bca", "mandiri", "bri", "bni", "bsi", "cimb", "bank", "transfer", "iban"}
)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_SPOKEN_AT_WORDS: frozenset[str] = frozenset({"at", "et"})
_SPOKEN_DOT_WORDS: frozenset[str] = frozenset({"dot", "titik"})
_KNOWN_TLDS: frozenset[str] = frozenset(
    {"com", "id", "co", "org", "net", "io", "gov", "edu", "ai", "my"}
)
_OUTER_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'()\[\]{}<>]+|[\s.,;:!?\"'()\[\]{}<>]+$")
_DIGIT_CLEAN_RE = re.compile(r"[\s\-._()+]+")


@dataclass(frozen=True, slots=True)
class _DigitAtom:
    digits: str
    word_indices: tuple[int, ...]
    start_sec: float
    end_sec: float
    raw_words: tuple[str, ...]
    confidence: float


def _clean_token(word: str) -> str:
    return _OUTER_PUNCT_RE.sub("", word.strip()).lower()


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 13:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _looks_like_nik(digits: str) -> bool:
    """Structural check for 16-digit Indonesian NIK (PPKKCC-DDMMYY-SSSS)."""
    if len(digits) != 16 or not digits.isdigit():
        return False
    province = int(digits[0:2])
    day = int(digits[6:8])
    month = int(digits[8:10])
    valid_province = 11 <= province <= 94
    valid_day = (1 <= day <= 31) or (41 <= day <= 71)
    valid_month = 1 <= month <= 12
    return valid_province and valid_day and valid_month


def _synthesize_words_from_segment(segment: TranscriptSegment) -> tuple[WordTimestamp, ...]:
    """Linearly interpolate word timestamps when an ASR transcript lacks word alignment."""
    tokens = segment.text.split()
    if not tokens:
        return ()
    total_chars = sum(max(len(tok), 1) for tok in tokens)
    duration = segment.duration_sec
    cursor = segment.start_sec
    synthetic: list[WordTimestamp] = []
    for idx, tok in enumerate(tokens):
        weight = max(len(tok), 1) / float(total_chars)
        end = segment.end_sec if idx == len(tokens) - 1 else cursor + duration * weight
        synthetic.append(WordTimestamp(word=tok, start_sec=cursor, end_sec=max(cursor, end)))
        cursor = max(cursor, end)
    return tuple(synthetic)


class SpokenPiiDetector:
    """Detects spoken Indonesian/English PII and formatted entities with exact timestamps."""

    def __init__(self, max_inter_digit_gap_sec: float = 2.0) -> None:
        self._max_gap_sec = max_inter_digit_gap_sec

    def detect(
        self,
        segments: tuple[TranscriptSegment, ...],
        pad_ms: float = 40.0,
        audio_duration_sec: float | None = None,
    ) -> tuple[AudioPiiSpan, ...]:
        """Scan all transcript segments and return timestamped AudioPiiSpan items."""
        spans: list[AudioPiiSpan] = []
        pad_sec = max(0.0, pad_ms / 1000.0)

        for segment in segments:
            has_real_words = len(segment.words) > 0
            words = segment.words if has_real_words else _synthesize_words_from_segment(segment)
            if not words:
                continue

            cleaned_tokens = [_clean_token(w.word) for w in words]

            # 1. Digit-sequence PII (NIK, Credit Card, MSISDN, Bank Account, OTP).
            digit_spans = self._detect_digit_runs(
                segment_id=segment.segment_id,
                words=words,
                cleaned_tokens=cleaned_tokens,
                has_real_words=has_real_words,
                pad_sec=pad_sec,
                audio_duration_sec=audio_duration_sec,
            )
            spans.extend(digit_spans)

            # 2. Direct formatted emails and spoken emails ("budi dot santoso at gmail dot com").
            email_spans = self._detect_emails(
                segment_id=segment.segment_id,
                words=words,
                cleaned_tokens=cleaned_tokens,
                has_real_words=has_real_words,
                pad_sec=pad_sec,
                audio_duration_sec=audio_duration_sec,
            )
            spans.extend(email_spans)

        spans.sort(key=lambda item: (item.start_sec, item.end_sec, item.entity_type.value))
        return tuple(spans)

    def _detect_digit_runs(
        self,
        segment_id: int,
        words: tuple[WordTimestamp, ...],
        cleaned_tokens: list[str],
        has_real_words: bool,
        pad_sec: float,
        audio_duration_sec: float | None,
    ) -> list[AudioPiiSpan]:
        # First pass: locate base digit atoms and mark which word indices carry digits.
        n = len(words)
        is_direct_digit = [False] * n
        for idx, tok in enumerate(cleaned_tokens):
            if tok in _SPOKEN_DIGITS:
                is_direct_digit[idx] = True
            else:
                compact = _DIGIT_CLEAN_RE.sub("", tok)
                if compact.isdigit():
                    is_direct_digit[idx] = True

        atoms_by_idx: dict[int, _DigitAtom] = {}
        skip_indices: set[int] = set()

        for idx in range(n):
            if idx in skip_indices:
                continue
            tok = cleaned_tokens[idx]

            # Handle "double eight" / "triple zero" when followed by a single spoken digit.
            if tok in _REPEAT_MULTIPLIERS and idx + 1 < n:
                next_tok = cleaned_tokens[idx + 1]
                next_digit = _SPOKEN_DIGITS.get(next_tok)
                if next_digit is not None:
                    mult = _REPEAT_MULTIPLIERS[tok]
                    w1, w2 = words[idx], words[idx + 1]
                    atoms_by_idx[idx] = _DigitAtom(
                        digits=next_digit * mult,
                        word_indices=(idx, idx + 1),
                        start_sec=w1.start_sec,
                        end_sec=w2.end_sec,
                        raw_words=(w1.word, w2.word),
                        confidence=min(w1.confidence, w2.confidence),
                    )
                    skip_indices.add(idx + 1)
                    continue

            if tok in _SPOKEN_DIGITS:
                w = words[idx]
                atoms_by_idx[idx] = _DigitAtom(
                    digits=_SPOKEN_DIGITS[tok],
                    word_indices=(idx,),
                    start_sec=w.start_sec,
                    end_sec=w.end_sec,
                    raw_words=(w.word,),
                    confidence=w.confidence,
                )
                continue

            # Contextual "oh" -> "0" only when neighboring a direct digit token.
            if tok in _CONTEXTUAL_ZERO_WORDS:
                has_left = idx > 0 and (
                    is_direct_digit[idx - 1] or (idx - 1) in atoms_by_idx
                )
                has_right = idx + 1 < n and is_direct_digit[idx + 1]
                if has_left or has_right:
                    w = words[idx]
                    atoms_by_idx[idx] = _DigitAtom(
                        digits="0",
                        word_indices=(idx,),
                        start_sec=w.start_sec,
                        end_sec=w.end_sec,
                        raw_words=(w.word,),
                        confidence=w.confidence,
                    )
                    continue

            compact = _DIGIT_CLEAN_RE.sub("", tok)
            if compact.isdigit():
                w = words[idx]
                atoms_by_idx[idx] = _DigitAtom(
                    digits=compact,
                    word_indices=(idx,),
                    start_sec=w.start_sec,
                    end_sec=w.end_sec,
                    raw_words=(w.word,),
                    confidence=w.confidence,
                )

        # Group contiguous atoms (allowing optional 1-word bridge connectors).
        runs: list[list[_DigitAtom]] = []
        current_run: list[_DigitAtom] = []
        idx = 0
        while idx < n:
            if idx in atoms_by_idx:
                atom = atoms_by_idx[idx]
                if current_run and (atom.start_sec - current_run[-1].end_sec) > self._max_gap_sec:
                    runs.append(current_run)
                    current_run = [atom]
                else:
                    current_run.append(atom)
                idx = atom.word_indices[-1] + 1
                continue

            # Allow single bridge connector ("strip", "dash", "spasi") inside an active run.
            if (
                current_run
                and cleaned_tokens[idx] in _DIGIT_BRIDGE_WORDS
                and idx + 1 < n
                and (idx + 1) in atoms_by_idx
            ):
                idx += 1
                continue

            if current_run:
                runs.append(current_run)
                current_run = []
            idx += 1

        if current_run:
            runs.append(current_run)

        spans: list[AudioPiiSpan] = []
        for run in runs:
            digits = "".join(atom.digits for atom in run)
            all_indices = tuple(i for atom in run for i in atom.word_indices)
            first_idx = all_indices[0]
            last_idx = all_indices[-1]

            # Include any bridge word indices strictly between first_idx and last_idx.
            full_indices = tuple(range(first_idx, last_idx + 1))
            context_start = max(0, first_idx - 6)
            context_end = min(n, last_idx + 7)
            context_words = set(
                cleaned_tokens[context_start:first_idx]
                + cleaned_tokens[last_idx + 1 : context_end]
            )

            entity_type = self._classify_digits(digits, context_words)
            if entity_type is None:
                continue

            raw_text = " ".join(words[i].word.strip() for i in full_indices)
            start_sec = words[first_idx].start_sec
            end_sec = words[last_idx].end_sec
            padded_start = max(0.0, start_sec - pad_sec)
            padded_end = (
                min(audio_duration_sec, end_sec + pad_sec)
                if audio_duration_sec is not None
                else end_sec + pad_sec
            )
            avg_conf = sum(atom.confidence for atom in run) / float(len(run))

            spans.append(
                AudioPiiSpan(
                    entity_type=entity_type,
                    raw_text=raw_text,
                    normalized_value=digits,
                    masked_label=f"[REDACTED_{entity_type.value.upper()}]",
                    start_sec=round(start_sec, 4),
                    end_sec=round(end_sec, 4),
                    padded_start_sec=round(padded_start, 4),
                    padded_end_sec=round(padded_end, 4),
                    word_indices=full_indices if has_real_words else (),
                    segment_id=segment_id,
                    confidence=round(avg_conf, 3),
                )
            )

        return spans

    @staticmethod
    def _classify_digits(
        digits: str,
        context_words: set[str],
    ) -> PiiEntityType | None:
        length = len(digits)
        has_nik = bool(context_words & _NIK_CONTEXT)
        has_card = bool(context_words & _CARD_CONTEXT)
        has_otp = bool(context_words & _OTP_CONTEXT)
        has_phone = bool(context_words & _PHONE_CONTEXT)
        has_bank = bool(context_words & _BANK_CONTEXT)

        # 1. Credit card PAN (13-19 digits, Luhn-valid, major IIN prefix).
        if (
            13 <= length <= 19
            and digits[0] in {"3", "4", "5", "6"}
            and _luhn_valid(digits)
            and (has_card or not _looks_like_nik(digits))
        ):
            return PiiEntityType.CREDIT_CARD

        # 2. Indonesian NIK (16 digits).
        if length == 16 and (has_nik or _looks_like_nik(digits)):
            return PiiEntityType.NIK

        # 3. Indonesian MSISDN (08... or 628...).
        if (digits.startswith("08") and 10 <= length <= 13) or (
            digits.startswith("628") and 11 <= length <= 14
        ):
            return PiiEntityType.MSISDN
        if has_phone and (
            (digits.startswith("8") and 9 <= length <= 12)
            or (10 <= length <= 14)
        ):
            return PiiEntityType.MSISDN

        # 4. Bank account number with explicit bank/rekening context.
        if has_bank and 10 <= length <= 15:
            return PiiEntityType.BANK_ACCOUNT

        # 5. OTP / verification code / PIN with explicit context.
        if has_otp and 4 <= length <= 8:
            return PiiEntityType.OTP

        return None

    @staticmethod
    def _detect_emails(
        segment_id: int,
        words: tuple[WordTimestamp, ...],
        cleaned_tokens: list[str],
        has_real_words: bool,
        pad_sec: float,
        audio_duration_sec: float | None,
    ) -> list[AudioPiiSpan]:
        spans: list[AudioPiiSpan] = []
        n = len(words)
        used_indices: set[int] = set()

        # Pass A: Direct formatted email tokens (e.g., "budi.santoso@gmail.com").
        for idx, tok in enumerate(cleaned_tokens):
            if _EMAIL_RE.match(tok):
                used_indices.add(idx)
                w = words[idx]
                padded_start = max(0.0, w.start_sec - pad_sec)
                padded_end = (
                    min(audio_duration_sec, w.end_sec + pad_sec)
                    if audio_duration_sec is not None
                    else w.end_sec + pad_sec
                )
                spans.append(
                    AudioPiiSpan(
                        entity_type=PiiEntityType.EMAIL,
                        raw_text=w.word.strip(),
                        normalized_value=tok,
                        masked_label="[REDACTED_EMAIL]",
                        start_sec=round(w.start_sec, 4),
                        end_sec=round(w.end_sec, 4),
                        padded_start_sec=round(padded_start, 4),
                        padded_end_sec=round(padded_end, 4),
                        word_indices=(idx,) if has_real_words else (),
                        segment_id=segment_id,
                        confidence=round(w.confidence, 3),
                    )
                )

        # Pass B: Spoken email patterns ("budi dot santoso at gmail dot com").
        for at_idx, tok in enumerate(cleaned_tokens):
            if tok not in _SPOKEN_AT_WORDS or at_idx in used_indices:
                continue
            if at_idx == 0 or at_idx + 3 >= n:
                continue

            # Parse domain side: <domain> dot <tld> [dot <tld2>]
            dom_start = at_idx + 1
            if cleaned_tokens[dom_start] in _SPOKEN_DOT_WORDS:
                continue
            if cleaned_tokens[dom_start + 1] not in _SPOKEN_DOT_WORDS:
                continue
            tld_idx = dom_start + 2
            if cleaned_tokens[tld_idx] not in _KNOWN_TLDS:
                continue

            end_idx = tld_idx
            domain_parts = [cleaned_tokens[dom_start], cleaned_tokens[tld_idx]]
            if (
                end_idx + 2 < n
                and cleaned_tokens[end_idx + 1] in _SPOKEN_DOT_WORDS
                and cleaned_tokens[end_idx + 2] in _KNOWN_TLDS
            ):
                domain_parts.append(cleaned_tokens[end_idx + 2])
                end_idx += 2

            # Parse local-part side backwards: [user1 dot] user2
            start_idx = at_idx - 1
            local_parts = [cleaned_tokens[start_idx]]
            while (
                start_idx - 2 >= 0
                and cleaned_tokens[start_idx - 1] in _SPOKEN_DOT_WORDS
                and cleaned_tokens[start_idx - 2].isalnum()
            ):
                local_parts.insert(0, cleaned_tokens[start_idx - 2])
                start_idx -= 2

            indices = tuple(range(start_idx, end_idx + 1))
            if any(i in used_indices for i in indices):
                continue
            used_indices.update(indices)

            normalized_email = f"{'.'.join(local_parts)}@{'.'.join(domain_parts)}"
            raw_text = " ".join(words[i].word.strip() for i in indices)
            start_sec = words[start_idx].start_sec
            end_sec = words[end_idx].end_sec
            padded_start = max(0.0, start_sec - pad_sec)
            padded_end = (
                min(audio_duration_sec, end_sec + pad_sec)
                if audio_duration_sec is not None
                else end_sec + pad_sec
            )
            avg_conf = sum(words[i].confidence for i in indices) / float(len(indices))

            spans.append(
                AudioPiiSpan(
                    entity_type=PiiEntityType.EMAIL,
                    raw_text=raw_text,
                    normalized_value=normalized_email,
                    masked_label="[REDACTED_EMAIL]",
                    start_sec=round(start_sec, 4),
                    end_sec=round(end_sec, 4),
                    padded_start_sec=round(padded_start, 4),
                    padded_end_sec=round(padded_end, 4),
                    word_indices=indices if has_real_words else (),
                    segment_id=segment_id,
                    confidence=round(avg_conf, 3),
                )
            )

        return spans
