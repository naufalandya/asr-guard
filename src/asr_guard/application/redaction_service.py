"""Transcript text redaction synchronized with detected AudioPiiSpan items."""

from __future__ import annotations

import re

from asr_guard.domain.entities import AudioPiiSpan, TranscriptSegment


class TranscriptRedactor:
    """Produces a PII-redacted transcript matching physical audio redactions."""

    def redact(
        self,
        segments: tuple[TranscriptSegment, ...],
        spans: tuple[AudioPiiSpan, ...],
    ) -> str:
        """Replace redacted spoken/formatted PII spans with typed labels."""
        spans_by_segment: dict[int, list[AudioPiiSpan]] = {}
        global_spans: list[AudioPiiSpan] = []

        for span in spans:
            if span.segment_id is not None:
                spans_by_segment.setdefault(span.segment_id, []).append(span)
            else:
                global_spans.append(span)

        rendered_segments: list[str] = []
        for seg in segments:
            seg_spans = spans_by_segment.get(seg.segment_id, [])
            if seg.words and seg_spans:
                rendered_segments.append(self._redact_word_segment(seg, seg_spans))
            else:
                text = seg.text
                for span in (*seg_spans, *global_spans):
                    if span.raw_text and span.raw_text in text:
                        text = text.replace(span.raw_text, span.masked_label)
                rendered_segments.append(text.strip())

        joined = " ".join(part for part in rendered_segments if part)
        return re.sub(r"\s+", " ", joined).strip()

    @staticmethod
    def _redact_word_segment(
        segment: TranscriptSegment,
        spans: list[AudioPiiSpan],
    ) -> str:
        # Map each word index to (span_start_index, masked_label).
        redacted_index_map: dict[int, tuple[int, str]] = {}
        for span in spans:
            if not span.word_indices:
                continue
            first_idx = min(span.word_indices)
            for idx in span.word_indices:
                redacted_index_map[idx] = (first_idx, span.masked_label)

        output_tokens: list[str] = []
        emitted_span_starts: set[int] = set()
        for idx, wt in enumerate(segment.words):
            if idx in redacted_index_map:
                span_start, label = redacted_index_map[idx]
                if span_start not in emitted_span_starts:
                    output_tokens.append(label)
                    emitted_span_starts.add(span_start)
            else:
                output_tokens.append(wt.word.strip())

        text = " ".join(tok for tok in output_tokens if tok)
        # Also sweep any unmapped raw text spans (e.g., fallback text-only spans).
        for span in spans:
            if not span.word_indices and span.raw_text and span.raw_text in text:
                text = text.replace(span.raw_text, span.masked_label)
        return text
