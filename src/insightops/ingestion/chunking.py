"""Deterministic, structure-aware, span-preserving document chunker."""

import re
from dataclasses import dataclass
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from insightops.domain.ingestion import (
    DocumentChunk,
    chunk_id_to_uuid,
    compute_chunk_id,
)
from insightops.ingestion.parsers import ParsedDocument, ParsedPage

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingConfig(BaseModel):
    """Configuration governing structure-aware deterministic chunk sizing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_chunk_chars: int = Field(default=1000, ge=80, le=16000)
    chunk_overlap_chars: int = Field(default=150, ge=0, le=4000)

    @model_validator(mode="after")
    def _validate_overlap(self) -> Self:
        if self.chunk_overlap_chars >= self.max_chunk_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than max_chunk_chars")
        return self


@dataclass(frozen=True)
class _StructuralBlock:
    char_start: int
    char_end: int
    kind: Literal["heading", "paragraph", "table"]
    heading_text: str | None = None


def _extract_page_blocks(full_text: str, page: ParsedPage) -> list[_StructuralBlock]:
    """Decompose a ParsedPage into exact-offset heading, paragraph, and table blocks."""
    blocks: list[_StructuralBlock] = []
    sorted_tables = sorted(page.tables, key=lambda t: t.char_start)

    non_table_regions: list[tuple[int, int]] = []
    cursor = page.char_start
    for table in sorted_tables:
        if table.char_start > cursor:
            non_table_regions.append((cursor, table.char_start))
        blocks.append(
            _StructuralBlock(
                char_start=table.char_start,
                char_end=table.char_end,
                kind="table",
            )
        )
        cursor = table.char_end
    if cursor < page.char_end:
        non_table_regions.append((cursor, page.char_end))

    for region_start, region_end in non_table_regions:
        region_text = full_text[region_start:region_end]
        pos = 0
        for match in _PARAGRAPH_SPLIT_RE.finditer(region_text):
            seg_start = region_start + pos
            seg_end = region_start + match.start()
            _append_trimmed_block(blocks, full_text, seg_start, seg_end)
            pos = match.end()
        _append_trimmed_block(blocks, full_text, region_start + pos, region_end)

    blocks.sort(key=lambda b: b.char_start)
    return blocks


def _append_trimmed_block(
    blocks: list[_StructuralBlock],
    full_text: str,
    raw_start: int,
    raw_end: int,
) -> None:
    if raw_start >= raw_end:
        return
    segment = full_text[raw_start:raw_end]
    leading_ws = len(segment) - len(segment.lstrip())
    trailing_ws = len(segment) - len(segment.rstrip())
    start = raw_start + leading_ws
    end = raw_end - trailing_ws
    if start >= end:
        return
    trimmed = full_text[start:end]
    first_line = trimmed.splitlines()[0].strip()
    heading_match = _HEADING_RE.match(first_line)
    if heading_match and "\n" not in trimmed:
        blocks.append(
            _StructuralBlock(
                char_start=start,
                char_end=end,
                kind="heading",
                heading_text=heading_match.group(1).strip(),
            )
        )
    else:
        blocks.append(
            _StructuralBlock(
                char_start=start,
                char_end=end,
                kind="paragraph",
            )
        )


def _split_oversized_span(
    full_text: str,
    span_start: int,
    span_end: int,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[int, int]]:
    """Split an oversized text span into exact full_text slices with boundary snapping."""
    spans: list[tuple[int, int]] = []
    start = span_start

    while start < span_end:
        if span_end - start <= max_chars:
            trimmed = _trim_span(full_text, start, span_end)
            if trimmed is not None:
                spans.append(trimmed)
            break

        hard_end = start + max_chars
        window = full_text[start:hard_end]
        cut = _choose_clean_cut(window, min_pos=max(1, max_chars // 2))
        end = start + cut

        trimmed = _trim_span(full_text, start, end)
        if trimmed is not None:
            spans.append(trimmed)

        if overlap_chars > 0:
            next_start = max(start + 1, end - overlap_chars)
            next_start = _snap_forward_to_word(full_text, next_start, end)
        else:
            next_start = end
        while next_start < span_end and full_text[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = end
        start = next_start

    return spans


def _choose_clean_cut(window: str, *, min_pos: int) -> int:
    sentence_breaks = [
        m.start() for m in _SENTENCE_BREAK_RE.finditer(window) if m.start() >= min_pos
    ]
    if sentence_breaks:
        return sentence_breaks[-1]
    newline_pos = window.rfind("\n", min_pos)
    if newline_pos >= min_pos:
        return newline_pos
    space_pos = window.rfind(" ", min_pos)
    if space_pos >= min_pos:
        return space_pos
    return len(window)


def _snap_forward_to_word(full_text: str, pos: int, limit: int) -> int:
    if pos <= 0 or full_text[pos - 1].isspace():
        return pos
    next_space = full_text.find(" ", pos, limit)
    if next_space != -1 and next_space + 1 < limit:
        return next_space + 1
    return pos


def _trim_span(full_text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and full_text[start].isspace():
        start += 1
    while end > start and full_text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


class DeterministicChunker:
    """Structure-aware chunker preserving exact page numbers, offsets, and chunk hashes."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self._config = config or ChunkingConfig()

    @property
    def config(self) -> ChunkingConfig:
        """Return active chunking configuration."""
        return self._config

    def chunk_document(
        self,
        parsed: ParsedDocument,
        *,
        document_id: UUID,
    ) -> list[DocumentChunk]:
        """Chunk a ParsedDocument deterministically while preserving exact full_text spans."""
        chunks: list[DocumentChunk] = []
        seen_chunk_ids: set[str] = set()
        active_heading: str | None = None

        for page in parsed.pages:
            if not page.text.strip():
                continue

            blocks = _extract_page_blocks(parsed.full_text, page)
            group_start: int | None = None
            group_end: int | None = None
            group_heading: str | None = active_heading

            def _emit(
                span_start: int,
                span_end: int,
                *,
                page_num: int,
                heading: str | None,
                is_table: bool,
            ) -> None:
                trimmed = _trim_span(parsed.full_text, span_start, span_end)
                if trimmed is None:
                    return
                c_start, c_end = trimmed
                chunk_id = compute_chunk_id(parsed.content_hash, page_num, c_start, c_end)
                if chunk_id in seen_chunk_ids:
                    return
                seen_chunk_ids.add(chunk_id)
                chunks.append(
                    DocumentChunk(
                        id=chunk_id_to_uuid(chunk_id),
                        document_id=document_id,
                        chunk_id=chunk_id,
                        chunk_index=len(chunks),
                        page_number=page_num,
                        char_start=c_start,
                        char_end=c_end,
                        text=parsed.full_text[c_start:c_end],
                        section_heading=heading,
                        is_table=is_table,
                        content_hash=parsed.content_hash,
                        metadata={
                            "filename": parsed.filename,
                            "parser_tier": parsed.parser_tier.value,
                        },
                    )
                )

            def _flush_group(page_num: int, next_heading: str | None) -> None:
                nonlocal group_start, group_end, group_heading
                if group_start is not None and group_end is not None:
                    _emit(
                        group_start,
                        group_end,
                        page_num=page_num,
                        heading=group_heading,
                        is_table=False,
                    )
                group_start = None
                group_end = None
                group_heading = next_heading

            for block in blocks:
                if block.kind == "heading":
                    _flush_group(page.page_number, active_heading)
                    active_heading = block.heading_text
                    group_start = block.char_start
                    group_end = block.char_end
                    group_heading = active_heading
                    continue

                if block.kind == "table":
                    _flush_group(page.page_number, active_heading)
                    if block.char_end - block.char_start <= self._config.max_chunk_chars:
                        _emit(
                            block.char_start,
                            block.char_end,
                            page_num=page.page_number,
                            heading=active_heading,
                            is_table=True,
                        )
                    else:
                        for sub_start, sub_end in _split_oversized_span(
                            parsed.full_text,
                            block.char_start,
                            block.char_end,
                            max_chars=self._config.max_chunk_chars,
                            overlap_chars=0,
                        ):
                            _emit(
                                sub_start,
                                sub_end,
                                page_num=page.page_number,
                                heading=active_heading,
                                is_table=True,
                            )
                    continue

                # Narrative paragraph block
                block_len = block.char_end - block.char_start
                if block_len > self._config.max_chunk_chars:
                    _flush_group(page.page_number, active_heading)
                    for sub_start, sub_end in _split_oversized_span(
                        parsed.full_text,
                        block.char_start,
                        block.char_end,
                        max_chars=self._config.max_chunk_chars,
                        overlap_chars=self._config.chunk_overlap_chars,
                    ):
                        _emit(
                            sub_start,
                            sub_end,
                            page_num=page.page_number,
                            heading=active_heading,
                            is_table=False,
                        )
                    continue

                if group_start is None:
                    group_start = block.char_start
                    group_end = block.char_end
                    group_heading = active_heading
                elif block.char_end - group_start <= self._config.max_chunk_chars:
                    group_end = block.char_end
                else:
                    _flush_group(page.page_number, active_heading)
                    group_start = block.char_start
                    group_end = block.char_end
                    group_heading = active_heading

            _flush_group(page.page_number, active_heading)

        return chunks
