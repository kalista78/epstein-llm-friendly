"""
Document Chunking Module.

Page-first, structure-second strategy:
- Primary unit: page-level documents
- Secondary: paragraph/section chunks within pages
"""

import re
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class Chunk:
    """A text chunk for embedding."""
    text: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    chunk_type: str = "paragraph"  # page, paragraph, section


class DocumentChunker:
    """
    Chunk documents for embedding and retrieval.

    Strategy:
    1. Page-level chunks (perfect for citations)
    2. Within-page paragraph chunks (for semantic precision)
    """

    # Email header pattern
    EMAIL_HEADER_PATTERN = re.compile(
        r'^(From|To|Cc|Bcc|Subject|Date|Sent):\s*',
        re.MULTILINE | re.IGNORECASE
    )

    # Section header pattern (ALL CAPS or numbered)
    SECTION_PATTERN = re.compile(
        r'^(?:[A-Z][A-Z\s]{3,}:|(?:\d+\.)+\s+[A-Z])',
        re.MULTILINE
    )

    def __init__(
        self,
        max_chunk_size: int = 1500,
        min_chunk_size: int = 100,
        overlap: int = 100
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap = overlap

    def chunk_page(self, text: str, page_number: int) -> List[Chunk]:
        """
        Chunk a single page of text.

        Returns page-level chunk plus paragraph chunks.
        """
        chunks = []

        # Always include full page as a chunk
        if text.strip():
            chunks.append(Chunk(
                text=text.strip(),
                page_number=page_number,
                chunk_index=0,
                char_start=0,
                char_end=len(text),
                chunk_type="page"
            ))

        # If page is small enough, no sub-chunking needed
        if len(text) <= self.max_chunk_size:
            return chunks

        # Detect document structure
        if self.EMAIL_HEADER_PATTERN.search(text):
            # Email: chunk by headers
            sub_chunks = self._chunk_email(text, page_number)
        elif self.SECTION_PATTERN.search(text):
            # Structured doc: chunk by sections
            sub_chunks = self._chunk_by_sections(text, page_number)
        else:
            # Default: chunk by paragraphs
            sub_chunks = self._chunk_by_paragraphs(text, page_number)

        chunks.extend(sub_chunks)
        return chunks

    def _chunk_by_paragraphs(self, text: str, page_number: int) -> List[Chunk]:
        """Split text into paragraph chunks."""
        chunks = []
        paragraphs = re.split(r'\n\s*\n', text)

        current_chunk = ""
        current_start = 0
        chunk_index = 1

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) <= self.max_chunk_size:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
            else:
                # Save current chunk
                if len(current_chunk) >= self.min_chunk_size:
                    char_end = current_start + len(current_chunk)
                    chunks.append(Chunk(
                        text=current_chunk,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        char_start=current_start,
                        char_end=char_end,
                        chunk_type="paragraph"
                    ))
                    chunk_index += 1

                current_start = text.find(para, current_start)
                current_chunk = para

        # Don't forget last chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            char_end = current_start + len(current_chunk)
            chunks.append(Chunk(
                text=current_chunk,
                page_number=page_number,
                chunk_index=chunk_index,
                char_start=current_start,
                char_end=char_end,
                chunk_type="paragraph"
            ))

        return chunks

    def _chunk_email(self, text: str, page_number: int) -> List[Chunk]:
        """Chunk email content, preserving headers."""
        chunks = []

        # Find header section
        header_match = re.search(
            r'^((?:From|To|Cc|Subject|Date|Sent):.*?\n)+',
            text,
            re.MULTILINE | re.IGNORECASE
        )

        if header_match:
            header = header_match.group(0)
            body_start = header_match.end()
            body = text[body_start:]

            # Always include header with body chunks
            body_chunks = self._chunk_by_paragraphs(body, page_number)

            for i, chunk in enumerate(body_chunks):
                # Prepend header to each chunk for context
                chunk.text = header.strip() + "\n\n" + chunk.text
                chunk.chunk_type = "email"
                chunks.append(chunk)

        if not chunks:
            chunks = self._chunk_by_paragraphs(text, page_number)

        return chunks

    def _chunk_by_sections(self, text: str, page_number: int) -> List[Chunk]:
        """Chunk by document sections (numbered or capitalized headers)."""
        # Split by section headers
        sections = self.SECTION_PATTERN.split(text)

        if len(sections) <= 1:
            return self._chunk_by_paragraphs(text, page_number)

        chunks = []
        chunk_index = 1
        current_pos = 0

        for section in sections:
            section = section.strip()
            if not section or len(section) < self.min_chunk_size:
                continue

            # If section too long, sub-chunk it
            if len(section) > self.max_chunk_size:
                sub_chunks = self._chunk_by_paragraphs(section, page_number)
                for sc in sub_chunks:
                    sc.chunk_index = chunk_index
                    sc.chunk_type = "section"
                    chunks.append(sc)
                    chunk_index += 1
            else:
                char_start = text.find(section, current_pos)
                chunks.append(Chunk(
                    text=section,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    char_end=char_start + len(section),
                    chunk_type="section"
                ))
                chunk_index += 1
                current_pos = char_start + len(section)

        return chunks
