"""
Metadata Extraction Module.

Extracts:
- Dates (multiple formats)
- Entities (PERSON, ORG, LOC)
- Document types
- Case/docket numbers
- Bates numbers
"""

import re
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ExtractedEntity:
    """An extracted entity."""
    text: str
    entity_type: str  # PERSON, ORG, LOC, DATE
    start: int
    end: int
    confidence: float
    method: str  # rules, spacy, llm


@dataclass
class DocumentMetadata:
    """Extracted document metadata."""
    dates: List[datetime]
    entities: List[ExtractedEntity]
    doc_type: str
    case_numbers: List[str]
    bates_numbers: List[str]
    exhibit_labels: List[str]


class MetadataExtractor:
    """Extract metadata from document text."""

    # Date patterns
    DATE_PATTERNS = [
        # MM/DD/YYYY, MM-DD-YYYY
        (r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b', '%m/%d/%Y'),
        # YYYY-MM-DD
        (r'\b(\d{4})-(\d{2})-(\d{2})\b', '%Y-%m-%d'),
        # Month DD, YYYY
        (r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b', '%B %d %Y'),
        # DD Month YYYY
        (r'\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b', '%d %B %Y'),
    ]

    # Case number patterns
    CASE_PATTERNS = [
        r'\b\d{1,2}[:-]cv[:-]\d+\b',  # Civil case
        r'\b\d{1,2}[:-]cr[:-]\d+\b',  # Criminal case
        r'\bCase\s*(?:No\.?|Number:?)\s*[\w\-]+\b',
    ]

    # Bates number patterns
    BATES_PATTERNS = [
        r'\b[A-Z]{2,5}[-_]?\d{4,8}\b',  # DOJ00012345
        r'\bBates\s*(?:No\.?|#)?\s*:?\s*[\w\-]+\b',
    ]

    # Exhibit patterns
    EXHIBIT_PATTERNS = [
        r'\bExhibit\s+[A-Z0-9]+\b',
        r'\bEx\.?\s+[A-Z0-9]+\b',
    ]

    # Document type keywords
    DOC_TYPE_KEYWORDS = {
        'email': ['from:', 'to:', 'subject:', 'sent:', 'cc:', 'bcc:'],
        'flight_log': ['flight', 'passenger', 'tail number', 'aircraft', 'departure', 'arrival'],
        'contact_list': ['contact', 'phone', 'address', 'fax', 'mobile'],
        'court_filing': ['court', 'plaintiff', 'defendant', 'motion', 'order', 'filed'],
        'transcript': ['transcript', 'q:', 'a:', 'question:', 'answer:', 'deposition'],
        'financial': ['invoice', 'payment', 'account', 'balance', 'wire transfer'],
    }

    def __init__(self, use_spacy: bool = True):
        self.use_spacy = use_spacy
        self._nlp = None

    def _get_nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None and self.use_spacy:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except:
                self.use_spacy = False
        return self._nlp

    def extract(self, text: str) -> DocumentMetadata:
        """Extract all metadata from text."""
        return DocumentMetadata(
            dates=self._extract_dates(text),
            entities=self._extract_entities(text),
            doc_type=self._classify_doc_type(text),
            case_numbers=self._extract_patterns(text, self.CASE_PATTERNS),
            bates_numbers=self._extract_patterns(text, self.BATES_PATTERNS),
            exhibit_labels=self._extract_patterns(text, self.EXHIBIT_PATTERNS),
        )

    def _extract_dates(self, text: str) -> List[datetime]:
        """Extract dates from text."""
        dates = []

        for pattern, fmt in self.DATE_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                try:
                    date_str = match.group(0)
                    # Normalize the date string
                    date_str = re.sub(r'[,\s]+', ' ', date_str).strip()
                    dt = datetime.strptime(date_str, fmt)
                    dates.append(dt)
                except ValueError:
                    continue

        return sorted(set(dates))

    def _extract_entities(self, text: str) -> List[ExtractedEntity]:
        """Extract named entities using spaCy or rules."""
        entities = []

        nlp = self._get_nlp()
        if nlp:
            doc = nlp(text[:100000])  # Limit for performance

            for ent in doc.ents:
                if ent.label_ in ['PERSON', 'ORG', 'GPE', 'LOC']:
                    entities.append(ExtractedEntity(
                        text=ent.text,
                        entity_type='LOC' if ent.label_ in ['GPE', 'LOC'] else ent.label_,
                        start=ent.start_char,
                        end=ent.end_char,
                        confidence=0.8,
                        method='spacy'
                    ))

        return entities

    def _classify_doc_type(self, text: str) -> str:
        """Classify document type based on keywords."""
        text_lower = text.lower()

        scores = {}
        for doc_type, keywords in self.DOC_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[doc_type] = score

        if scores:
            return max(scores, key=scores.get)

        return 'other'

    def _extract_patterns(self, text: str, patterns: List[str]) -> List[str]:
        """Extract text matching patterns."""
        results = set()

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                results.add(match.group(0))

        return list(results)
