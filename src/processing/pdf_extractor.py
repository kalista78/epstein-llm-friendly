"""
PDF Text Extraction Module.

Two-pass strategy:
1. Direct text extraction (fast, preferred)
2. OCR fallback for scanned/poor quality pages
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Extracted content from a single page."""
    page_number: int
    text: str
    text_quality_score: float
    ocr_applied: bool
    ocr_confidence: Optional[float] = None
    has_images: bool = False
    is_redacted: bool = False
    needs_handwriting_review: bool = False


@dataclass
class DocumentContent:
    """Full extracted document."""
    filename: str
    sha256: str
    page_count: int
    pages: List[PageContent]
    file_size: int
    mime_type: str = "application/pdf"


class PDFExtractor:
    """
    Extract text from PDF documents.

    Usage:
        extractor = PDFExtractor()
        content = extractor.extract("/path/to/doc.pdf")

        for page in content.pages:
            print(f"Page {page.page_number}: {page.text[:100]}...")
    """

    # Quality thresholds
    MIN_CHARS_THRESHOLD = 50
    MIN_ALPHA_RATIO = 0.5
    MIN_UNIQUE_WORDS = 10

    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_language: str = "eng",
        quality_threshold: float = 0.3
    ):
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language
        self.quality_threshold = quality_threshold

    def extract(self, file_path: str) -> DocumentContent:
        """
        Extract text from a PDF file.

        Args:
            file_path: Path to PDF file

        Returns:
            DocumentContent with all pages
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        # Calculate file hash
        sha256 = self._compute_sha256(path)
        file_size = path.stat().st_size

        # Open PDF
        doc = fitz.open(file_path)
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_content = self._extract_page(page, page_num + 1)
            pages.append(page_content)

        doc.close()

        return DocumentContent(
            filename=path.name,
            sha256=sha256,
            page_count=len(pages),
            pages=pages,
            file_size=file_size
        )

    def _extract_page(self, page: fitz.Page, page_number: int) -> PageContent:
        """Extract text from a single page."""

        # Pass 1: Direct text extraction
        text = page.get_text("text")
        quality_score = self._compute_quality_score(text)

        ocr_applied = False
        ocr_confidence = None
        needs_handwriting = False

        # Check for images (potential scans)
        images = page.get_images()
        has_images = len(images) > 0

        # Pass 2: OCR fallback if quality is poor
        if quality_score < self.quality_threshold and self.ocr_enabled:
            logger.info(f"Page {page_number}: Low quality ({quality_score:.2f}), attempting OCR")
            ocr_text, ocr_conf = self._ocr_page(page)

            if ocr_text and self._compute_quality_score(ocr_text) > quality_score:
                text = ocr_text
                ocr_applied = True
                ocr_confidence = ocr_conf
                quality_score = self._compute_quality_score(text)

        # Detect potential handwriting
        if quality_score < 0.2 and has_images:
            needs_handwriting = True

        # Detect redactions (black rectangles)
        is_redacted = self._detect_redactions(page)

        return PageContent(
            page_number=page_number,
            text=text.strip(),
            text_quality_score=quality_score,
            ocr_applied=ocr_applied,
            ocr_confidence=ocr_confidence,
            has_images=has_images,
            is_redacted=is_redacted,
            needs_handwriting_review=needs_handwriting
        )

    def _compute_quality_score(self, text: str) -> float:
        """
        Compute text quality score (0-1).

        Factors:
        - Character count
        - Alpha ratio (letters vs. garbage)
        - Unique word ratio
        """
        if not text:
            return 0.0

        # Character count score
        char_score = min(len(text) / 500, 1.0)

        # Alpha ratio
        alpha_chars = sum(1 for c in text if c.isalpha())
        total_chars = len(text.replace(" ", "").replace("\n", ""))
        alpha_ratio = alpha_chars / max(total_chars, 1)

        # Unique words
        words = text.lower().split()
        unique_ratio = len(set(words)) / max(len(words), 1)

        # Combined score
        score = (char_score * 0.3) + (alpha_ratio * 0.4) + (unique_ratio * 0.3)

        return min(max(score, 0.0), 1.0)

    def _ocr_page(self, page: fitz.Page) -> Tuple[Optional[str], Optional[float]]:
        """
        OCR a page image.

        Returns:
            Tuple of (text, confidence)
        """
        try:
            import pytesseract
            from PIL import Image
            import io

            # Render page to image
            pix = page.get_pixmap(dpi=300)
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))

            # Run OCR
            data = pytesseract.image_to_data(
                image,
                lang=self.ocr_language,
                output_type=pytesseract.Output.DICT
            )

            # Extract text and confidence
            texts = []
            confidences = []

            for i, conf in enumerate(data["conf"]):
                if conf > 0:  # -1 means no confidence
                    texts.append(data["text"][i])
                    confidences.append(conf)

            text = " ".join(texts)
            avg_confidence = sum(confidences) / max(len(confidences), 1) / 100

            return text, avg_confidence

        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return None, None

    def _detect_redactions(self, page: fitz.Page) -> bool:
        """Detect if page contains redactions (black rectangles)."""
        try:
            # Look for filled black rectangles
            drawings = page.get_drawings()
            for d in drawings:
                if d.get("fill") == (0, 0, 0):  # Black fill
                    return True
        except:
            pass
        return False

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        """Compute SHA256 hash of file."""
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
