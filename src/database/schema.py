"""
Database schema for Epstein Dataset RAG System.

Tables:
- sources: Data sources (DOJ datasets, House releases, FBI, etc.)
- documents: Individual documents/files
- pages: Page-level content with OCR and text
- chunks: Embedded text chunks for retrieval
- entities: Extracted entities (people, orgs, locations)
- entity_mentions: Entity occurrences in pages
- entity_relations: Co-occurrence relationships
"""

from datetime import datetime
from typing import Optional, List
from sqlalchemy import (
    Column, Integer, String, Text, Float, Boolean, DateTime,
    ForeignKey, Index, JSON, LargeBinary, Enum as SQLEnum
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
import enum

Base = declarative_base()


class ProcessingState(enum.Enum):
    """Document processing state."""
    PENDING = "pending"
    DOWNLOADED = "downloaded"
    EXTRACTED = "extracted"
    OCR_DONE = "ocr_done"
    CHUNKED = "chunked"
    EMBEDDED = "embedded"
    INDEXED = "indexed"
    FAILED = "failed"


class DocType(enum.Enum):
    """Document type classification."""
    COURT_FILING = "court_filing"
    EMAIL = "email"
    FLIGHT_LOG = "flight_log"
    CONTACT_LIST = "contact_list"
    EVIDENCE = "evidence"
    TRANSCRIPT = "transcript"
    PHOTOGRAPH = "photograph"
    FINANCIAL = "financial"
    CORRESPONDENCE = "correspondence"
    OTHER = "other"


class Source(Base):
    """Data sources (DOJ, House, FBI, etc.)."""
    __tablename__ = "sources"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False, unique=True)
    url = Column(Text)
    description = Column(Text)
    last_fetched = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    documents = relationship("Document", back_populates="source")


class Document(Base):
    """Individual documents/files."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    source_id = Column(Integer, ForeignKey("sources.id"), nullable=False)

    # File identification
    filename = Column(String(500), nullable=False)
    file_path = Column(Text)
    sha256 = Column(String(64), unique=True, nullable=False)
    file_size = Column(Integer)
    mime_type = Column(String(100))

    # Metadata
    doc_type = Column(SQLEnum(DocType), default=DocType.OTHER)
    bates_start = Column(String(50))
    bates_end = Column(String(50))
    doc_date = Column(DateTime)
    title = Column(Text)

    # Processing
    state = Column(SQLEnum(ProcessingState), default=ProcessingState.PENDING)
    page_count = Column(Integer)
    error_message = Column(Text)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime)

    # Relationships
    source = relationship("Source", back_populates="documents")
    pages = relationship("Page", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_documents_sha256", "sha256"),
        Index("idx_documents_state", "state"),
        Index("idx_documents_doc_type", "doc_type"),
    )


class Page(Base):
    """Page-level content."""
    __tablename__ = "pages"

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)

    page_number = Column(Integer, nullable=False)
    bates_number = Column(String(50))

    # Text content
    text = Column(Text)  # Extracted or OCR'd text
    text_quality_score = Column(Float)  # 0-1 quality score

    # OCR metadata
    ocr_applied = Column(Boolean, default=False)
    ocr_confidence = Column(Float)
    ocr_method = Column(String(50))  # tesseract, paddleocr, etc.

    # Flags
    needs_handwriting_review = Column(Boolean, default=False)
    is_redacted = Column(Boolean, default=False)
    has_images = Column(Boolean, default=False)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    document = relationship("Document", back_populates="pages")
    chunks = relationship("Chunk", back_populates="page", cascade="all, delete-orphan")
    entity_mentions = relationship("EntityMention", back_populates="page")

    __table_args__ = (
        Index("idx_pages_document_page", "document_id", "page_number"),
        Index("idx_pages_bates", "bates_number"),
    )


class Chunk(Base):
    """Embedded text chunks for retrieval."""
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True)
    page_id = Column(Integer, ForeignKey("pages.id"), nullable=False)

    # Content
    text = Column(Text, nullable=False)
    chunk_index = Column(Integer)  # Position within page
    char_start = Column(Integer)
    char_end = Column(Integer)

    # Embedding
    embedding = Column(LargeBinary)  # Stored as bytes (numpy array)
    embedding_model = Column(String(100))
    embedding_dims = Column(Integer)

    # Metadata
    token_count = Column(Integer)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    embedded_at = Column(DateTime)

    # Relationships
    page = relationship("Page", back_populates="chunks")

    __table_args__ = (
        Index("idx_chunks_page", "page_id"),
    )


class Entity(Base):
    """Extracted entities (people, organizations, locations)."""
    __tablename__ = "entities"

    id = Column(Integer, primary_key=True)
    canonical_name = Column(String(500), nullable=False, unique=True)
    entity_type = Column(String(50))  # PERSON, ORG, LOC, DATE
    aliases = Column(JSON)  # List of alternative names
    metadata = Column(JSON)  # Additional info

    # Statistics
    mention_count = Column(Integer, default=0)
    document_count = Column(Integer, default=0)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    mentions = relationship("EntityMention", back_populates="entity")

    __table_args__ = (
        Index("idx_entities_type", "entity_type"),
        Index("idx_entities_name", "canonical_name"),
    )


class EntityMention(Base):
    """Entity occurrences in pages."""
    __tablename__ = "entity_mentions"

    id = Column(Integer, primary_key=True)
    entity_id = Column(Integer, ForeignKey("entities.id"), nullable=False)
    page_id = Column(Integer, ForeignKey("pages.id"), nullable=False)

    # Position
    char_start = Column(Integer)
    char_end = Column(Integer)
    context_snippet = Column(Text)  # Surrounding text

    # Confidence
    confidence = Column(Float)
    extraction_method = Column(String(50))  # spacy, rules, llm

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    entity = relationship("Entity", back_populates="mentions")
    page = relationship("Page", back_populates="entity_mentions")

    __table_args__ = (
        Index("idx_mentions_entity", "entity_id"),
        Index("idx_mentions_page", "page_id"),
    )


class EntityRelation(Base):
    """Co-occurrence relationships between entities."""
    __tablename__ = "entity_relations"

    id = Column(Integer, primary_key=True)
    entity_a_id = Column(Integer, ForeignKey("entities.id"), nullable=False)
    entity_b_id = Column(Integer, ForeignKey("entities.id"), nullable=False)

    # Relationship data
    co_occurrence_count = Column(Integer, default=0)
    document_ids = Column(JSON)  # List of docs where they co-occur
    relation_type = Column(String(50))  # inferred relationship type

    # Evidence
    sample_contexts = Column(JSON)  # Sample snippets showing co-occurrence

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_relations_entities", "entity_a_id", "entity_b_id"),
    )


# Create all tables
def init_db(engine):
    """Initialize database schema."""
    Base.metadata.create_all(engine)
