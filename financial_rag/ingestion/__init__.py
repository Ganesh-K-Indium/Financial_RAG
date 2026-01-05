"""
Ingestion module for Financial RAG Agent.
Handles multi-modal extraction from 10-K PDFs.
"""
from .pipeline import run_ingestion, ingest_pdf, ingest_directory
from .extractor import PDFExtractor
from .chunker import SmartChunker
from .indexer import QdrantIndexer

__all__ = [
    "run_ingestion",
    "ingest_pdf",
    "ingest_directory",
    "PDFExtractor",
    "SmartChunker",
    "QdrantIndexer"
]
