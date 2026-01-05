"""
Ingestion Pipeline for Financial RAG.
Orchestrates the complete PDF → Qdrant indexing process.
"""
import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import json

from .extractor import PDFExtractor, ExtractedDocument
from .chunker import SmartChunker, ChunkingConfig, Chunk
from .indexer import QdrantIndexer, IndexerConfig


@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline."""
    # Paths
    pdf_directory: str = "./10k_PDFs"
    output_directory: str = "./data/ingestion_output"
    
    # Extraction settings
    extract_images: bool = True
    describe_images: bool = True  # Use vision model for image descriptions
    min_image_size: int = 100
    
    # Chunking settings
    max_chunk_size: int = 1500
    min_chunk_size: int = 200
    chunk_overlap: int = 150
    keep_tables_intact: bool = True
    
    # Indexing settings
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    collection_name: str = "financial_10k_reports"
    recreate_collection: bool = False
    batch_size: int = 50
    
    # API Keys
    openai_api_key: str = ""
    
    # Processing
    skip_existing: bool = True
    save_extracted: bool = False  # Save extracted content as JSON


@dataclass
class PipelineResult:
    """Result of a pipeline run."""
    success: bool
    files_processed: int
    chunks_created: int
    chunks_indexed: int
    errors: List[str]
    duration_seconds: float
    per_file_stats: Dict[str, Dict[str, Any]]


class IngestionPipeline:
    """
    Complete ingestion pipeline for 10-K PDFs.
    
    Steps:
    1. Extract content from PDFs (text, tables, images)
    2. Smart chunking with section awareness
    3. Generate embeddings and index to Qdrant
    """
    
    def __init__(self, config: PipelineConfig):
        """Initialize the pipeline."""
        self.config = config
        
        # Validate API key
        if not config.openai_api_key:
            config.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        
        if not config.openai_api_key:
            raise ValueError("OpenAI API key is required")
        
        # Initialize components
        self.extractor = PDFExtractor(
            extract_images=config.extract_images,
            min_image_size=config.min_image_size,
            vision_model="gpt-4o" if config.describe_images else None,
            openai_api_key=config.openai_api_key if config.describe_images else None
        )
        
        self.chunker = SmartChunker(
            ChunkingConfig(
                max_chunk_size=config.max_chunk_size,
                min_chunk_size=config.min_chunk_size,
                chunk_overlap=config.chunk_overlap,
                keep_tables_intact=config.keep_tables_intact
            )
        )
        
        self.indexer = QdrantIndexer(
            IndexerConfig(
                qdrant_url=config.qdrant_url,
                qdrant_api_key=config.qdrant_api_key,
                collection_name=config.collection_name,
                openai_api_key=config.openai_api_key,
                batch_size=config.batch_size
            )
        )
        
        # Ensure output directory exists
        if config.save_extracted:
            Path(config.output_directory).mkdir(parents=True, exist_ok=True)
    
    def run(self, pdf_paths: Optional[List[str]] = None) -> PipelineResult:
        """
        Run the complete ingestion pipeline.
        
        Args:
            pdf_paths: Specific PDFs to process. If None, processes all in directory.
            
        Returns:
            PipelineResult with statistics
        """
        start_time = datetime.now()
        
        # Get PDF files
        if pdf_paths:
            files = [Path(p) for p in pdf_paths]
        else:
            files = self._get_pdf_files()
        
        if not files:
            return PipelineResult(
                success=False,
                files_processed=0,
                chunks_created=0,
                chunks_indexed=0,
                errors=["No PDF files found"],
                duration_seconds=0,
                per_file_stats={}
            )
        
        print(f"\n{'='*60}")
        print(f"🚀 Starting Ingestion Pipeline")
        print(f"📁 Files to process: {len(files)}")
        print(f"{'='*60}\n")
        
        # Ensure collection exists
        self.indexer.ensure_collection(recreate=self.config.recreate_collection)
        
        # Process each file
        all_chunks: List[Chunk] = []
        per_file_stats = {}
        errors = []
        
        for i, pdf_path in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] Processing: {pdf_path.name}")
            
            try:
                # Extract
                document = self.extractor.extract(str(pdf_path))
                
                # Save extracted content if configured
                if self.config.save_extracted:
                    self._save_extracted(document)
                
                # Chunk
                chunks = self.chunker.chunk_document(document)
                
                per_file_stats[pdf_path.name] = {
                    "company": document.company,
                    "year": document.year,
                    "pages": document.total_pages,
                    "content_blocks": len(document.contents),
                    "chunks": len(chunks),
                    "tables": sum(1 for c in chunks if c.content_type == "table"),
                    "charts": sum(1 for c in chunks if c.content_type == "chart")
                }
                
                all_chunks.extend(chunks)
                
            except Exception as e:
                error_msg = f"Error processing {pdf_path.name}: {str(e)}"
                errors.append(error_msg)
                print(f"   ❌ {error_msg}")
                per_file_stats[pdf_path.name] = {"error": str(e)}
        
        # Index all chunks
        print(f"\n{'='*60}")
        print(f"📤 Indexing {len(all_chunks)} chunks to Qdrant...")
        print(f"{'='*60}")
        
        index_stats = self.indexer.index_chunks(all_chunks)
        
        # Calculate duration
        duration = (datetime.now() - start_time).total_seconds()
        
        # Print summary
        self._print_summary(
            files_processed=len(files),
            chunks_created=len(all_chunks),
            index_stats=index_stats,
            per_file_stats=per_file_stats,
            duration=duration
        )
        
        return PipelineResult(
            success=len(errors) == 0,
            files_processed=len(files),
            chunks_created=len(all_chunks),
            chunks_indexed=index_stats["indexed"],
            errors=errors,
            duration_seconds=duration,
            per_file_stats=per_file_stats
        )
    
    def _get_pdf_files(self) -> List[Path]:
        """Get all PDF files from the configured directory."""
        pdf_dir = Path(self.config.pdf_directory)
        
        if not pdf_dir.exists():
            print(f"❌ Directory not found: {pdf_dir}")
            return []
        
        files = list(pdf_dir.glob("*.pdf"))
        
        # Filter out system files
        files = [f for f in files if not f.name.startswith(".")]
        
        return sorted(files)
    
    def _save_extracted(self, document: ExtractedDocument):
        """Save extracted content as JSON for inspection."""
        output_path = Path(self.config.output_directory) / f"{document.company}_{document.year}.json"
        
        # Convert to serializable format
        data = {
            "company": document.company,
            "year": document.year,
            "file_path": document.file_path,
            "total_pages": document.total_pages,
            "metadata": document.metadata,
            "contents": [
                {
                    "type": c.content_type.value,
                    "section": c.section.value,
                    "page": c.page_number,
                    "content": c.content[:500] + "..." if len(c.content) > 500 else c.content,
                    "metadata": c.metadata
                }
                for c in document.contents
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _print_summary(
        self,
        files_processed: int,
        chunks_created: int,
        index_stats: Dict[str, Any],
        per_file_stats: Dict[str, Dict[str, Any]],
        duration: float
    ):
        """Print pipeline summary."""
        print(f"\n{'='*60}")
        print(f"✅ INGESTION COMPLETE")
        print(f"{'='*60}")
        print(f"📊 Summary:")
        print(f"   • Files processed: {files_processed}")
        print(f"   • Total chunks created: {chunks_created}")
        print(f"   • Chunks indexed: {index_stats['indexed']}")
        print(f"   • Errors: {index_stats['errors']}")
        print(f"   • Duration: {duration:.1f} seconds")
        
        print(f"\n📁 Per-file breakdown:")
        for file_name, stats in per_file_stats.items():
            if "error" in stats:
                print(f"   ❌ {file_name}: {stats['error']}")
            else:
                print(f"   ✅ {file_name}:")
                print(f"      Company: {stats['company']}, Year: {stats['year']}")
                print(f"      Pages: {stats['pages']}, Chunks: {stats['chunks']}")
                print(f"      Tables: {stats['tables']}, Charts: {stats['charts']}")
        
        # Get collection stats
        collection_stats = self.indexer.get_collection_stats()
        print(f"\n📦 Collection Status:")
        print(f"   • Total points: {collection_stats.get('points_count', 'unknown')}")
        print(f"   • Status: {collection_stats.get('status', 'unknown')}")
        print(f"{'='*60}\n")


def run_ingestion(
    pdf_directory: str = "./10k_PDFs",
    collection_name: str = "financial_10k_reports",
    qdrant_url: str = "http://localhost:6333",
    recreate: bool = False,
    **kwargs
) -> PipelineResult:
    """
    Convenience function to run ingestion.
    
    Args:
        pdf_directory: Path to directory containing PDFs
        collection_name: Qdrant collection name
        qdrant_url: Qdrant server URL
        recreate: Whether to recreate the collection
        **kwargs: Additional config options
        
    Returns:
        PipelineResult
    """
    config = PipelineConfig(
        pdf_directory=pdf_directory,
        collection_name=collection_name,
        qdrant_url=qdrant_url,
        recreate_collection=recreate,
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        **kwargs
    )
    
    pipeline = IngestionPipeline(config)
    return pipeline.run()


def ingest_pdf(pdf_path: str, **kwargs) -> PipelineResult:
    """
    Ingest a single PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        **kwargs: Additional config options
        
    Returns:
        PipelineResult
    """
    config = PipelineConfig(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        **kwargs
    )
    
    pipeline = IngestionPipeline(config)
    return pipeline.run(pdf_paths=[pdf_path])


def ingest_directory(directory: str, **kwargs) -> PipelineResult:
    """
    Ingest all PDFs in a directory.
    
    Args:
        directory: Path to directory containing PDFs
        **kwargs: Additional config options
        
    Returns:
        PipelineResult
    """
    return run_ingestion(pdf_directory=directory, **kwargs)


def main():
    """CLI entry point for ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest 10-K PDFs into Qdrant for Financial RAG"
    )
    
    parser.add_argument(
        "pdf_directory",
        nargs="?",
        default="./10k_PDFs",
        help="Directory containing 10-K PDF files"
    )
    
    parser.add_argument(
        "--collection",
        default="financial_10k_reports",
        help="Qdrant collection name"
    )
    
    parser.add_argument(
        "--qdrant-url",
        default="http://localhost:6333",
        help="Qdrant server URL"
    )
    
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection"
    )
    
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip image extraction"
    )
    
    parser.add_argument(
        "--no-image-description",
        action="store_true",
        help="Skip AI image description (faster, no vision API calls)"
    )
    
    parser.add_argument(
        "--save-extracted",
        action="store_true",
        help="Save extracted content as JSON"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for indexing"
    )
    
    parser.add_argument(
        "--single",
        help="Process a single PDF file instead of directory"
    )
    
    args = parser.parse_args()
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY environment variable is required")
        sys.exit(1)
    
    # Build config
    config = PipelineConfig(
        pdf_directory=args.pdf_directory,
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        recreate_collection=args.recreate,
        extract_images=not args.no_images,
        describe_images=not args.no_image_description,
        save_extracted=args.save_extracted,
        batch_size=args.batch_size,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    try:
        pipeline = IngestionPipeline(config)
        
        if args.single:
            result = pipeline.run(pdf_paths=[args.single])
        else:
            result = pipeline.run()
        
        sys.exit(0 if result.success else 1)
        
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
