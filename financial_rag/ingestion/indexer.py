"""
Qdrant Indexer for Financial RAG.
Handles collection creation and document indexing with proper schema.
"""
import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
    TextIndexParams,
    TokenizerType,
    OptimizersConfigDiff,
    HnswConfigDiff
)
from openai import OpenAI

from .chunker import Chunk


@dataclass
class IndexerConfig:
    """Configuration for the Qdrant indexer."""
    # Qdrant connection
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    collection_name: str = "financial_10k_reports"
    
    # Embedding
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    
    # Indexing
    batch_size: int = 100
    on_disk: bool = False
    
    # HNSW parameters for better recall
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100


class QdrantIndexer:
    """
    Indexes financial document chunks into Qdrant.
    
    Features:
    - Proper schema with payload indexes
    - Batch embedding and upsert
    - Deduplication support
    - Multi-modal content handling
    """
    
    def __init__(self, config: IndexerConfig):
        """Initialize the indexer."""
        self.config = config
        
        # Initialize clients
        self.qdrant = QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key
        )
        self.openai = OpenAI(api_key=config.openai_api_key)
        
        self._collection_created = False
    
    def ensure_collection(self, recreate: bool = False) -> bool:
        """
        Ensure the collection exists with proper schema.
        
        Args:
            recreate: Whether to delete and recreate if exists
            
        Returns:
            True if collection was created/exists
        """
        collection_name = self.config.collection_name
        
        # Check if exists
        collections = self.qdrant.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        
        if exists and recreate:
            print(f"🗑️  Deleting existing collection: {collection_name}")
            self.qdrant.delete_collection(collection_name)
            exists = False
        
        if not exists:
            print(f"📦 Creating collection: {collection_name}")
            
            # Create collection with optimized settings
            self.qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.config.embedding_dimension,
                    distance=Distance.COSINE,
                    on_disk=self.config.on_disk
                ),
                hnsw_config=HnswConfigDiff(
                    m=self.config.hnsw_m,
                    ef_construct=self.config.hnsw_ef_construct
                ),
                optimizers_config=OptimizersConfigDiff(
                    indexing_threshold=10000
                )
            )
            
            # Create payload indexes for filtering
            self._create_payload_indexes()
            
            print(f"   ✅ Collection created with indexes")
        
        self._collection_created = True
        return True
    
    def _create_payload_indexes(self):
        """Create indexes on payload fields for efficient filtering."""
        collection_name = self.config.collection_name
        
        # Keyword indexes for exact matching
        keyword_fields = [
            "company",
            "year", 
            "section",
            "content_type",
            "filing_type"
        ]
        
        for field in keyword_fields:
            try:
                self.qdrant.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD
                )
            except Exception:
                pass  # Index might already exist
        
        # Boolean index
        try:
            self.qdrant.create_payload_index(
                collection_name=collection_name,
                field_name="has_financial_data",
                field_schema=PayloadSchemaType.BOOL
            )
        except Exception:
            pass
        
        # Float index for importance
        try:
            self.qdrant.create_payload_index(
                collection_name=collection_name,
                field_name="importance_score",
                field_schema=PayloadSchemaType.FLOAT
            )
        except Exception:
            pass
        
        # Integer indexes
        int_fields = ["page_start", "page_end", "token_estimate"]
        for field in int_fields:
            try:
                self.qdrant.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.INTEGER
                )
            except Exception:
                pass
        
        # Full-text index on content for hybrid search
        try:
            self.qdrant.create_payload_index(
                collection_name=collection_name,
                field_name="content",
                field_schema=TextIndexParams(
                    type="text",
                    tokenizer=TokenizerType.WORD,
                    min_token_len=2,
                    max_token_len=20,
                    lowercase=True
                )
            )
        except Exception:
            pass
    
    def index_chunks(
        self, 
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Index a list of chunks into Qdrant.
        
        Args:
            chunks: List of Chunk objects to index
            show_progress: Whether to show progress
            
        Returns:
            Indexing statistics
        """
        if not self._collection_created:
            self.ensure_collection()
        
        stats = {
            "total": len(chunks),
            "indexed": 0,
            "skipped": 0,
            "errors": 0,
            "batches": 0
        }
        
        # Process in batches
        for i in range(0, len(chunks), self.config.batch_size):
            batch = chunks[i:i + self.config.batch_size]
            
            try:
                # Generate embeddings for batch
                embeddings = self._generate_embeddings([c.embedding_text for c in batch])
                
                # Create points
                points = []
                for chunk, embedding in zip(batch, embeddings):
                    point = self._create_point(chunk, embedding)
                    if point:
                        points.append(point)
                
                # Upsert to Qdrant
                if points:
                    self.qdrant.upsert(
                        collection_name=self.config.collection_name,
                        points=points
                    )
                    stats["indexed"] += len(points)
                
                stats["batches"] += 1
                
                if show_progress:
                    print(f"   📤 Indexed batch {stats['batches']}: {len(points)} chunks")
                    
            except Exception as e:
                stats["errors"] += len(batch)
                print(f"   ❌ Batch error: {e}")
        
        return stats
    
    def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        # Clean and truncate texts
        clean_texts = []
        for text in texts:
            # Truncate to max tokens (roughly 8000 chars for safety)
            clean = text[:8000] if text else ""
            clean_texts.append(clean)
        
        response = self.openai.embeddings.create(
            model=self.config.embedding_model,
            input=clean_texts
        )
        
        return [item.embedding for item in response.data]
    
    def _create_point(self, chunk: Chunk, embedding: List[float]) -> Optional[PointStruct]:
        """Create a Qdrant point from a chunk."""
        try:
            # Generate unique ID
            point_id = self._generate_point_id(chunk)
            
            # Build payload
            payload = {
                # Core identifiers
                "chunk_id": chunk.chunk_id,
                "company": chunk.company,
                "year": chunk.year,
                "section": chunk.section,
                "content_type": chunk.content_type,
                "filing_type": "10-K",
                
                # Content
                "content": chunk.content,
                "embedding_text": chunk.embedding_text,
                
                # Position
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_index": chunk.chunk_index,
                
                # Quality metrics
                "token_estimate": chunk.token_estimate,
                "has_financial_data": chunk.has_financial_data,
                "importance_score": chunk.importance_score,
                
                # Source metadata
                "source_file": chunk.metadata.get("source_file", ""),
                "extraction_type": chunk.metadata.get("extraction_type", "text")
            }
            
            # Add table-specific metadata
            if chunk.content_type == "table":
                payload["table_type"] = chunk.metadata.get("table_type", "unknown")
                payload["table_rows"] = chunk.metadata.get("rows", 0)
                payload["table_cols"] = chunk.metadata.get("cols", 0)
            
            # Add image-specific metadata
            if chunk.content_type in ["image", "chart"]:
                payload["is_chart"] = chunk.metadata.get("is_chart", False)
            
            return PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            )
            
        except Exception as e:
            print(f"   ⚠️ Error creating point: {e}")
            return None
    
    def _generate_point_id(self, chunk: Chunk) -> str:
        """Generate a unique point ID."""
        # Use chunk_id as base for consistency
        id_string = f"{chunk.chunk_id}_{chunk.company}_{chunk.year}"
        return hashlib.md5(id_string.encode()).hexdigest()
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            info = self.qdrant.get_collection(self.config.collection_name)
            
            return {
                "points_count": info.points_count,
                "indexed_vectors_count": info.indexed_vectors_count,
                "status": info.status.name,
                "optimizer_status": info.optimizer_status.status.name if info.optimizer_status else "unknown"
            }
        except Exception as e:
            return {"error": str(e)}
    
    def get_company_stats(self) -> Dict[str, int]:
        """Get document counts per company."""
        stats = {}
        
        try:
            # Scroll through all points to count by company
            # In production, you'd use aggregation or separate tracking
            offset = None
            
            while True:
                results = self.qdrant.scroll(
                    collection_name=self.config.collection_name,
                    limit=1000,
                    offset=offset,
                    with_payload=["company"]
                )
                
                points, offset = results
                
                for point in points:
                    company = point.payload.get("company", "Unknown")
                    stats[company] = stats.get(company, 0) + 1
                
                if offset is None:
                    break
            
        except Exception as e:
            print(f"Error getting company stats: {e}")
        
        return stats
    
    def delete_company_documents(self, company: str) -> int:
        """Delete all documents for a specific company."""
        try:
            result = self.qdrant.delete(
                collection_name=self.config.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="company",
                            match=MatchValue(value=company)
                        )
                    ]
                )
            )
            print(f"🗑️  Deleted documents for {company}")
            return 1
        except Exception as e:
            print(f"Error deleting company documents: {e}")
            return 0
    
    def search_similar(
        self,
        query: str,
        limit: int = 10,
        company: Optional[str] = None,
        year: Optional[str] = None,
        section: Optional[str] = None,
        content_type: Optional[str] = None,
        min_score: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            limit: Max results
            company: Filter by company
            year: Filter by year
            section: Filter by section
            content_type: Filter by content type
            min_score: Minimum similarity score
            
        Returns:
            List of matching documents
        """
        # Generate query embedding
        embeddings = self._generate_embeddings([query])
        query_embedding = embeddings[0]
        
        # Build filter
        filter_conditions = []
        
        if company:
            filter_conditions.append(
                FieldCondition(key="company", match=MatchValue(value=company))
            )
        if year:
            filter_conditions.append(
                FieldCondition(key="year", match=MatchValue(value=year))
            )
        if section:
            filter_conditions.append(
                FieldCondition(key="section", match=MatchValue(value=section))
            )
        if content_type:
            filter_conditions.append(
                FieldCondition(key="content_type", match=MatchValue(value=content_type))
            )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        # Search
        results = self.qdrant.search(
            collection_name=self.config.collection_name,
            query_vector=query_embedding,
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_score
        )
        
        # Format results
        formatted = []
        for r in results:
            formatted.append({
                "id": r.id,
                "score": r.score,
                "content": r.payload.get("content", ""),
                "company": r.payload.get("company", ""),
                "year": r.payload.get("year", ""),
                "section": r.payload.get("section", ""),
                "content_type": r.payload.get("content_type", ""),
                "page": r.payload.get("page_start", 0),
                "metadata": r.payload
            })
        
        return formatted
