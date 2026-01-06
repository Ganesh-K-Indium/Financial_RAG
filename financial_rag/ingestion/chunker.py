"""
Smart Chunking Strategy for Financial Documents.
Section-aware chunking with overlap and context preservation.
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .extractor import ExtractedContent, ExtractedDocument, ContentType, Section10K


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"
    SECTION_BASED = "section_based"
    HYBRID = "hybrid"


@dataclass
class Chunk:
    """A chunk of content ready for embedding and indexing."""
    chunk_id: str
    content: str
    embedding_text: str
    metadata: Dict[str, Any]
    
    # Context
    company: str
    year: str
    section: str
    content_type: str
    
    # Position
    page_start: int
    page_end: int
    chunk_index: int
    
    # Quality
    token_estimate: int
    has_financial_data: bool
    importance_score: float


@dataclass
class ChunkingConfig:
    """Configuration for chunking behavior."""
    strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE  # Use fixed size to reduce memory
    
    # Size parameters
    max_chunk_size: int = 1500  # Max characters per chunk
    min_chunk_size: int = 200   # Min characters per chunk
    chunk_overlap: int = 150    # Overlap between chunks
    
    # Token estimation (rough: 4 chars ≈ 1 token)
    target_tokens: int = 400
    max_tokens: int = 500
    
    # Table handling
    keep_tables_intact: bool = True
    max_table_rows: int = 50
    
    # Section handling
    preserve_section_boundaries: bool = True
    add_section_context: bool = True
    
    # Financial data
    boost_financial_content: bool = True
    financial_importance_boost: float = 1.5


class SmartChunker:
    """
    Smart chunking for financial documents.
    
    Features:
    - Section-aware chunking
    - Table preservation
    - Financial data prioritization
    - Semantic boundary detection
    - Context injection
    """
    
    # Semantic break points
    BREAK_PATTERNS = [
        r"\n\n+",                          # Double newlines
        r"(?<=[.!?])\s+(?=[A-Z])",          # Sentence boundaries
        r"(?<=\n)(?=•|\-|\*|\d+\.)",       # List items
        r"(?<=\n)(?=[A-Z][a-z]+:)",         # Labels
    ]
    
    # Financial keywords for importance scoring
    FINANCIAL_KEYWORDS = [
        "revenue", "income", "profit", "loss", "margin",
        "eps", "earnings", "cash flow", "assets", "liabilities",
        "growth", "decline", "increase", "decrease",
        "million", "billion", "percent", "%",
        "quarter", "fiscal", "year-over-year", "yoy",
        "guidance", "outlook", "forecast"
    ]
    
    # Footnote patterns to detect and preserve
    FOOTNOTE_PATTERNS = [
        r'\(\d+\)',  # (1), (2), etc.
        r'\[\d+\]',  # [1], [2], etc.
        r'Note\s+\d+',  # Note 1, Note 2, etc.
        r'Footnote\s+\d+',  # Footnote 1, etc.
        r'See\s+Note\s+\d+',  # See Note 1, etc.
        r'\*+',  # *, **, etc. for table footnotes
    ]
    
    def __init__(self, config: Optional[ChunkingConfig] = None):
        """Initialize the chunker with configuration."""
        self.config = config or ChunkingConfig()
    
    def chunk_document(self, document: ExtractedDocument) -> List[Chunk]:
        """
        Chunk an entire extracted document.
        
        Args:
            document: ExtractedDocument to chunk
            
        Returns:
            List of Chunks ready for indexing
        """
        chunks = []
        chunk_index = 0
        
        # Group contents by section
        section_groups = self._group_by_section(document.contents)
        
        for section, contents in section_groups.items():
            # Separate tables from text
            tables = [c for c in contents if c.content_type == ContentType.TABLE]
            texts = [c for c in contents if c.content_type in [ContentType.TEXT, ContentType.HEADING]]
            images = [c for c in contents if c.content_type in [ContentType.IMAGE, ContentType.CHART]]
            
            # Chunk text content
            text_chunks = self._chunk_text_contents(
                texts, section, document, chunk_index
            )
            chunks.extend(text_chunks)
            chunk_index += len(text_chunks)
            
            # Handle tables
            table_chunks = self._chunk_tables(
                tables, section, document, chunk_index
            )
            chunks.extend(table_chunks)
            chunk_index += len(table_chunks)
            
            # Handle images with descriptions
            image_chunks = self._chunk_images(
                images, section, document, chunk_index
            )
            chunks.extend(image_chunks)
            chunk_index += len(image_chunks)
        
        # Calculate importance scores
        chunks = self._calculate_importance_scores(chunks)
        
        print(f"   📦 Created {len(chunks)} chunks from {document.company}")
        
        return chunks
    
    def _group_by_section(
        self, 
        contents: List[ExtractedContent]
    ) -> Dict[Section10K, List[ExtractedContent]]:
        """Group contents by their section."""
        groups: Dict[Section10K, List[ExtractedContent]] = {}
        
        for content in contents:
            section = content.section
            if section not in groups:
                groups[section] = []
            groups[section].append(content)
        
        return groups
    
    def _chunk_text_contents(
        self,
        contents: List[ExtractedContent],
        section: Section10K,
        document: ExtractedDocument,
        start_index: int
    ) -> List[Chunk]:
        """Chunk text contents with semantic awareness."""
        if not contents:
            return []
        
        chunks = []
        
        # Combine all text with page markers
        combined_parts = []
        for content in contents:
            combined_parts.append({
                "text": content.content,
                "page": content.page_number,
                "is_heading": content.content_type == ContentType.HEADING
            })
        
        # Apply chunking strategy
        if self.config.strategy == ChunkingStrategy.FIXED_SIZE:
            raw_chunks = self._fixed_size_chunk(combined_parts)
        elif self.config.strategy == ChunkingStrategy.SEMANTIC:
            raw_chunks = self._semantic_chunk(combined_parts)
        else:  # HYBRID or SECTION_BASED
            raw_chunks = self._hybrid_chunk(combined_parts)
        
        # Convert to Chunk objects
        for i, raw_chunk in enumerate(raw_chunks):
            chunk_id = self._generate_chunk_id(
                document.company, 
                document.year, 
                section.value, 
                start_index + i
            )
            
            # Create embedding text with context
            embedding_text = self._create_embedding_text(
                raw_chunk["text"],
                section,
                document.company,
                document.year
            )
            
            chunk = Chunk(
                chunk_id=chunk_id,
                content=raw_chunk["text"],
                embedding_text=embedding_text,
                metadata={
                    "source_file": document.file_path,
                    "extraction_type": "text",
                    **document.metadata
                },
                company=document.company,
                year=document.year,
                section=section.value,
                content_type="text",
                page_start=raw_chunk["page_start"],
                page_end=raw_chunk["page_end"],
                chunk_index=start_index + i,
                token_estimate=len(raw_chunk["text"]) // 4,
                has_financial_data=self._has_financial_data(raw_chunk["text"]),
                importance_score=0.0  # Calculated later
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_tables(
        self,
        tables: List[ExtractedContent],
        section: Section10K,
        document: ExtractedDocument,
        start_index: int
    ) -> List[Chunk]:
        """Chunk table contents, keeping tables intact when possible."""
        chunks = []
        
        for i, table in enumerate(tables):
            # Check if table needs to be split
            table_content = table.content
            
            if len(table_content) > self.config.max_chunk_size and not self.config.keep_tables_intact:
                # Split large tables by rows
                table_chunks = self._split_large_table(table, section, document, start_index + i)
                chunks.extend(table_chunks)
            else:
                # Keep table intact
                chunk_id = self._generate_chunk_id(
                    document.company,
                    document.year,
                    section.value,
                    start_index + i,
                    "table"
                )
                
                # Create rich embedding text for table
                embedding_text = self._create_table_embedding_text(
                    table,
                    section,
                    document.company,
                    document.year
                )
                
                chunk = Chunk(
                    chunk_id=chunk_id,
                    content=table_content,
                    embedding_text=embedding_text,
                    metadata={
                        "source_file": document.file_path,
                        "extraction_type": "table",
                        "table_type": table.metadata.get("table_type", "unknown"),
                        "rows": table.metadata.get("rows", 0),
                        "cols": table.metadata.get("cols", 0),
                        "is_financial": table.metadata.get("is_financial", False),
                        **document.metadata
                    },
                    company=document.company,
                    year=document.year,
                    section=section.value,
                    content_type="table",
                    page_start=table.page_number,
                    page_end=table.page_number,
                    chunk_index=start_index + i,
                    token_estimate=len(table_content) // 4,
                    has_financial_data=table.metadata.get("is_financial", False),
                    importance_score=0.0
                )
                
                chunks.append(chunk)
        
        return chunks
    
    def _chunk_images(
        self,
        images: List[ExtractedContent],
        section: Section10K,
        document: ExtractedDocument,
        start_index: int
    ) -> List[Chunk]:
        """Create chunks for images with descriptions."""
        chunks = []
        
        for i, image in enumerate(images):
            # Only create chunks for images with descriptions
            if not image.image_description:
                continue
            
            chunk_id = self._generate_chunk_id(
                document.company,
                document.year,
                section.value,
                start_index + i,
                "image"
            )
            
            content = f"[{image.content_type.value.upper()}]\n{image.image_description}"
            
            embedding_text = f"{document.company} {document.year} {section.value}: {image.image_description}"
            
            chunk = Chunk(
                chunk_id=chunk_id,
                content=content,
                embedding_text=embedding_text,
                metadata={
                    "source_file": document.file_path,
                    "extraction_type": image.content_type.value,
                    "image_width": image.metadata.get("width"),
                    "image_height": image.metadata.get("height"),
                    "is_chart": image.metadata.get("is_chart", False),
                    **document.metadata
                },
                company=document.company,
                year=document.year,
                section=section.value,
                content_type=image.content_type.value,
                page_start=image.page_number,
                page_end=image.page_number,
                chunk_index=start_index + i,
                token_estimate=len(content) // 4,
                has_financial_data=image.metadata.get("is_chart", False),
                importance_score=0.0
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _fixed_size_chunk(
        self, 
        parts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Simple fixed-size chunking with overlap."""
        chunks = []
        
        # Combine all text
        full_text = "\n".join(p["text"] for p in parts)
        pages = [p["page"] for p in parts]
        
        start = 0
        while start < len(full_text):
            end = min(start + self.config.max_chunk_size, len(full_text))
            
            # Try to end at a sentence boundary
            if end < len(full_text):
                # Look for sentence end
                for boundary in [". ", ".\n", "! ", "? "]:
                    last_boundary = full_text.rfind(boundary, start, end)
                    if last_boundary > start + self.config.min_chunk_size:
                        end = last_boundary + 1
                        break
            
            chunk_text = full_text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page_start": pages[0] if pages else 1,
                    "page_end": pages[-1] if pages else 1
                })
            
            start = end - self.config.chunk_overlap
        
        return chunks
    
    def _semantic_chunk(
        self, 
        parts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Semantic chunking based on content boundaries."""
        chunks = []
        current_chunk = []
        current_length = 0
        page_start = parts[0]["page"] if parts else 1
        
        for part in parts:
            text = part["text"]
            page = part["page"]
            is_heading = part.get("is_heading", False)
            
            # Headings start new chunks
            if is_heading and current_chunk:
                chunk_text = "\n".join(current_chunk)
                if len(chunk_text) >= self.config.min_chunk_size:
                    chunks.append({
                        "text": chunk_text,
                        "page_start": page_start,
                        "page_end": page
                    })
                current_chunk = []
                current_length = 0
                page_start = page
            
            # Split by semantic boundaries if too long
            if current_length + len(text) > self.config.max_chunk_size:
                # Save current chunk
                if current_chunk:
                    chunk_text = "\n".join(current_chunk)
                    chunks.append({
                        "text": chunk_text,
                        "page_start": page_start,
                        "page_end": page
                    })
                current_chunk = []
                current_length = 0
                page_start = page
                
                # Split the text itself if needed
                if len(text) > self.config.max_chunk_size:
                    sub_chunks = self._split_by_sentences(text, page)
                    chunks.extend(sub_chunks[:-1])
                    if sub_chunks:
                        current_chunk = [sub_chunks[-1]["text"]]
                        current_length = len(sub_chunks[-1]["text"])
                else:
                    current_chunk = [text]
                    current_length = len(text)
            else:
                current_chunk.append(text)
                current_length += len(text)
        
        # Don't forget the last chunk
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            if len(chunk_text) >= self.config.min_chunk_size:
                chunks.append({
                    "text": chunk_text,
                    "page_start": page_start,
                    "page_end": parts[-1]["page"] if parts else 1
                })
        
        return chunks
    
    def _hybrid_chunk(
        self, 
        parts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Hybrid chunking: semantic with size constraints."""
        # Start with semantic chunking
        chunks = self._semantic_chunk(parts)
        
        # Then apply size constraints
        final_chunks = []
        for chunk in chunks:
            if len(chunk["text"]) > self.config.max_chunk_size:
                # Split oversized chunks
                sub_chunks = self._fixed_size_chunk([{
                    "text": chunk["text"],
                    "page": chunk["page_start"]
                }])
                final_chunks.extend(sub_chunks)
            elif len(chunk["text"]) < self.config.min_chunk_size and final_chunks:
                # Merge undersized chunks with previous
                final_chunks[-1]["text"] += "\n" + chunk["text"]
                final_chunks[-1]["page_end"] = chunk["page_end"]
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def _split_by_sentences(
        self, 
        text: str, 
        page: int
    ) -> List[Dict[str, Any]]:
        """Split text into chunks by sentence boundaries."""
        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current = []
        current_len = 0
        
        for sentence in sentences:
            if current_len + len(sentence) > self.config.max_chunk_size and current:
                chunks.append({
                    "text": " ".join(current),
                    "page_start": page,
                    "page_end": page
                })
                current = []
                current_len = 0
            
            current.append(sentence)
            current_len += len(sentence)
        
        if current:
            chunks.append({
                "text": " ".join(current),
                "page_start": page,
                "page_end": page
            })
        
        return chunks
    
    def _split_large_table(
        self,
        table: ExtractedContent,
        section: Section10K,
        document: ExtractedDocument,
        start_index: int
    ) -> List[Chunk]:
        """Split a large table into multiple chunks."""
        chunks = []
        
        lines = table.content.split("\n")
        if len(lines) < 3:  # Header + separator + at least one row
            return []
        
        header = lines[:2]  # Header row + separator
        data_rows = lines[2:]
        
        # Split data rows into groups
        rows_per_chunk = self.config.max_table_rows
        
        for i in range(0, len(data_rows), rows_per_chunk):
            chunk_rows = data_rows[i:i + rows_per_chunk]
            chunk_content = "\n".join(header + chunk_rows)
            
            chunk_id = self._generate_chunk_id(
                document.company,
                document.year,
                section.value,
                start_index,
                f"table_part_{i // rows_per_chunk}"
            )
            
            chunk = Chunk(
                chunk_id=chunk_id,
                content=chunk_content,
                embedding_text=self._create_table_embedding_text(
                    table, section, document.company, document.year
                ),
                metadata={
                    "source_file": document.file_path,
                    "extraction_type": "table_segment",
                    "table_type": table.metadata.get("table_type"),
                    "segment": i // rows_per_chunk,
                    **document.metadata
                },
                company=document.company,
                year=document.year,
                section=section.value,
                content_type="table",
                page_start=table.page_number,
                page_end=table.page_number,
                chunk_index=start_index + (i // rows_per_chunk),
                token_estimate=len(chunk_content) // 4,
                has_financial_data=table.metadata.get("is_financial", False),
                importance_score=0.0
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _create_embedding_text(
        self,
        text: str,
        section: Section10K,
        company: str,
        year: str
    ) -> str:
        """Create optimized text for embedding."""
        section_name = section.value.replace("_", " ").replace("item", "Item")
        
        # Add context prefix
        prefix = f"{company} {year} 10-K {section_name}:"
        
        # Clean and normalize text
        clean_text = re.sub(r'\s+', ' ', text).strip()
        
        return f"{prefix} {clean_text}"
    
    def _create_table_embedding_text(
        self,
        table: ExtractedContent,
        section: Section10K,
        company: str,
        year: str
    ) -> str:
        """
        Create embedding text for a table with enhanced context.
        
        Human analysts understand tables in context of:
        - What the table shows (revenue, assets, etc.)
        - Column headers (time periods, metrics)
        - Row labels (line items)
        - Footnote references (critical context)
        """
        table_type = table.metadata.get("table_type", "financial data")
        headers = table.metadata.get("headers", [])
        
        parts = [
            f"{company} {year} 10-K",
            section.value.replace("_", " "),
            f"Table: {table_type}"
        ]
        
        if headers:
            parts.append(f"Columns: {', '.join(str(h) for h in headers if h)}")
        
        # Extract and preserve footnote references
        footnote_refs = self._extract_footnote_references(table.content)
        if footnote_refs:
            parts.append(f"Footnotes: {', '.join(footnote_refs)}")
        
        # Add first few rows as context with preserved structure
        lines = table.content.split("\n")[2:5]  # Skip header and separator
        if lines:
            parts.append("Data: " + " | ".join(lines))
        
        # Extract key metrics from table
        metrics = self._extract_table_metrics(table.content, headers)
        if metrics:
            parts.append(f"Key metrics: {', '.join(metrics)}")
        
        return " | ".join(parts)
    
    def _extract_footnote_references(self, text: str) -> List[str]:
        """Extract footnote references from text."""
        references = []
        for pattern in self.FOOTNOTE_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            references.extend(matches)
        return list(set(references))[:10]  # Limit to 10 unique refs
    
    def _extract_table_metrics(self, content: str, headers: List[str]) -> List[str]:
        """Extract key financial metrics mentioned in table."""
        metrics = []
        content_lower = content.lower()
        
        # Common financial statement line items
        key_items = [
            "revenue", "sales", "income", "ebitda", "earnings",
            "assets", "liabilities", "equity", "cash", "debt",
            "margin", "growth", "return", "ratio"
        ]
        
        for item in key_items:
            if item in content_lower:
                metrics.append(item)
        
        return metrics[:8]  # Limit to 8 metrics
    
    def _has_financial_data(self, text: str) -> bool:
        """Check if text contains financial data."""
        text_lower = text.lower()
        
        # Check for financial keywords
        keyword_count = sum(
            1 for kw in self.FINANCIAL_KEYWORDS 
            if kw in text_lower
        )
        
        # Check for numbers with $ or %
        has_money = bool(re.search(r'\$[\d,]+', text))
        has_percent = bool(re.search(r'\d+\.?\d*\s*%', text))
        
        return keyword_count >= 2 or has_money or has_percent
    
    def _calculate_importance_scores(self, chunks: List[Chunk]) -> List[Chunk]:
        """Calculate importance scores for all chunks."""
        for chunk in chunks:
            score = 0.5  # Base score
            
            # Boost for financial data
            if chunk.has_financial_data:
                score += 0.2
            
            # Boost for key sections
            important_sections = [
                "item_7_md_and_a",
                "item_8_financial_statements",
                "item_1a_risk_factors",
                "item_1_business"
            ]
            if chunk.section in important_sections:
                score += 0.15
            
            # Boost for tables
            if chunk.content_type == "table":
                score += 0.1
            
            # Boost for charts
            if chunk.content_type == "chart":
                score += 0.15
            
            # Penalize very short chunks
            if chunk.token_estimate < 50:
                score -= 0.1
            
            chunk.importance_score = min(1.0, max(0.0, score))
        
        return chunks
    
    def _generate_chunk_id(
        self,
        company: str,
        year: str,
        section: str,
        index: int,
        suffix: str = ""
    ) -> str:
        """Generate unique chunk ID."""
        import hashlib
        
        id_parts = [company, year, section, str(index)]
        if suffix:
            id_parts.append(suffix)
        
        id_string = "_".join(id_parts)
        hash_suffix = hashlib.md5(id_string.encode()).hexdigest()[:8]
        
        return f"{company.lower().replace(' ', '_')}_{year}_{section}_{index}_{hash_suffix}"
