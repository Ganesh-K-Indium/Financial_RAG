"""
Multi-Modal PDF Extractor for 10-K Reports.
Extracts text, tables, and images with structure awareness.
"""
import os
import re
import base64
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import fitz  # PyMuPDF
from PIL import Image
import io


class ContentType(Enum):
    """Types of content extracted from PDFs."""
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CHART = "chart"
    HEADING = "heading"


class Section10K(Enum):
    """Standard 10-K sections for classification."""
    COVER = "cover"
    BUSINESS = "item_1_business"
    RISK_FACTORS = "item_1a_risk_factors"
    UNRESOLVED_STAFF_COMMENTS = "item_1b_unresolved_comments"
    CYBERSECURITY = "item_1c_cybersecurity"
    PROPERTIES = "item_2_properties"
    LEGAL_PROCEEDINGS = "item_3_legal_proceedings"
    MINE_SAFETY = "item_4_mine_safety"
    MARKET_INFO = "item_5_market_info"
    SELECTED_FINANCIAL = "item_6_selected_financial"
    MD_AND_A = "item_7_md_and_a"
    QUANTITATIVE_MARKET_RISK = "item_7a_quantitative_market_risk"
    FINANCIAL_STATEMENTS = "item_8_financial_statements"
    CHANGES_DISAGREEMENTS = "item_9_changes_disagreements"
    CONTROLS_PROCEDURES = "item_9a_controls_procedures"
    OTHER_INFO = "item_9b_other_info"
    DIRECTORS_OFFICERS = "item_10_directors_officers"
    EXECUTIVE_COMPENSATION = "item_11_executive_compensation"
    SECURITY_OWNERSHIP = "item_12_security_ownership"
    RELATIONSHIPS = "item_13_relationships"
    ACCOUNTANT_FEES = "item_14_accountant_fees"
    EXHIBITS = "item_15_exhibits"
    FORM_10K_SUMMARY = "item_16_summary"
    SIGNATURES = "signatures"
    NOTES = "notes_to_financial_statements"
    UNKNOWN = "unknown"


@dataclass
class ExtractedContent:
    """Represents a piece of extracted content."""
    content_type: ContentType
    content: str
    page_number: int
    section: Section10K
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding_text: str = ""  # Text optimized for embedding
    image_data: Optional[bytes] = None
    image_description: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    confidence: float = 1.0


@dataclass
class ExtractedDocument:
    """Complete extracted document with all content."""
    file_path: str
    company: str
    year: str
    total_pages: int
    contents: List[ExtractedContent]
    metadata: Dict[str, Any]


class PDFExtractor:
    """
    Multi-modal PDF extractor for 10-K reports.
    
    Extracts:
    - Text with section classification
    - Tables with structure preservation
    - Images/charts with descriptions
    - Metadata (company, year, sections)
    """
    
    # Section detection patterns
    SECTION_PATTERNS = {
        Section10K.BUSINESS: [
            r"(?i)item\s*1[\.\s\-]+business",
            r"(?i)part\s*i.*item\s*1[\.\s]+business"
        ],
        Section10K.RISK_FACTORS: [
            r"(?i)item\s*1a[\.\s\-]+risk\s*factors",
            r"(?i)risk\s*factors"
        ],
        Section10K.UNRESOLVED_STAFF_COMMENTS: [
            r"(?i)item\s*1b[\.\s\-]+unresolved\s*staff\s*comments"
        ],
        Section10K.CYBERSECURITY: [
            r"(?i)item\s*1c[\.\s\-]+cybersecurity"
        ],
        Section10K.PROPERTIES: [
            r"(?i)item\s*2[\.\s\-]+properties"
        ],
        Section10K.LEGAL_PROCEEDINGS: [
            r"(?i)item\s*3[\.\s\-]+legal\s*proceedings"
        ],
        Section10K.MARKET_INFO: [
            r"(?i)item\s*5[\.\s\-]+market",
            r"(?i)market\s*for\s*registrant"
        ],
        Section10K.MD_AND_A: [
            r"(?i)item\s*7[\.\s\-]+management.*discussion",
            r"(?i)management.*discussion\s*and\s*analysis",
            r"(?i)md&a"
        ],
        Section10K.QUANTITATIVE_MARKET_RISK: [
            r"(?i)item\s*7a[\.\s\-]+quantitative.*market\s*risk"
        ],
        Section10K.FINANCIAL_STATEMENTS: [
            r"(?i)item\s*8[\.\s\-]+financial\s*statements",
            r"(?i)consolidated\s*statements\s*of\s*operations",
            r"(?i)consolidated\s*balance\s*sheets",
            r"(?i)consolidated\s*statements\s*of\s*cash\s*flows"
        ],
        Section10K.CONTROLS_PROCEDURES: [
            r"(?i)item\s*9a[\.\s\-]+controls\s*and\s*procedures"
        ],
        Section10K.DIRECTORS_OFFICERS: [
            r"(?i)item\s*10[\.\s\-]+directors.*officers"
        ],
        Section10K.EXECUTIVE_COMPENSATION: [
            r"(?i)item\s*11[\.\s\-]+executive\s*compensation"
        ],
        Section10K.EXHIBITS: [
            r"(?i)item\s*15[\.\s\-]+exhibits",
            r"(?i)exhibit\s*index"
        ],
        Section10K.NOTES: [
            r"(?i)notes\s*to\s*consolidated\s*financial\s*statements",
            r"(?i)notes\s*to\s*financial\s*statements"
        ],
        Section10K.SIGNATURES: [
            r"(?i)signatures"
        ]
    }
    
    # Financial table indicators
    TABLE_INDICATORS = [
        r"(?i)in\s*millions",
        r"(?i)in\s*thousands",
        r"(?i)in\s*billions",
        r"\$[\d,]+",
        r"(?i)fiscal\s*year",
        r"(?i)year\s*ended",
        r"(?i)three\s*months\s*ended",
        r"(?i)december\s*31|june\s*30|march\s*31|september\s*30"
    ]
    
    # Important financial statement patterns
    FINANCIAL_STATEMENT_PATTERNS = [
        r"(?i)consolidated\s*statements?\s*of\s*operations",
        r"(?i)consolidated\s*statements?\s*of\s*income",
        r"(?i)consolidated\s*balance\s*sheets?",
        r"(?i)consolidated\s*statements?\s*of\s*cash\s*flows?",
        r"(?i)consolidated\s*statements?\s*of\s*stockholders",
        r"(?i)consolidated\s*statements?\s*of\s*comprehensive\s*income"
    ]
    
    def __init__(
        self,
        extract_images: bool = True,
        min_image_size: int = 100,
        ocr_enabled: bool = False,
        vision_model: str = "gpt-4o",
        openai_api_key: Optional[str] = None
    ):
        """
        Initialize the PDF extractor.
        
        Args:
            extract_images: Whether to extract and process images
            min_image_size: Minimum image dimension to extract
            ocr_enabled: Whether to use OCR for scanned pages
            vision_model: OpenAI model for image description
            openai_api_key: API key for vision processing
        """
        self.extract_images = extract_images
        self.min_image_size = min_image_size
        self.ocr_enabled = ocr_enabled
        self.vision_model = vision_model
        self.openai_api_key = openai_api_key
        
        self._current_section = Section10K.COVER
    
    def extract(self, pdf_path: str) -> ExtractedDocument:
        """
        Extract all content from a 10-K PDF.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            ExtractedDocument with all content
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Extract company name and year from filename
        company, year = self._parse_filename(pdf_path.name)
        
        doc = fitz.open(str(pdf_path))
        contents: List[ExtractedContent] = []
        
        print(f"📄 Extracting: {pdf_path.name} ({doc.page_count} pages)")
        
        # Store page count before closing
        total_pages = doc.page_count
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            
            # Extract text blocks
            text_contents = self._extract_text_blocks(page, page_num + 1)
            contents.extend(text_contents)
            
            # Extract tables
            table_contents = self._extract_tables(page, page_num + 1)
            contents.extend(table_contents)
            
            # Extract images if enabled
            if self.extract_images:
                image_contents = self._extract_images(page, page_num + 1)
                contents.extend(image_contents)
        
        doc.close()
        
        # Post-process: update sections based on document flow
        contents = self._assign_sections(contents)
        
        # Generate document metadata
        doc_metadata = self._generate_document_metadata(pdf_path, company, year, contents)
        
        print(f"   ✅ Extracted {len(contents)} content blocks")
        
        return ExtractedDocument(
            file_path=str(pdf_path),
            company=company,
            year=year,
            total_pages=total_pages,
            contents=contents,
            metadata=doc_metadata
        )
    
    def _parse_filename(self, filename: str) -> Tuple[str, str]:
        """Extract company name and year from filename."""
        # Remove extension
        name = Path(filename).stem
        
        # Try to find year in filename
        year_match = re.search(r'20\d{2}', name)
        year = year_match.group() if year_match else "2024"  # Default to current
        
        # Clean company name
        company = re.sub(r'20\d{2}', '', name)
        company = re.sub(r'[-_]', ' ', company)
        company = company.strip()
        
        # Map common variations
        company_mapping = {
            "AMAZON": "Amazon",
            "BERKSHIRE": "Berkshire Hathaway",
            "GOOGLE": "Alphabet (Google)",
            "JP MORGAN": "JPMorgan Chase",
            "Jonson and Jonson": "Johnson & Johnson",
            "META": "Meta Platforms",
            "Microsoft": "Microsoft",
            "NVIDIA": "NVIDIA",
            "PFIZER": "Pfizer",
            "TESLA": "Tesla",
            "VISA": "Visa",
            "WALMART": "Walmart"
        }
        
        company = company_mapping.get(company, company)
        
        return company, year
    
    def _extract_text_blocks(self, page: fitz.Page, page_num: int) -> List[ExtractedContent]:
        """Extract text blocks with structure awareness."""
        contents = []
        
        # Get text blocks with position info
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        
        for block in blocks:
            if block.get("type") != 0:  # Skip non-text blocks
                continue
            
            # Extract text from spans
            text_parts = []
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text_parts.append(span.get("text", ""))
            
            text = " ".join(text_parts).strip()
            
            if not text or len(text) < 10:
                continue
            
            # Detect content type
            content_type = self._classify_text_block(text, block)
            
            # Check for section headers
            detected_section = self._detect_section(text)
            if detected_section != Section10K.UNKNOWN:
                self._current_section = detected_section
            
            # Create content block
            content = ExtractedContent(
                content_type=content_type,
                content=text,
                page_number=page_num,
                section=self._current_section,
                metadata={
                    "font_size": self._get_avg_font_size(block),
                    "is_bold": self._is_bold_text(block),
                    "block_type": "text"
                },
                embedding_text=self._create_embedding_text(text, self._current_section),
                bbox=(block["bbox"][0], block["bbox"][1], block["bbox"][2], block["bbox"][3])
            )
            
            contents.append(content)
        
        return contents
    
    def _extract_tables(self, page: fitz.Page, page_num: int) -> List[ExtractedContent]:
        """Extract tables with structure preservation."""
        contents = []
        
        # Try to find tables using PyMuPDF's table detection
        try:
            tables = page.find_tables()
            
            for table in tables:
                # Extract table data
                table_data = table.extract()
                
                if not table_data or len(table_data) < 2:
                    continue
                
                # Convert to markdown format for better preservation
                markdown_table = self._table_to_markdown(table_data)
                
                # Check if it's a financial table
                is_financial = self._is_financial_table(markdown_table)
                
                # Determine table type
                table_type = self._classify_table(table_data)
                
                content = ExtractedContent(
                    content_type=ContentType.TABLE,
                    content=markdown_table,
                    page_number=page_num,
                    section=self._current_section,
                    metadata={
                        "rows": len(table_data),
                        "cols": len(table_data[0]) if table_data else 0,
                        "is_financial": is_financial,
                        "table_type": table_type,
                        "headers": table_data[0] if table_data else [],
                        "block_type": "table"
                    },
                    embedding_text=self._create_table_embedding_text(table_data, table_type),
                    bbox=table.bbox
                )
                
                contents.append(content)
                
        except Exception as e:
            # Fallback: try to detect tables from text patterns
            pass
        
        return contents
    
    def _extract_images(self, page: fitz.Page, page_num: int) -> List[ExtractedContent]:
        """Extract images and charts from the page."""
        contents = []
        
        image_list = page.get_images(full=True)
        
        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                
                # Get image data
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Check image size
                pil_image = Image.open(io.BytesIO(image_bytes))
                width, height = pil_image.size
                
                if width < self.min_image_size or height < self.min_image_size:
                    continue
                
                # Determine if it's a chart/graph
                is_chart = self._is_likely_chart(pil_image, width, height)
                
                # Generate image description using vision model if available
                description = None
                if self.openai_api_key and is_chart:
                    description = self._describe_image(image_bytes, is_chart)
                
                content_type = ContentType.CHART if is_chart else ContentType.IMAGE
                
                content = ExtractedContent(
                    content_type=content_type,
                    content=description or f"[{content_type.value}: {width}x{height}]",
                    page_number=page_num,
                    section=self._current_section,
                    metadata={
                        "width": width,
                        "height": height,
                        "format": base_image.get("ext", "unknown"),
                        "is_chart": is_chart,
                        "block_type": "image",
                        "xref": xref
                    },
                    embedding_text=description or "",
                    image_data=image_bytes,
                    image_description=description
                )
                
                contents.append(content)
                
            except Exception as e:
                continue
        
        return contents
    
    def _detect_section(self, text: str) -> Section10K:
        """Detect which 10-K section the text belongs to."""
        text_lower = text.lower()[:500]  # Check first 500 chars
        
        for section, patterns in self.SECTION_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return section
        
        return Section10K.UNKNOWN
    
    def _classify_text_block(self, text: str, block: dict) -> ContentType:
        """Classify a text block by its type."""
        # Check if it's a heading
        avg_font_size = self._get_avg_font_size(block)
        is_bold = self._is_bold_text(block)
        
        if avg_font_size > 12 or is_bold:
            # Check for section patterns
            for patterns in self.SECTION_PATTERNS.values():
                for pattern in patterns:
                    if re.search(pattern, text[:200], re.IGNORECASE):
                        return ContentType.HEADING
        
        return ContentType.TEXT
    
    def _classify_table(self, table_data: List[List[str]]) -> str:
        """Classify the type of financial table."""
        if not table_data:
            return "unknown"
        
        # Combine all text for pattern matching
        all_text = " ".join(" ".join(row) for row in table_data[:3]).lower()
        
        if any(term in all_text for term in ["revenue", "net sales", "total revenue"]):
            if "operating" in all_text:
                return "income_statement"
            return "revenue_breakdown"
        
        if any(term in all_text for term in ["assets", "liabilities", "equity", "stockholders"]):
            return "balance_sheet"
        
        if any(term in all_text for term in ["cash flow", "operating activities", "investing activities"]):
            return "cash_flow"
        
        if any(term in all_text for term in ["segment", "geographic", "region"]):
            return "segment_data"
        
        if any(term in all_text for term in ["share", "stock", "diluted", "basic eps"]):
            return "per_share_data"
        
        return "financial_data"
    
    def _is_financial_table(self, table_text: str) -> bool:
        """Check if table contains financial data."""
        for pattern in self.TABLE_INDICATORS:
            if re.search(pattern, table_text):
                return True
        return False
    
    def _is_likely_chart(self, image: Image.Image, width: int, height: int) -> bool:
        """Determine if an image is likely a chart/graph."""
        # Charts typically have certain aspect ratios and sizes
        aspect_ratio = width / height if height > 0 else 1
        
        # Charts are usually wider than tall or roughly square
        if 0.5 <= aspect_ratio <= 3.0 and width > 200:
            return True
        
        return False
    
    def _describe_image(self, image_bytes: bytes, is_chart: bool) -> Optional[str]:
        """Use vision model to describe an image/chart."""
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=self.openai_api_key)
            
            # Encode image
            base64_image = base64.b64encode(image_bytes).decode('utf-8')
            
            prompt = """Analyze this image from a 10-K financial report.
            
If it's a chart or graph:
- Describe the type (bar, line, pie, etc.)
- Identify the metrics shown
- Note any key trends or data points
- Mention the time period if visible

If it's another type of image:
- Describe what it shows
- Note any relevant financial information

Be concise but capture all important financial data visible."""
            
            response = client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return None
    
    def _table_to_markdown(self, table_data: List[List[str]]) -> str:
        """Convert table data to markdown format."""
        if not table_data:
            return ""
        
        lines = []
        
        # Header
        header = [str(cell).strip() if cell else "" for cell in table_data[0]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        
        # Data rows
        for row in table_data[1:]:
            cells = [str(cell).strip() if cell else "" for cell in row]
            # Pad if necessary
            while len(cells) < len(header):
                cells.append("")
            lines.append("| " + " | ".join(cells[:len(header)]) + " |")
        
        return "\n".join(lines)
    
    def _create_embedding_text(self, text: str, section: Section10K) -> str:
        """Create optimized text for embedding."""
        # Add section context
        section_name = section.value.replace("_", " ").title()
        return f"[{section_name}] {text}"
    
    def _create_table_embedding_text(self, table_data: List[List[str]], table_type: str) -> str:
        """Create embedding text for a table."""
        if not table_data:
            return ""
        
        parts = [f"[Financial Table: {table_type}]"]
        
        # Add headers
        if table_data:
            parts.append(f"Columns: {', '.join(str(c) for c in table_data[0] if c)}")
        
        # Add summary of data
        if len(table_data) > 1:
            parts.append(f"Contains {len(table_data) - 1} data rows")
        
        # Add first row of data as sample
        if len(table_data) > 1:
            sample = [str(c) for c in table_data[1] if c]
            parts.append(f"Sample: {', '.join(sample[:5])}")
        
        return " | ".join(parts)
    
    def _get_avg_font_size(self, block: dict) -> float:
        """Get average font size from a text block."""
        sizes = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sizes.append(span.get("size", 10))
        return sum(sizes) / len(sizes) if sizes else 10
    
    def _is_bold_text(self, block: dict) -> bool:
        """Check if text block is bold."""
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                flags = span.get("flags", 0)
                if flags & 2 ** 4:  # Bold flag
                    return True
        return False
    
    def _assign_sections(self, contents: List[ExtractedContent]) -> List[ExtractedContent]:
        """Post-process to ensure proper section assignment."""
        current_section = Section10K.COVER
        
        for content in contents:
            # Check if this content indicates a new section
            detected = self._detect_section(content.content)
            if detected != Section10K.UNKNOWN:
                current_section = detected
            
            # Update section if it was UNKNOWN
            if content.section == Section10K.UNKNOWN:
                content.section = current_section
        
        return contents
    
    def _generate_document_metadata(
        self,
        pdf_path: Path,
        company: str,
        year: str,
        contents: List[ExtractedContent]
    ) -> Dict[str, Any]:
        """Generate document-level metadata."""
        # Count content types
        type_counts = {}
        for content in contents:
            ct = content.content_type.value
            type_counts[ct] = type_counts.get(ct, 0) + 1
        
        # Count sections
        section_counts = {}
        for content in contents:
            sec = content.section.value
            section_counts[sec] = section_counts.get(sec, 0) + 1
        
        return {
            "company": company,
            "year": year,
            "filing_type": "10-K",
            "file_name": pdf_path.name,
            "file_hash": self._file_hash(pdf_path),
            "content_counts": type_counts,
            "section_counts": section_counts,
            "total_blocks": len(contents),
            "has_tables": type_counts.get("table", 0) > 0,
            "has_images": type_counts.get("image", 0) + type_counts.get("chart", 0) > 0
        }
    
    def _file_hash(self, file_path: Path) -> str:
        """Generate hash of file for deduplication."""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            buf = f.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(65536)
        return hasher.hexdigest()
