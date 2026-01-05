# Financial RAG Agent 💼📊

An intelligent agentic RAG system for analyzing 10-K reports like a CFA analyst, with human-in-the-loop learning.

## Features

✅ **Analyst Intelligence**: Multi-step reasoning, calculates metrics, identifies risks  
✅ **Adaptive Sourcing**: Qdrant vector DB → OpenAI web search fallback  
✅ **Human-in-Loop**: Multiple checkpoints for guidance & approval  
✅ **Learning**: Adapts from feedback, remembers preferences  
✅ **Memory**: Thread-based conversation history  
✅ **Quality Control**: Confidence scoring at each stage  
✅ **Smart Routing**: Dynamic decisions based on complexity/quality

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Financial RAG Agent                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐    │
│  │ Analyzer │──▶│ Retriever│──▶│  Analyst │──▶│Synthesizer│   │
│  └────┬─────┘   └────┬─────┘   └────┬─────┘   └──────────┘    │
│       │              │              │                          │
│       ▼              ▼              ▼                          │
│  ┌─────────────────────────────────────────┐                   │
│  │           Human-in-the-Loop             │                   │
│  └─────────────────────────────────────────┘                   │
│       │              │                                          │
│       ▼              ▼                                          │
│  ┌──────────┐   ┌──────────┐                                   │
│  │Web Search│   │  Memory  │                                   │
│  └──────────┘   └──────────┘                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Installation

```bash
# Clone the repository
cd financial_rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

## Configuration

### Required
- `OPENAI_API_KEY`: Your OpenAI API key

### Optional
- `QDRANT_URL`: Qdrant server URL (default: http://localhost:6333)
- `QDRANT_API_KEY`: Qdrant Cloud API key (if using cloud)
- `MEM0_API_KEY`: Mem0 Cloud API key (enables cloud memory)

## Usage

### Interactive Mode
```bash
python -m financial_rag -i
```

### Single Query
```bash
python -m financial_rag "What was Apple's revenue in 2023?"
```

### Programmatic Usage
```python
from financial_rag import analyze, run_query

# Simple usage
result = analyze("Compare Microsoft and Google profit margins")
print(result)

# Streaming with full control
for output in run_query("Tesla risk factors analysis", thread_id="user_123"):
    print(output)
```

### Graph Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `full` | Full graph with human-in-loop | Interactive analysis |
| `simple` | Linear flow, no approvals | Quick lookups |
| `auto` | Web fallback, no human loop | Automated pipelines |

```bash
python -m financial_rag -m auto "NVIDIA revenue growth 2023"
```

## Graph Flow

```mermaid
graph TD
    A[Analyzer] --> |complexity > 7| H[Human Loop]
    A --> |complexity <= 7| R[Retriever]
    R --> |quality < 0.6| W[Web Search]
    R --> |0.6-0.8| H
    R --> |quality >= 0.8| AN[Analyst]
    W --> |combined < 0.5| H
    W --> |combined >= 0.5| AN
    AN --> |confidence < 0.7| H
    AN --> |confidence >= 0.7| S[Synthesizer]
    H --> |stop| END
    H --> |modify| A
    H --> |continue| NEXT
    S --> END
```

## Node Descriptions

### 1. Query Analyzer
- Decomposes complex queries into sub-queries
- Identifies intent (metrics, trends, comparison, risk)
- Determines required financial statements
- Assesses complexity (1-10 scale)

### 2. Qdrant Retriever
- Semantic search with metadata filtering
- Re-ranks by relevance + recency
- Calculates quality scores
- Triggers web search if quality < 0.6

### 3. Web Search
- Falls back to OpenAI web search
- Targets SEC EDGAR, IR sites, financial news
- Supplements missing information
- Updates combined quality score

### 4. Financial Analyst
- CFA-level multi-step reasoning
- Calculates derived metrics
- Identifies trends and risks
- Provides investment implications
- Assigns confidence scores

### 5. Human Loop
- Checkpoint for complex/low-confidence cases
- Collects user feedback
- Learns preferences
- Routes based on feedback

### 6. Synthesizer
- Formats final response
- Adds citations
- Includes limitations
- Structures by user preferences

## Example Queries

```
# Metrics Analysis
"What was Apple's gross margin in 2023?"

# Trend Analysis
"How did Amazon's operating expenses change from 2021 to 2023?"

# Peer Comparison
"Compare Tesla and Ford's R&D spending as percentage of revenue"

# Risk Assessment
"What are the key risk factors mentioned in Microsoft's 2023 10-K?"

# Complex Analysis
"Analyze Google's competitive position in cloud computing based on 
their 10-K disclosures, including revenue growth, market share 
implications, and investment in infrastructure"
```

## Project Structure

```
financial_rag/
├── main.py                 # Entry & orchestration
├── config.py               # Settings & API keys
├── ingest.py              # Quick ingestion script
├── run_ingestion.sh       # Shell script for ingestion
├── graph/
│   ├── state.py           # AgentState definition
│   └── builder.py         # Graph construction
├── nodes/
│   ├── analyzer.py        # Query understanding
│   ├── retriever.py       # Qdrant search
│   ├── web_search.py      # OpenAI web fallback
│   ├── analyst.py         # Financial reasoning
│   ├── human_loop.py      # User feedback
│   └── synthesizer.py     # Final response
├── edges/
│   └── routing.py         # Conditional logic
├── ingestion/
│   ├── extractor.py       # Multi-modal PDF extraction
│   ├── chunker.py         # Smart section-aware chunking
│   ├── indexer.py         # Qdrant indexing with schema
│   └── pipeline.py        # Ingestion orchestration
└── utils/
    ├── memory.py          # Learning & context
    └── prompts.py         # GPT templates
```

## Setting Up Qdrant

### Local (Docker)
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### Qdrant Cloud
1. Create account at https://cloud.qdrant.io
2. Create a cluster
3. Set `QDRANT_URL` and `QDRANT_API_KEY` in `.env`

## 10-K PDF Ingestion

The ingestion pipeline extracts multi-modal content from 10-K PDFs and indexes them into Qdrant with rich metadata.

### Features
- **Multi-modal extraction**: Text, tables, images/charts
- **Section detection**: Auto-classifies 10-K sections (Item 1, 1A, 7, 8, etc.)
- **Smart chunking**: Section-aware with semantic boundaries
- **Table preservation**: Keeps financial tables intact in markdown format
- **Image/chart processing**: Optional GPT-4 Vision descriptions
- **Rich metadata**: Company, year, section, content type, importance scores

### Quick Start
```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Set API key
export OPENAI_API_KEY='your-key'

# Run ingestion (place PDFs in 10k_PDFs/ folder)
python ingest.py
```

### CLI Options
```bash
python -m financial_rag.ingestion.pipeline ./10k_PDFs \
    --collection financial_10k_reports \
    --qdrant-url http://localhost:6333 \
    --batch-size 50 \
    --recreate  # Optional: start fresh
```

### Programmatic Usage
```python
from financial_rag.ingestion import run_ingestion, ingest_pdf

# Ingest entire directory
result = run_ingestion(
    pdf_directory="./10k_PDFs",
    collection_name="financial_10k_reports",
    recreate=False,
    describe_images=True  # Use GPT-4 Vision for charts
)

# Ingest single file
result = ingest_pdf("./10k_PDFs/NVIDIA.pdf")
```

### Indexed Metadata Schema
```python
{
    "company": "NVIDIA",              # Keyword index (filterable)
    "year": "2024",                   # Keyword index (filterable)
    "section": "item_7_md_and_a",     # Keyword index (filterable)
    "content_type": "table",          # text, table, chart, image
    "filing_type": "10-K",
    "has_financial_data": True,       # Boolean index
    "importance_score": 0.85,         # Float index (0-1)
    "page_start": 45,
    "page_end": 46,
    "table_type": "income_statement", # For tables only
    "content": "...",                 # Full-text indexed
}
```

### Supported 10-K Sections
| Section | Description |
|---------|-------------|
| `item_1_business` | Business overview |
| `item_1a_risk_factors` | Risk disclosures |
| `item_7_md_and_a` | Management Discussion & Analysis |
| `item_8_financial_statements` | Financial statements & notes |
| `notes_to_financial_statements` | Footnotes to financials |

## Dependencies

### Core
- `langgraph` - Agent workflow orchestration
- `openai` - GPT-4 for analysis and embeddings
- `qdrant-client` - Vector database
- `aiosqlite` - Async SQLite for local memory

### PDF Processing
- `pymupdf` (fitz) - PDF parsing and extraction
- `Pillow` - Image processing

### Optional
- `mem0ai` - Mem0 Cloud memory (plug-and-play alternative)

### Install All
```bash
pip install -r requirements.txt
```

## Memory System

The agent supports **plug-and-play memory backends** that automatically switch based on configuration.

### Backend Selection

| `MEM0_API_KEY` Set? | Backend Used | Storage |
|---------------------|--------------|---------|
| ✅ Yes | Mem0 Cloud | Cloud (semantic) |
| ❌ No | AsyncSQLite | Local `./data/memory/` |

### Mem0 Cloud (Optional)
Mem0 provides automatic memory extraction with semantic search.

```bash
# 1. Get API key from https://app.mem0.ai
# 2. Set environment variable
export MEM0_API_KEY='m0-xxxxxxxxxx'

# 3. The agent will automatically use Mem0
```

### Local SQLite (Default)
Zero-config local storage with async SQLite.

```bash
# No configuration needed - works out of the box
# Data stored in: ./data/memory/financial_rag_memory.db
```

### Programmatic Backend Selection
```python
from financial_rag.utils.memory import get_memory_backend, ACTIVE_BACKEND

# Check which backend is active
print(f"Using: {ACTIVE_BACKEND}")  # "mem0" or "sqlite"

# Force a specific backend
mem0_memory = get_memory_backend("mem0", api_key="your-key")
sqlite_memory = get_memory_backend("sqlite", db_path="./custom.db")
```

### Memory Features
Both backends support:
- User preference learning (detail level, format, focus areas)
- Feedback storage and pattern extraction
- Similar query matching
- Thread-based conversation history

## License

MIT
