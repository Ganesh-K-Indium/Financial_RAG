#!/bin/bash
# Quick setup and ingestion script for Financial RAG

set -e

echo "🚀 Financial RAG Setup & Ingestion"
echo "=================================="

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed"
    exit 1
fi

ENV_FILE="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )/.env"
if [ -f "$ENV_FILE" ]; then
  set -a
  source "$ENV_FILE"
  set +a
fi

# Check for OPENAI_API_KEY
if [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ OPENAI_API_KEY environment variable is required"
    echo "   Set it with: export OPENAI_API_KEY='your-key-here'"
    exit 1
fi

# Set project root to the parent directory (project root = folder containing `financial_rag`)
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$PROJECT_ROOT"

# Install dependencies if needed
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Check for Qdrant
echo ""
echo "📡 Checking Qdrant connection..."
if curl -s http://localhost:6333/health > /dev/null 2>&1; then
    echo "   ✅ Qdrant is running"
else
    echo "   ⚠️  Qdrant not detected at localhost:6333"
    echo "   Start it with: docker run -p 6333:6333 qdrant/qdrant"
    echo ""
    read -p "   Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check for PDFs
PDF_DIR="${PROJECT_ROOT}/10k_PDFs"
if [ ! -d "$PDF_DIR" ]; then
    echo "❌ PDF directory not found: $PDF_DIR"
    exit 1
fi

PDF_COUNT=$(ls -1 "$PDF_DIR"/*.pdf 2>/dev/null | wc -l)
echo ""
echo "📄 Found $PDF_COUNT PDF files in 10k_PDFs/"

# Run ingestion
echo ""
echo "🔄 Starting ingestion..."
echo ""

python financial_rag/run_ingest.py "$PDF_DIR" \
    --collection financial_10k_reports \
    --qdrant-url http://localhost:6333 \
    --batch-size 50

echo ""
echo "✅ Done! You can now use the Financial RAG agent."
echo "   Run: python -m financial_rag -i"
