#!/usr/bin/env python3
"""
Quick ingestion script for 10-K PDFs.
Run from the financial_rag directory.
"""
import os
import sys

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from financial_rag.ingestion import run_ingestion


def main():
    """Run ingestion with default settings."""
    
    # Default paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    
    pdf_dir = os.path.join(parent_dir, "10k_PDFs")
    
    print("🚀 Financial 10-K Ingestion Pipeline")
    print("="*50)
    print(f"PDF Directory: {pdf_dir}")
    print(f"Qdrant URL: http://localhost:6333")
    print(f"Collection: financial_10k_reports")
    print("="*50)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ Error: OPENAI_API_KEY environment variable is required")
        print("   Set it with: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)
    
    # Check for PDF directory
    if not os.path.exists(pdf_dir):
        print(f"\n❌ Error: PDF directory not found: {pdf_dir}")
        sys.exit(1)
    
    # Run ingestion
    result = run_ingestion(
        pdf_directory=pdf_dir,
        collection_name="financial_10k_reports",
        qdrant_url="http://localhost:6333",
        recreate=False,  # Set to True to start fresh
        extract_images=True,
        describe_images=False,  # Set to True to use GPT-4 Vision (costs more)
        batch_size=50
    )
    
    if result.success:
        print("\n✅ Ingestion completed successfully!")
    else:
        print(f"\n⚠️ Ingestion completed with {len(result.errors)} errors")
        for error in result.errors:
            print(f"   - {error}")
    
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
