#!/usr/bin/env python3
"""
Simple ingestion runner script.
Avoids the complexity of `python -m` module execution.
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from financial_rag.ingestion.pipeline import main

if __name__ == "__main__":
    main()
