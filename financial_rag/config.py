"""
Configuration settings for Financial RAG Agent.
"""
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class OpenAIConfig:
    """OpenAI API configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model: str = "gpt-4-turbo"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.1
    max_tokens: int = 4096


@dataclass
class QdrantConfig:
    """Qdrant vector database configuration."""
    url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333"))
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("QDRANT_API_KEY"))
    collection_name: str = "financial_10k_reports"
    embedding_dimension: int = 1536
    score_threshold: float = 0.7
    top_k: int = 10


@dataclass
class AnalysisConfig:
    """Analysis thresholds and settings."""
    # Quality thresholds
    min_quality_score: float = 0.6
    high_quality_score: float = 0.8
    min_confidence: float = 0.7
    
    # Complexity thresholds
    high_complexity: int = 7
    
    # Retrieval settings
    max_retries: int = 3
    web_search_enabled: bool = True
    
    # Human loop settings
    require_approval_for_complex: bool = True
    require_approval_for_low_confidence: bool = True


@dataclass
class MemoryConfig:
    """Memory and learning configuration."""
    max_feedback_history: int = 100
    max_conversation_history: int = 50
    learning_enabled: bool = True
    persistence_path: str = "./data/memory"


@dataclass
class Config:
    """Main configuration container."""
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    
    # Debug settings
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")
    verbose: bool = field(default_factory=lambda: os.getenv("VERBOSE", "false").lower() == "true")


# Global config instance
config = Config()


def validate_config() -> bool:
    """Validate required configuration values."""
    errors = []
    
    if not config.openai.api_key:
        errors.append("OPENAI_API_KEY is required")
    
    if errors:
        for error in errors:
            print(f"Configuration Error: {error}")
        return False
    
    return True
