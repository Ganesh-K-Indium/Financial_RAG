"""
Financial RAG Agent

An intelligent agentic RAG system for analyzing 10-K reports
with CFA-level analysis capabilities.
"""
from .main import run_query, analyze, interactive_session
from .graph.state import AgentState, create_initial_state
from .graph.builder import build_graph
from .config import config

__version__ = "0.1.0"
__all__ = [
    "run_query",
    "analyze",
    "interactive_session",
    "AgentState",
    "create_initial_state",
    "build_graph",
    "config"
]
