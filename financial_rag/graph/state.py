"""
AgentState definition for the Financial RAG Agent.
Defines the complete state schema for the LangGraph workflow.
"""
from typing import TypedDict, List, Dict, Any, Optional, Annotated
import operator


class QueryAnalysis(TypedDict):
    """Structured output from query analyzer."""
    intent: str  # metrics, trends, comparison, risk, general
    required_statements: List[str]  # income_statement, balance_sheet, cash_flow, notes
    sub_queries: List[str]
    time_periods: List[str]
    companies: List[str]
    complexity: int  # 1-10 scale


class Document(TypedDict):
    """Retrieved document structure."""
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str  # qdrant or web


class WebResult(TypedDict):
    """Web search result structure."""
    title: str
    url: str
    content: str
    source_type: str  # edgar, news, ir_site
    relevance_score: float


class Insight(TypedDict):
    """Structured insight from analysis."""
    category: str  # metric, trend, risk, opportunity, comparison
    content: str
    confidence: float
    supporting_docs: List[str]


class QualityScores(TypedDict):
    """Quality assessment scores."""
    retrieval_quality: float
    web_quality: float
    combined_quality: float
    coverage: float  # How well sources cover the query
    recency: float  # How recent the data is


class AgentState(TypedDict):
    """
    Complete state schema for the Financial RAG Agent.
    
    This state flows through all nodes in the graph and maintains
    all context needed for analysis, routing, and learning.
    """
    # ============== Core Query ==============
    original_query: str
    query_analysis: Optional[QueryAnalysis]
    decomposed_queries: List[str]
    
    # ============== Retrieved Data ==============
    retrieved_docs: Annotated[List[Document], operator.add]
    web_results: Annotated[List[WebResult], operator.add]
    quality_scores: QualityScores
    
    # ============== Analysis Results ==============
    insights: List[Insight]
    final_analysis: str
    confidence: float
    reasoning_steps: List[str]  # Chain of thought
    
    # ============== Financial Metrics ==============
    extracted_metrics: Dict[str, Any]  # Calculated/extracted financial metrics
    peer_comparison: Optional[Dict[str, Any]]
    risk_factors: List[str]
    
    # ============== Analysis Planning ==============
    analysis_plan: Optional[Dict[str, Any]]  # Decomposed plan for complex queries
    completed_requirements: Annotated[List[str], operator.add]  # Track completed data reqs
    pending_calculations: List[Dict[str, Any]]  # Calculations waiting for data
    calculation_results: Dict[str, Any]  # Completed calculations
    
    # ============== Precise Data Extraction ==============
    extraction_targets: List[Dict[str, Any]]  # Specific footnotes, tables to target
    extraction_results: Dict[str, Any]  # Results from targeted extraction
    data_gaps: List[str]  # Missing data that needs external sources
    
    # ============== Human Interaction ==============
    human_feedback: Optional[str]
    feedback_history: Annotated[List[Dict[str, Any]], operator.add]
    learned_prefs: Dict[str, Any]
    pending_approval: bool
    approval_context: Optional[str]  # What we're asking approval for
    
    # ============== Flow Control ==============
    next_action: str
    current_node: str
    iteration: int
    max_iterations: int
    
    # ============== Memory & Context ==============
    thread_id: str
    conversation_history: Annotated[List[Dict[str, str]], operator.add]
    session_context: Dict[str, Any]
    
    # ============== Error Handling ==============
    errors: Annotated[List[str], operator.add]
    warnings: Annotated[List[str], operator.add]


def create_initial_state(
    query: str,
    thread_id: str = "default",
    learned_prefs: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None
) -> AgentState:
    """
    Create initial state for a new query.
    
    Args:
        query: The user's original query
        thread_id: Unique thread identifier for memory
        learned_prefs: Previously learned user preferences
        conversation_history: Previous conversation messages
    
    Returns:
        Initialized AgentState
    """
    return AgentState(
        # Core
        original_query=query,
        query_analysis=None,
        decomposed_queries=[],
        
        # Data
        retrieved_docs=[],
        web_results=[],
        quality_scores={
            "retrieval_quality": 0.0,
            "web_quality": 0.0,
            "combined_quality": 0.0,
            "coverage": 0.0,
            "recency": 0.0
        },
        
        # Analysis
        insights=[],
        final_analysis="",
        confidence=0.0,
        reasoning_steps=[],
        
        # Financial
        extracted_metrics={},
        peer_comparison=None,
        risk_factors=[],
        
        # Human
        human_feedback=None,
        feedback_history=[],
        learned_prefs=learned_prefs or {},
        pending_approval=False,
        approval_context=None,
        
        # Flow
        next_action="analyze",
        current_node="start",
        iteration=0,
        max_iterations=5,
        
        # Memory
        thread_id=thread_id,
        conversation_history=conversation_history or [],
        session_context={},
        
        # Errors
        errors=[],
        warnings=[]
    )
