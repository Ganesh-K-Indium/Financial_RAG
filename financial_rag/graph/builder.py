"""
Graph Builder - Constructs the LangGraph workflow for Financial RAG Agent.
"""
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState
from ..nodes import (
    analyze_query,
    retrieve_qdrant,
    search_web,
    analyze_financial,
    get_feedback,
    synthesize,
    calculate_financial_metrics,
    extract_precise_data,
    plan_analysis
)
from ..edges import (
    route_after_analysis,
    route_after_retrieval,
    route_after_web_search,
    route_after_analyst,
    route_after_human_loop
)


def build_graph(with_memory: bool = True) -> StateGraph:
    """
    Build the complete Financial RAG Agent graph.
    
    The enhanced graph implements intelligent analyst-like workflow:
    
    ```
    START → analyzer → [complexity check]
                          ├── high → planner → data_extractor
                          └── normal → retriever
    
    retriever → [quality check]
                  ├── low (< 0.6) → web_search
                  ├── marginal (0.6-0.8) → data_extractor (for precise data)
                  └── high (≥ 0.8) → calculator (if metrics needed) → analyst
    
    data_extractor → [targeted extraction from footnotes/tables]
                      → calculator → analyst
    
    calculator → [performs financial calculations]
                  ├── missing data → web_search
                  └── success → analyst
    
    web_search → [combined quality check]
                   ├── low (< 0.5) → human_loop
                   └── ok (≥ 0.5) → analyst
    
    analyst → [confidence check]
                ├── low (< 0.7) → human_loop
                └── ok (≥ 0.7) → synthesizer
    
    human_loop → [feedback routing]
                   ├── "no/stop" → END
                   ├── "modify" → analyzer
                   └── continue → next_node
    
    synthesizer → END
    ```
    
    Args:
        with_memory: Whether to include memory/checkpointing
        
    Returns:
        Compiled LangGraph application
    """
    # Create the state graph
    workflow = StateGraph(AgentState)
    
    # ==================== Add All Nodes ====================
    workflow.add_node("analyzer", analyze_query)
    workflow.add_node("planner", plan_analysis)  # NEW: Planning for complex queries
    workflow.add_node("retriever", retrieve_qdrant)
    workflow.add_node("data_extractor", extract_precise_data)  # NEW: Targeted extraction
    workflow.add_node("calculator", calculate_financial_metrics)  # NEW: Financial calculations
    workflow.add_node("web_search", search_web)
    workflow.add_node("analyst", analyze_financial)
    workflow.add_node("human_loop", get_feedback)
    workflow.add_node("synthesizer", synthesize)
    
    # ==================== Set Entry Point ====================
    workflow.set_entry_point("analyzer")
    
    # ==================== Add Conditional Edges ====================
    
    # After analyzer: route based on complexity and query type
    def route_after_analyzer(state: AgentState) -> str:
        next_action = state.get("next_action", "retriever")
        complexity = state.get("query_analysis", {}).get("complexity", 5)
        
        # Very complex queries benefit from planning
        if complexity >= 8:
            return "planner"
        
        # Otherwise use analyzer's decision or default to retriever
        if next_action == "human_loop":
            return "human_loop"
        return "retriever"
    
    workflow.add_conditional_edges(
        "analyzer",
        route_after_analyzer,
        {
            "planner": "planner",
            "human_loop": "human_loop",
            "retriever": "retriever"
        }
    )
    
    # After planner: usually go to data extraction
    workflow.add_edge("planner", "data_extractor")
    
    # After retriever: route based on quality and query needs
    def route_after_retriever(state: AgentState) -> str:
        next_action = state.get("next_action", "analyst")
        quality = state.get("quality_scores", {}).get("retrieval_quality", 0.5)
        query_analysis = state.get("query_analysis", {})
        intent = query_analysis.get("intent", "general")
        
        # Check if we need specific data extraction (footnotes, tables)
        requires_precise_data = intent in ["metrics", "comparison"] or \
                               "notes" in query_analysis.get("required_statements", [])
        
        if quality < 0.6:
            return "web_search"
        elif quality < 0.8 or requires_precise_data:
            return "data_extractor"
        else:
            # Check if calculations are needed
            if intent == "metrics" or "calculation" in state.get("original_query", "").lower():
                return "calculator"
            return "analyst"
    
    workflow.add_conditional_edges(
        "retriever",
        route_after_retriever,
        {
            "web_search": "web_search",
            "data_extractor": "data_extractor",
            "calculator": "calculator",
            "analyst": "analyst"
        }
    )
    
    # After data_extractor: usually go to calculator or analyst
    def route_after_data_extractor(state: AgentState) -> str:
        next_action = state.get("next_action", "analyst")
        
        # If calculator is explicitly set as next, go there
        if next_action == "calculator":
            return "calculator"
        elif next_action == "web_search":
            return "web_search"
        
        # Check if we have calculation needs
        query = state.get("original_query", "").lower()
        calc_keywords = ["calculate", "ratio", "margin", "growth", "return", "compare"]
        if any(kw in query for kw in calc_keywords):
            return "calculator"
        
        return "analyst"
    
    workflow.add_conditional_edges(
        "data_extractor",
        route_after_data_extractor,
        {
            "calculator": "calculator",
            "web_search": "web_search",
            "analyst": "analyst"
        }
    )
    
    # After calculator: usually go to analyst (unless missing data)
    def route_after_calculator(state: AgentState) -> str:
        next_action = state.get("next_action", "analyst")
        
        if next_action == "web_search":
            return "web_search"
        
        return "analyst"
    
    workflow.add_conditional_edges(
        "calculator",
        route_after_calculator,
        {
            "web_search": "web_search",
            "analyst": "analyst"
        }
    )
    
    # After web_search: route based on combined quality
    workflow.add_conditional_edges(
        "web_search",
        route_after_web_search,
        {
            "human_loop": "human_loop",
            "analyst": "analyst"
        }
    )
    
    # After analyst: route based on confidence
    workflow.add_conditional_edges(
        "analyst",
        route_after_analyst,
        {
            "human_loop": "human_loop",
            "synthesizer": "synthesizer"
        }
    )
    
    # After human_loop: route based on feedback
    workflow.add_conditional_edges(
        "human_loop",
        route_after_human_loop,
        {
            "analyzer": "analyzer",
            "retriever": "retriever",
            "data_extractor": "data_extractor",
            "calculator": "calculator",
            "web_search": "web_search",
            "analyst": "analyst",
            "synthesizer": "synthesizer",
            "end": END
        }
    )
    
    # Synthesizer always ends
    workflow.add_edge("synthesizer", END)
    
    # ==================== Compile ====================
    if with_memory:
        # Add memory for conversation persistence
        checkpointer = MemorySaver()
        app = workflow.compile(checkpointer=checkpointer)
    else:
        app = workflow.compile()
    
    return app


def build_simple_graph() -> StateGraph:
    """
    Build a simplified graph without human-in-loop for testing.
    
    Flow: analyzer → retriever → analyst → synthesizer → END
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyzer", analyze_query)
    workflow.add_node("retriever", retrieve_qdrant)
    workflow.add_node("analyst", analyze_financial)
    workflow.add_node("synthesizer", synthesize)
    
    # Set entry and edges
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "retriever")
    workflow.add_edge("retriever", "analyst")
    workflow.add_edge("analyst", "synthesizer")
    workflow.add_edge("synthesizer", END)
    
    return workflow.compile()


def build_web_enabled_graph() -> StateGraph:
    """
    Build a graph with automatic web fallback (no human approval).
    
    Good for automated pipelines where human interaction isn't available.
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyzer", analyze_query)
    workflow.add_node("retriever", retrieve_qdrant)
    workflow.add_node("web_search", search_web)
    workflow.add_node("analyst", analyze_financial)
    workflow.add_node("synthesizer", synthesize)
    
    # Entry point
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "retriever")
    
    # Conditional web search
    def auto_web_route(state: AgentState) -> str:
        quality = state.get("quality_scores", {}).get("retrieval_quality", 0)
        return "web_search" if quality < 0.6 else "analyst"
    
    workflow.add_conditional_edges(
        "retriever",
        auto_web_route,
        {
            "web_search": "web_search",
            "analyst": "analyst"
        }
    )
    
    workflow.add_edge("web_search", "analyst")
    workflow.add_edge("analyst", "synthesizer")
    workflow.add_edge("synthesizer", END)
    
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def visualize_graph(app) -> str:
    """
    Generate a Mermaid diagram of the graph.
    
    Returns:
        Mermaid diagram string
    """
    try:
        return app.get_graph().draw_mermaid()
    except Exception:
        # Fallback: manual diagram
        return """
graph TD
    A[analyzer] --> |complexity > 7| H[human_loop]
    A --> |complexity <= 7| R[retriever]
    R --> |quality < 0.6| W[web_search]
    R --> |0.6 <= quality < 0.8| H
    R --> |quality >= 0.8| AN[analyst]
    W --> |combined < 0.5| H
    W --> |combined >= 0.5| AN
    AN --> |confidence < 0.7| H
    AN --> |confidence >= 0.7| S[synthesizer]
    H --> |stop| END((END))
    H --> |modify| A
    H --> |continue| NEXT[next_node]
    S --> END
"""
