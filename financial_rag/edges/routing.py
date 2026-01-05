"""
Conditional Edge Routing Logic for Financial RAG Agent.
Determines flow between nodes based on state.
"""
from typing import Literal
from ..graph.state import AgentState
from ..config import config


# Type aliases for routing destinations
AnalyzerNext = Literal["human_loop", "retriever"]
RetrieverNext = Literal["web_search", "human_loop", "analyst"]
WebSearchNext = Literal["human_loop", "analyst"]
AnalystNext = Literal["human_loop", "synthesizer"]
HumanLoopNext = Literal["analyzer", "retriever", "web_search", "analyst", "synthesizer", "end"]


def route_after_analysis(state: AgentState) -> AnalyzerNext:
    """
    Route after query analysis node.
    
    Logic:
    - If complexity > 7 → human_loop (get approval for complex query)
    - Else → retriever (proceed with search)
    """
    query_analysis = state.get("query_analysis", {})
    complexity = query_analysis.get("complexity", 5)
    
    if complexity > config.analysis.high_complexity:
        return "human_loop"
    
    return "retriever"


def route_after_retrieval(state: AgentState) -> RetrieverNext:
    """
    Route after Qdrant retrieval node.
    
    Logic:
    - If quality < 0.6 → web_search (need more data)
    - Elif quality < 0.8 → human_loop (marginal, get approval)
    - Else → analyst (proceed with analysis)
    """
    quality_scores = state.get("quality_scores", {})
    retrieval_quality = quality_scores.get("retrieval_quality", 0)
    
    if retrieval_quality < config.analysis.min_quality_score:
        return "web_search"
    elif retrieval_quality < config.analysis.high_quality_score:
        return "human_loop"
    else:
        return "analyst"


def route_after_web_search(state: AgentState) -> WebSearchNext:
    """
    Route after web search node.
    
    Logic:
    - If combined_quality < 0.5 → human_loop (still insufficient)
    - Else → analyst (proceed with analysis)
    """
    quality_scores = state.get("quality_scores", {})
    combined_quality = quality_scores.get("combined_quality", 0)
    
    if combined_quality < 0.5:
        return "human_loop"
    
    return "analyst"


def route_after_analyst(state: AgentState) -> AnalystNext:
    """
    Route after financial analysis node.
    
    Logic:
    - If confidence < 0.7 → human_loop (need validation)
    - Else → synthesizer (finalize response)
    """
    confidence = state.get("confidence", 0)
    
    if confidence < config.analysis.min_confidence:
        return "human_loop"
    
    return "synthesizer"


def route_after_human_loop(state: AgentState) -> HumanLoopNext:
    """
    Route after human feedback node.
    
    Logic:
    - If "no"|"stop" → END
    - If "modify" → analyzer (restart)
    - Else → continue to appropriate next node
    """
    feedback = state.get("human_feedback", "").lower().strip()
    next_action = state.get("next_action", "")
    
    # Check for stop conditions
    if feedback in ["no", "stop", "quit", "exit"] or next_action == "end":
        return "end"
    
    # Check for modify request
    if feedback == "modify" or next_action == "analyzer":
        return "analyzer"
    
    # Use the next_action from state if set
    if next_action in ["retriever", "web_search", "analyst", "synthesizer"]:
        return next_action
    
    # Default: determine based on current node
    current_node = state.get("current_node", "")
    
    node_progression = {
        "analyzer": "retriever",
        "retriever": "analyst",
        "web_search": "analyst",
        "analyst": "synthesizer"
    }
    
    return node_progression.get(current_node, "synthesizer")


def should_continue(state: AgentState) -> bool:
    """
    Check if the workflow should continue or stop.
    
    Returns False if:
    - Max iterations reached
    - User requested stop
    - Critical error occurred
    """
    # Check iteration limit
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 5)
    
    if iteration >= max_iterations:
        return False
    
    # Check for stop request
    if state.get("next_action") == "end":
        return False
    
    # Check for critical errors
    errors = state.get("errors", [])
    critical_keywords = ["api key", "authentication", "rate limit"]
    for error in errors:
        if any(keyword in error.lower() for keyword in critical_keywords):
            return False
    
    return True


def get_routing_map(node_name: str) -> dict:
    """
    Get the routing map for a specific node.
    
    Used by LangGraph's add_conditional_edges to map
    routing function outputs to node names.
    """
    routing_maps = {
        "analyzer": {
            "human_loop": "human_loop",
            "retriever": "retriever"
        },
        "retriever": {
            "web_search": "web_search",
            "human_loop": "human_loop",
            "analyst": "analyst"
        },
        "web_search": {
            "human_loop": "human_loop",
            "analyst": "analyst"
        },
        "analyst": {
            "human_loop": "human_loop",
            "synthesizer": "synthesizer"
        },
        "human_loop": {
            "analyzer": "analyzer",
            "retriever": "retriever",
            "web_search": "web_search",
            "analyst": "analyst",
            "synthesizer": "synthesizer",
            "end": "__end__"
        }
    }
    
    return routing_maps.get(node_name, {})
