"""
Query Analyzer Node - Decomposes and understands financial queries.
"""
import json
from typing import Dict, Any
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState, QueryAnalysis
from ..utils.prompts import PromptTemplates
from ..utils.memory import get_context


def analyze_query(state: AgentState) -> Dict[str, Any]:
    """
    Analyze and decompose the user's financial query.
    
    This node:
    1. Identifies the intent (metrics, trends, comparison, risk)
    2. Determines required financial statements
    3. Decomposes into sub-queries for retrieval
    4. Assesses complexity for routing decisions
    5. Uses conversation history for contextual understanding
    
    Args:
        state: Current agent state
        
    Returns:
        State updates with query analysis
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    original_query = state["original_query"]
    thread_id = state.get("thread_id", "default")
    conversation_history = state.get("conversation_history", [])
    
    # Get context from memory
    context = get_context(original_query, thread_id)
    
    # Build the prompt
    prompt = PromptTemplates.QUERY_ANALYSIS.format(query=original_query)
    
    # Add conversation history context if available
    if conversation_history:
        conversation_context = PromptTemplates.format_conversation_history(conversation_history)
        prompt += f"\n\nRECENT CONVERSATION HISTORY:\n{conversation_context}\n"
        prompt += "\nIMPORTANT: Consider if the current query references or builds upon previous questions or responses."
    
    # Add context from similar queries if available
    if context.get("similar_queries"):
        prompt += f"\n\nSIMILAR PAST QUERIES (for context):\n"
        for sq in context["similar_queries"][:2]:
            prompt += f"- {sq.get('query', '')}\n"
    
    # Add user preferences if known
    if context.get("preferences"):
        prefs = context["preferences"]
        prompt += f"\n\nUSER PREFERENCES:\n"
        prompt += f"- Detail level: {prefs.get('detail_level', 'moderate')}\n"
        prompt += f"- Focus areas: {prefs.get('focus_areas', ['all'])}\n"
    
    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior financial analyst. Respond only with valid JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Build QueryAnalysis structure
        query_analysis: QueryAnalysis = {
            "intent": result.get("intent", "general"),
            "required_statements": result.get("required_statements", []),
            "sub_queries": result.get("sub_queries", [original_query]),
            "time_periods": result.get("time_periods", []),
            "companies": result.get("companies", []),
            "complexity": result.get("complexity", 5)
        }
        
        # Determine next action based on complexity
        complexity = query_analysis["complexity"]
        next_action = "human_loop" if complexity > config.analysis.high_complexity else "retriever"
        
        return {
            "query_analysis": query_analysis,
            "decomposed_queries": query_analysis["sub_queries"],
            "next_action": next_action,
            "current_node": "analyzer",
            "iteration": state.get("iteration", 0) + 1,
            "reasoning_steps": [
                f"Query analyzed with intent: {query_analysis['intent']}",
                f"Complexity assessed at: {complexity}/10",
                f"Decomposed into {len(query_analysis['sub_queries'])} sub-queries",
                f"Required statements: {', '.join(query_analysis['required_statements'])}"
            ],
            "session_context": {
                **state.get("session_context", {}),
                "analysis_context": context
            }
        }
        
    except Exception as e:
        # Fallback analysis
        return {
            "query_analysis": {
                "intent": "general",
                "required_statements": ["all"],
                "sub_queries": [original_query],
                "time_periods": [],
                "companies": [],
                "complexity": 5
            },
            "decomposed_queries": [original_query],
            "next_action": "retriever",
            "current_node": "analyzer",
            "errors": [f"Query analysis error: {str(e)}"],
            "iteration": state.get("iteration", 0) + 1
        }


def refine_query_analysis(state: AgentState, feedback: str) -> Dict[str, Any]:
    """
    Refine query analysis based on human feedback.
    
    Args:
        state: Current agent state
        feedback: User's feedback on the analysis
        
    Returns:
        Updated state with refined analysis
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    prompt = PromptTemplates.QUERY_REFINEMENT.format(
        original_query=state["original_query"],
        previous_analysis=json.dumps(state.get("query_analysis", {}), indent=2),
        feedback=feedback
    )
    
    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior financial analyst. Respond only with valid JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        query_analysis: QueryAnalysis = {
            "intent": result.get("intent", "general"),
            "required_statements": result.get("required_statements", []),
            "sub_queries": result.get("sub_queries", [state["original_query"]]),
            "time_periods": result.get("time_periods", []),
            "companies": result.get("companies", []),
            "complexity": result.get("complexity", 5)
        }
        
        return {
            "query_analysis": query_analysis,
            "decomposed_queries": query_analysis["sub_queries"],
            "next_action": "retriever",
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"Query refined based on feedback: {feedback[:100]}..."
            ]
        }
        
    except Exception as e:
        return {
            "errors": state.get("errors", []) + [f"Query refinement error: {str(e)}"]
        }
