"""
Human-in-the-Loop Node - User feedback and approval checkpoints.
"""
import json
from typing import Dict, Any, Optional
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState
from ..utils.prompts import PromptTemplates
from ..utils.memory import memory, update_from_feedback


def get_feedback(state: AgentState) -> Dict[str, Any]:
    """
    Human-in-the-loop checkpoint for user feedback and approval.
    
    This node is triggered when:
    1. Query complexity is high (> 7)
    2. Retrieval quality is marginal (0.6-0.8)
    3. Analysis confidence is low (< 0.7)
    4. Combined quality after web search is low (< 0.5)
    
    Displays current state and asks for user guidance.
    
    Args:
        state: Current agent state
        
    Returns:
        State updates based on user input
    """
    # Generate the approval message
    approval_message = generate_approval_message(state)
    
    # Display to user and get input
    print("\n" + "="*60)
    print("🔔 HUMAN REVIEW CHECKPOINT")
    print("="*60)
    print(approval_message)
    print("="*60)
    
    # Get user input
    user_input = input("\nYour response (yes/no/modify/[feedback]): ").strip()
    
    # Process the response
    return process_human_response(state, user_input)


def generate_approval_message(state: AgentState) -> str:
    """Generate a clear message for human approval."""
    current_node = state.get("current_node", "unknown")
    quality_scores = state.get("quality_scores", {})
    confidence = state.get("confidence", 0)
    
    message_parts = []
    
    # Header with query
    message_parts.append(f"📋 Query: {state['original_query']}")
    message_parts.append("")
    
    # Context based on where we are
    if current_node == "analyzer":
        analysis = state.get("query_analysis", {})
        message_parts.append("📊 Query Analysis Complete:")
        message_parts.append(f"   • Intent: {analysis.get('intent', 'N/A')}")
        message_parts.append(f"   • Complexity: {analysis.get('complexity', 'N/A')}/10")
        message_parts.append(f"   • Sub-queries: {len(analysis.get('sub_queries', []))}")
        message_parts.append(f"   • Required statements: {', '.join(analysis.get('required_statements', []))}")
        message_parts.append("")
        message_parts.append("⚠️  High complexity query - confirming analysis approach.")
        
    elif current_node == "retriever":
        docs = state.get("retrieved_docs", [])
        message_parts.append("📚 Retrieval Results:")
        message_parts.append(f"   • Documents found: {len(docs)}")
        message_parts.append(f"   • Quality score: {quality_scores.get('retrieval_quality', 0):.1%}")
        message_parts.append(f"   • Coverage: {quality_scores.get('coverage', 0):.1%}")
        
        if docs:
            message_parts.append("   • Top sources:")
            for doc in docs[:3]:
                meta = doc.get("metadata", {})
                message_parts.append(f"      - {meta.get('company', 'Unknown')} {meta.get('year', '')} ({doc.get('score', 0):.2f})")
        
        message_parts.append("")
        if quality_scores.get('retrieval_quality', 0) < 0.8:
            message_parts.append("⚠️  Marginal quality - confirm before proceeding to analysis.")
            
    elif current_node == "web_search":
        web_results = state.get("web_results", [])
        message_parts.append("🌐 Web Search Results:")
        message_parts.append(f"   • Results found: {len(web_results)}")
        message_parts.append(f"   • Combined quality: {quality_scores.get('combined_quality', 0):.1%}")
        
        if web_results:
            message_parts.append("   • Sources:")
            for wr in web_results[:3]:
                message_parts.append(f"      - [{wr.get('source_type', 'web')}] {wr.get('title', 'Untitled')[:50]}")
        
        message_parts.append("")
        message_parts.append("⚠️  Web search completed - confirm sources before analysis.")
        
    elif current_node == "analyst":
        message_parts.append("🔬 Analysis Complete:")
        message_parts.append(f"   • Confidence: {confidence:.1%}")
        message_parts.append(f"   • Insights generated: {len(state.get('insights', []))}")
        message_parts.append(f"   • Risks identified: {len(state.get('risk_factors', []))}")
        
        if state.get("final_analysis"):
            # Show preview
            preview = state["final_analysis"][:300] + "..." if len(state.get("final_analysis", "")) > 300 else state.get("final_analysis", "")
            message_parts.append(f"\n   📝 Preview:\n   {preview}")
        
        message_parts.append("")
        if confidence < 0.7:
            message_parts.append("⚠️  Low confidence - recommend human review before finalizing.")
    
    # Options
    message_parts.append("\n📌 Options:")
    message_parts.append("   • 'yes' or 'y' - Proceed with current approach")
    message_parts.append("   • 'no' or 'stop' - Stop analysis")
    message_parts.append("   • 'modify' - Restart with modified query")
    message_parts.append("   • [any other text] - Provide feedback to guide analysis")
    
    return "\n".join(message_parts)


def process_human_response(state: AgentState, user_input: str) -> Dict[str, Any]:
    """Process the human's response and update state accordingly."""
    user_input_lower = user_input.lower().strip()
    
    # Record feedback for learning
    feedback_entry = {
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "node": state.get("current_node", "unknown"),
        "input": user_input,
        "quality_at_checkpoint": state.get("quality_scores", {}).get("combined_quality", 0),
        "confidence_at_checkpoint": state.get("confidence", 0)
    }
    
    # Determine next action based on response
    if user_input_lower in ["no", "stop", "quit", "exit"]:
        return {
            "human_feedback": user_input,
            "feedback_history": [feedback_entry],
            "next_action": "end",
            "pending_approval": False,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"Human stopped analysis: {user_input}"
            ]
        }
    
    elif user_input_lower in ["yes", "y", "proceed", "continue", "ok"]:
        # Determine where to go next
        current_node = state.get("current_node", "")
        next_action = determine_next_after_approval(current_node, state)
        
        return {
            "human_feedback": user_input,
            "feedback_history": [feedback_entry],
            "next_action": next_action,
            "pending_approval": False,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"Human approved, proceeding to: {next_action}"
            ]
        }
    
    elif user_input_lower == "modify":
        return {
            "human_feedback": user_input,
            "feedback_history": [feedback_entry],
            "next_action": "analyzer",  # Restart from analysis
            "pending_approval": False,
            "iteration": state.get("iteration", 0) + 1,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                "Human requested modification, restarting analysis"
            ]
        }
    
    else:
        # User provided feedback - extract learnings and continue
        learnings = extract_feedback_learnings(user_input, state)
        
        # Update state based on feedback
        updated_state = update_from_feedback({
            **state,
            "human_feedback": user_input
        })
        
        # Determine next action based on feedback content
        next_action = determine_next_from_feedback(user_input, state)
        
        return {
            "human_feedback": user_input,
            "feedback_history": [feedback_entry],
            "learned_prefs": updated_state.get("learned_prefs", {}),
            "next_action": next_action,
            "pending_approval": False,
            "session_context": {
                **state.get("session_context", {}),
                "last_feedback": user_input,
                "feedback_learnings": learnings
            },
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"Human feedback received: {user_input[:100]}...",
                f"Learnings extracted, proceeding to: {next_action}"
            ]
        }


def determine_next_after_approval(current_node: str, state: AgentState) -> str:
    """Determine the next node after human approval."""
    node_to_next = {
        "analyzer": "retriever",
        "retriever": "analyst",
        "web_search": "analyst",
        "analyst": "synthesizer"
    }
    return node_to_next.get(current_node, "synthesizer")


def determine_next_from_feedback(feedback: str, state: AgentState) -> str:
    """Determine next action based on feedback content."""
    feedback_lower = feedback.lower()
    current_node = state.get("current_node", "")
    
    # Check for web search requests (PRIORITY)
    if any(phrase in feedback_lower for phrase in [
        "get more data from web", "search web", "find more data", 
        "web search", "search more", "need more data", "get more",
        "search online", "look online", "check web"
    ]):
        return "web_search"
    
    # Check for data extraction requests
    if any(word in feedback_lower for word in ["extract", "get specific", "find footnote", "check notes"]):
        return "data_extractor"
    
    # Check for calculation requests
    if any(word in feedback_lower for word in ["calculate", "compute", "math", "formula"]):
        return "calculator"
    
    # Check for reanalysis
    if any(word in feedback_lower for word in ["reanalyze", "try again", "different approach", "restart"]):
        return "analyzer"
    
    # Check for approval
    if any(word in feedback_lower for word in ["looks good", "proceed", "continue", "yes"]):
        return determine_next_after_approval(current_node, state)
    
    # Default: continue to next logical step
    return determine_next_after_approval(current_node, state)


def extract_feedback_learnings(feedback: str, state: AgentState) -> Dict[str, Any]:
    """Extract learnings from user feedback for future use."""
    client = OpenAI(api_key=config.openai.api_key)
    
    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": "Extract structured preferences from user feedback. Respond with JSON only."
                },
                {
                    "role": "user",
                    "content": PromptTemplates.FEEDBACK_EXTRACTION.format(
                        feedback=feedback,
                        context=json.dumps({
                            "current_node": state.get("current_node"),
                            "query": state.get("original_query"),
                            "quality": state.get("quality_scores", {}).get("combined_quality", 0)
                        })
                    )
                }
            ],
            temperature=0.1,
            max_tokens=500,
            response_format={"type": "json_object"}
        )
        
        return json.loads(response.choices[0].message.content)
        
    except Exception:
        # Fallback: simple keyword extraction
        feedback_lower = feedback.lower()
        return {
            "detail_level": "detailed" if "more detail" in feedback_lower else 
                           "brief" if "brief" in feedback_lower else None,
            "format_preference": "bullets" if "bullet" in feedback_lower else
                                "tables" if "table" in feedback_lower else None,
            "focus_areas": ["risks"] if "risk" in feedback_lower else
                          ["metrics"] if "metric" in feedback_lower else None
        }


async def async_get_feedback(state: AgentState) -> Dict[str, Any]:
    """
    Async version for use with async frameworks.
    
    In production, this would integrate with a proper async I/O system
    (e.g., websockets, message queue, etc.)
    """
    # For now, just call the sync version
    # In production, this would use asyncio.get_event_loop().run_in_executor()
    return get_feedback(state)
