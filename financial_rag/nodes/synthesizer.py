"""
Synthesizer Node - Final response formatting and presentation.
"""
import json
from typing import Dict, Any, List
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState
from ..utils.prompts import PromptTemplates
from ..utils.memory import memory


def synthesize(state: AgentState) -> Dict[str, Any]:
    """
    Synthesize and format the final response.
    
    This node:
    1. Combines all insights and analysis
    2. Formats according to user preferences
    3. Adds proper citations
    4. Includes limitations and caveats
    5. Structures by query type
    6. Stores conversation turn in memory
    
    Args:
        state: Current agent state with analysis complete
        
    Returns:
        State updates with final formatted response
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    # Get user preferences
    prefs = state.get("learned_prefs", {})
    detail_level = prefs.get("detail_level", "moderate")
    format_pref = prefs.get("format_preference", "mixed")
    focus_areas = prefs.get("focus_areas", ["all"])
    
    # Get the analysis and insights
    analysis = state.get("final_analysis", "")
    insights = state.get("insights", [])
    confidence = state.get("confidence", 0.5)
    
    # If we have good analysis, just format it
    if analysis and confidence >= 0.5:
        formatted_response = format_final_response(
            state=state,
            detail_level=detail_level,
            format_pref=format_pref,
            focus_areas=focus_areas
        )
    else:
        # Need to synthesize from raw insights
        formatted_response = synthesize_from_insights(state, client)
    
    # Generate executive summary
    executive_summary = generate_executive_summary(formatted_response, client)
    
    # Add citations
    citations = compile_citations(state)
    
    # Compile final output
    final_output = compile_final_output(
        summary=executive_summary,
        analysis=formatted_response,
        citations=citations,
        confidence=confidence,
        warnings=state.get("warnings", []),
        data_gaps=state.get("session_context", {}).get("data_gaps", [])
    )
    
    # Store conversation turns in memory
    thread_id = state.get("thread_id", "default")
    original_query = state.get("original_query", "")
    
    # Store user query
    memory.store_conversation_turn(
        thread_id=thread_id,
        role="user",
        content=original_query,
        metadata={"query_type": state.get("query_analysis", {}).get("intent", "unknown")}
    )
    
    # Store assistant response
    memory.store_conversation_turn(
        thread_id=thread_id,
        role="assistant",
        content=final_output,
        metadata={
            "confidence": confidence,
            "detail_level": detail_level,
            "format_preference": format_pref
        }
    )
    
    return {
        "final_analysis": final_output,
        "next_action": "end",
        "current_node": "synthesizer",
        "conversation_history": [{
            "role": "user",
            "content": original_query,
            "timestamp": __import__("datetime").datetime.now().isoformat()
        }, {
            "role": "assistant",
            "content": final_output,
            "timestamp": __import__("datetime").datetime.now().isoformat()
        }],
        "reasoning_steps": state.get("reasoning_steps", []) + [
            "Final response synthesized and formatted",
            f"Detail level: {detail_level} ({'learned' if prefs.get('detail_level') != 'moderate' else 'default'})",
            f"Format preference: {format_pref} ({'learned' if prefs.get('format_preference') != 'mixed' else 'default'})",
            f"Confidence: {confidence:.0%}",
            "Conversation turn stored in memory"
        ]
    }


def format_final_response(
    state: AgentState,
    detail_level: str,
    format_pref: str,
    focus_areas: List[str]
) -> str:
    """Format the analysis based on user preferences."""
    analysis = state.get("final_analysis", "")
    insights = state.get("insights", [])
    
    # Filter insights by focus areas if not 'all'
    if "all" not in focus_areas:
        insights = [i for i in insights if i.get("category") in focus_areas]
    
    sections = []
    
    # Add the main analysis
    if detail_level == "brief":
        # Condense to key points only
        sections.append(extract_key_points(analysis))
    elif detail_level == "detailed":
        # Include full analysis with additional context
        sections.append(analysis)
        
        # Add supplementary insights
        if insights:
            sections.append("\n## Additional Insights")
            for insight in insights:
                if insight.get("category") not in ["answer"]:  # Skip main answer (already in analysis)
                    sections.append(f"- [{insight.get('category', '').upper()}] {insight.get('content', '')}")
    else:
        # Moderate - balanced approach
        sections.append(analysis)
    
    # Format based on preference
    if format_pref == "bullets":
        return convert_to_bullets("\n".join(sections))
    elif format_pref == "tables":
        return add_table_formatting("\n".join(sections), state)
    else:
        return "\n".join(sections)


def extract_key_points(analysis: str) -> str:
    """Extract key points for brief format."""
    lines = analysis.split("\n")
    key_sections = []
    current_section = []
    
    for line in lines:
        if line.startswith("## "):
            if current_section:
                # Keep only first 2 lines of each section
                key_sections.extend(current_section[:3])
            current_section = [line]
        else:
            current_section.append(line)
    
    if current_section:
        key_sections.extend(current_section[:3])
    
    return "\n".join(key_sections)


def convert_to_bullets(text: str) -> str:
    """Convert prose to bullet points where appropriate."""
    lines = text.split("\n")
    result = []
    
    for line in lines:
        if line.startswith("## "):
            result.append(line)
        elif line.strip() and not line.startswith("-") and not line.startswith("•"):
            # Convert sentences to bullets
            sentences = line.replace(". ", ".\n").split("\n")
            for sentence in sentences:
                if sentence.strip():
                    result.append(f"• {sentence.strip()}")
        else:
            result.append(line)
    
    return "\n".join(result)


def add_table_formatting(text: str, state: AgentState) -> str:
    """Add table formatting for metrics where appropriate."""
    metrics = state.get("extracted_metrics", {})
    
    if metrics:
        # Create a metrics table
        table_lines = ["\n## Key Metrics Summary", "| Metric | Value | Source |", "|--------|-------|--------|"]
        
        for name, data in metrics.items():
            if isinstance(data, dict):
                value = data.get("value", "N/A")
                source = data.get("source", "Calculated")[:30]
            else:
                value = str(data)
                source = "Extracted"
            
            table_lines.append(f"| {name} | {value} | {source} |")
        
        return text + "\n" + "\n".join(table_lines)
    
    return text


def synthesize_from_insights(state: AgentState, client: OpenAI) -> str:
    """Synthesize response from raw insights when analysis is incomplete."""
    insights = state.get("insights", [])
    
    if not insights:
        return "Unable to generate analysis. Insufficient data retrieved."
    
    prompt = f"""Synthesize these insights into a coherent analysis:

Query: {state['original_query']}

Insights:
{json.dumps(insights, indent=2)}

Create a well-structured response that addresses the query comprehensively."""

    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a financial analyst synthesizing insights into a clear report."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=2000
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback: simple concatenation
        result = [f"## Analysis: {state['original_query']}\n"]
        
        for insight in insights:
            result.append(f"**{insight.get('category', 'Note').title()}**: {insight.get('content', '')}")
        
        return "\n\n".join(result)


def generate_executive_summary(analysis: str, client: OpenAI) -> str:
    """Generate a brief executive summary."""
    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": "Create a 2-3 sentence executive summary. Be concise and impactful."
                },
                {
                    "role": "user",
                    "content": PromptTemplates.EXECUTIVE_SUMMARY.format(analysis=analysis[:3000])
                }
            ],
            temperature=0.2,
            max_tokens=200
        )
        
        return response.choices[0].message.content
        
    except Exception:
        # Extract first paragraph as summary
        paragraphs = analysis.split("\n\n")
        for p in paragraphs:
            if len(p.strip()) > 50 and not p.startswith("#"):
                return p.strip()[:300] + "..."
        return "Analysis complete. See details below."


def compile_citations(state: AgentState) -> List[Dict[str, str]]:
    """Compile all citations from sources used."""
    citations = []
    seen_sources = set()
    
    # From retrieved documents
    for doc in state.get("retrieved_docs", []):
        meta = doc.get("metadata", {})
        source_key = f"{meta.get('company', '')}-{meta.get('year', '')}-{meta.get('section', '')}"
        
        if source_key not in seen_sources:
            seen_sources.add(source_key)
            citations.append({
                "type": "10-K Filing",
                "company": meta.get("company", "Unknown"),
                "year": meta.get("year", "N/A"),
                "section": meta.get("section", "General"),
                "source": meta.get("source", "")
            })
    
    # From web results
    for wr in state.get("web_results", []):
        url = wr.get("url", "")
        if url and url not in seen_sources:
            seen_sources.add(url)
            citations.append({
                "type": wr.get("source_type", "Web").title(),
                "title": wr.get("title", "Untitled"),
                "url": url
            })
    
    return citations


def compile_final_output(
    summary: str,
    analysis: str,
    citations: List[Dict[str, str]],
    confidence: float,
    warnings: List[str],
    data_gaps: List[str]
) -> str:
    """Compile all components into final output."""
    parts = []
    
    # Executive Summary
    parts.append("# Executive Summary")
    parts.append(summary)
    parts.append("")
    
    # Main Analysis
    parts.append("# Detailed Analysis")
    parts.append(analysis)
    parts.append("")
    
    # Confidence & Limitations
    confidence_emoji = "🟢" if confidence >= 0.8 else "🟡" if confidence >= 0.6 else "🔴"
    parts.append(f"# Confidence Assessment")
    parts.append(f"{confidence_emoji} **Analysis Confidence: {confidence:.0%}**")
    
    if data_gaps:
        parts.append("\n**Data Limitations:**")
        for gap in data_gaps:
            parts.append(f"- {gap}")
    
    if warnings:
        parts.append("\n**Warnings:**")
        for warning in warnings:
            parts.append(f"- ⚠️ {warning}")
    
    parts.append("")
    
    # Citations
    if citations:
        parts.append("# Sources")
        for i, cite in enumerate(citations[:10], 1):  # Limit to 10 citations
            if cite.get("url"):
                parts.append(f"{i}. [{cite.get('title', 'Source')}]({cite['url']}) - {cite.get('type', 'Web')}")
            else:
                parts.append(f"{i}. {cite.get('company', 'Unknown')} {cite.get('year', '')} 10-K - {cite.get('section', '')}")
    
    return "\n".join(parts)
