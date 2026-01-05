"""
Web Search Node - OpenAI Responses API web search for financial information.
"""
import json
from typing import Dict, Any, List
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState, WebResult
from ..utils.prompts import PromptTemplates


def search_web(state: AgentState) -> Dict[str, Any]:
    """
    Search the web for additional financial information using OpenAI Responses API.
    
    This node is triggered when:
    1. Qdrant retrieval quality is below threshold
    2. Specific information is missing
    3. More recent data is needed
    
    Uses OpenAI's Responses API with web search tool to find:
    - SEC EDGAR filings
    - Company investor relations pages
    - Financial news and analysis
    
    Args:
        state: Current agent state
        
    Returns:
        State updates with web results and updated quality scores
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    # Determine what we're searching for
    original_query = state["original_query"]
    query_analysis = state.get("query_analysis", {})
    quality_scores = state.get("quality_scores", {})
    
    # Identify information gaps
    missing_info = identify_missing_info(state)
    
    # Generate search queries
    search_queries = generate_search_queries(
        original_query,
        query_analysis,
        missing_info
    )
    
    all_web_results: List[WebResult] = []
    
    for search_query in search_queries[:3]:  # Limit to 3 searches
        try:
            # Use Chat Completions API with search preview model (fastest web search)
            # gpt-4o-mini-search-preview has web search integrated for minimal latency
            response = client.chat.completions.create(
                model="gpt-4o-mini-search-preview",
                messages=[
                    {
                        "role": "user",
                        "content": f"""Find financial data about: {search_query}
                        
Original query: {original_query}
Missing info: {', '.join(missing_info) if missing_info else 'General data'}

Return the search results with URLs and key data extracted."""
                    }
                ]
            )
            
            # Extract results from response
            response_text = response.choices[0].message.content
            web_results_from_text = extract_web_results_from_text(response_text, search_query)
            all_web_results.extend(web_results_from_text)
                
        except Exception as e:
            state_errors = state.get("errors", [])
            state_errors.append(f"Web search error for '{search_query[:50]}': {str(e)}")
            print(f"DEBUG: Web search error: {str(e)}")  # Debug logging
            print(f"DEBUG: Web search error: {str(e)}")  # Debug logging
    
    # Update quality scores with web results
    updated_quality = update_quality_with_web_results(
        state.get("quality_scores", {}),
        all_web_results
    )
    
    # Determine next action based on combined quality
    if updated_quality["combined_quality"] < 0.5:
        next_action = "human_loop"
    else:
        next_action = "analyst"
    
    return {
        "web_results": all_web_results,
        "quality_scores": updated_quality,
        "next_action": next_action,
        "current_node": "web_search",
        "reasoning_steps": state.get("reasoning_steps", []) + [
            f"Web search found {len(all_web_results)} additional results",
            f"Combined quality updated to: {updated_quality['combined_quality']:.2f}",
            f"Next action: {next_action}"
        ]
    }


def extract_web_results_from_text(response_text: str, search_query: str) -> List[WebResult]:
    """
    Extract web results from Chat Completions API response text.
    The search preview model embeds search results in its response.
    
    Args:
        response_text: Text response from chat.completions API
        search_query: The original search query
        
    Returns:
        List of WebResult dictionaries
    """
    import re
    
    results: List[WebResult] = []
    
    # Look for URLs in the response
    url_pattern = r'https?://[^\s\)"\]<>]+'
    urls = re.findall(url_pattern, response_text)
    
    if urls:
        # Create results from found URLs
        for url in urls[:5]:  # Limit to 5 results
            # Determine source type
            source_type = "other"
            if "sec.gov" in url.lower() or "edgar" in url.lower():
                source_type = "edgar"
            elif "investor" in url.lower() or "ir." in url.lower():
                source_type = "ir_site"
            elif any(x in url.lower() for x in ["bloomberg", "reuters", "cnbc", "wsj", "ft.com", "financial"]):
                source_type = "news"
            
            # Extract domain name for title
            domain = re.search(r'https?://(?:www\.)?([^/]+)', url)
            title = domain.group(1) if domain else "Financial Source"
            
            results.append({
                "title": title,
                "url": url,
                "content": response_text[:500],
                "source_type": source_type,
                "relevance_score": 0.85 if source_type == "edgar" else 0.75 if source_type == "ir_site" else 0.65
            })
    
    # If no URLs found but we have content, treat entire response as a result
    if not results and response_text.strip():
        results.append({
            "title": f"Search: {search_query[:40]}",
            "url": "",
            "content": response_text[:1000],
            "source_type": "other",
            "relevance_score": 0.6
        })
    
    return results


def identify_missing_info(state: AgentState) -> List[str]:
    """Identify what information is missing based on query analysis and retrieved docs."""
    query_analysis = state.get("query_analysis", {})
    retrieved_docs = state.get("retrieved_docs", [])
    
    missing = []
    
    # Check if we have required statements
    required_statements = set(query_analysis.get("required_statements", []))
    found_sections = set()
    
    for doc in retrieved_docs:
        section = doc.get("metadata", {}).get("section", "").lower()
        for stmt in required_statements:
            if stmt.lower() in section:
                found_sections.add(stmt)
    
    missing_statements = required_statements - found_sections
    if missing_statements:
        missing.extend([f"{stmt} data" for stmt in missing_statements])
    
    # Check if we have required companies
    required_companies = set(query_analysis.get("companies", []))
    found_companies = set()
    
    for doc in retrieved_docs:
        company = doc.get("metadata", {}).get("company", "").lower()
        for comp in required_companies:
            if comp.lower() in company:
                found_companies.add(comp)
    
    missing_companies = required_companies - found_companies
    if missing_companies:
        missing.extend([f"{comp} financial data" for comp in missing_companies])
    
    # Check time periods
    required_periods = query_analysis.get("time_periods", [])
    if required_periods and not retrieved_docs:
        missing.extend([f"{period} data" for period in required_periods])
    
    return missing


def generate_search_queries(
    original_query: str,
    query_analysis: Dict[str, Any],
    missing_info: List[str]
) -> List[str]:
    """Generate targeted web search queries."""
    queries = []
    
    companies = query_analysis.get("companies", [])
    time_periods = query_analysis.get("time_periods", [])
    intent = query_analysis.get("intent", "general")
    
    # Generate company-specific queries
    for company in companies[:2]:
        if time_periods:
            for period in time_periods[:1]:
                queries.append(f"{company} 10-K {period} SEC EDGAR filing")
                queries.append(f"{company} annual report {period} investor relations")
        else:
            queries.append(f"{company} latest 10-K annual report SEC filing")
    
    # Generate queries for missing info
    for info in missing_info[:2]:
        if companies:
            queries.append(f"{companies[0]} {info}")
        else:
            queries.append(f"{info} {original_query[:50]}")
    
    # Add intent-specific queries
    if intent == "comparison" and len(companies) >= 2:
        queries.append(f"{companies[0]} vs {companies[1]} financial comparison")
    elif intent == "trends":
        queries.append(f"{companies[0] if companies else 'company'} revenue growth trend analysis")
    elif intent == "risk":
        queries.append(f"{companies[0] if companies else 'company'} risk factors 10-K")
    
    # Fallback to original query if no specific queries
    if not queries:
        queries.append(f"{original_query} SEC filing financial data")
    
    return queries[:5]  # Limit total queries


def update_quality_with_web_results(
    current_quality: Dict[str, float],
    web_results: List[WebResult]
) -> Dict[str, float]:
    """Update quality scores after web search."""
    if not web_results:
        return current_quality
    
    # Calculate web quality
    relevance_scores = [r.get("relevance_score", 0) for r in web_results]
    avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0
    
    # Boost for authoritative sources
    source_boost = 0
    for result in web_results:
        source_type = result.get("source_type", "other")
        if source_type == "edgar":
            source_boost += 0.15
        elif source_type == "ir_site":
            source_boost += 0.1
        elif source_type == "news":
            source_boost += 0.05
    
    source_boost = min(source_boost, 0.3)  # Cap the boost
    
    web_quality = min(avg_relevance + source_boost, 1.0)
    
    # Combine with existing quality
    retrieval_quality = current_quality.get("retrieval_quality", 0)
    combined_quality = max(retrieval_quality, web_quality) * 0.7 + min(retrieval_quality, web_quality) * 0.3
    
    return {
        "retrieval_quality": current_quality.get("retrieval_quality", 0),
        "web_quality": round(web_quality, 3),
        "combined_quality": round(combined_quality, 3),
        "coverage": min(current_quality.get("coverage", 0) + 0.2, 1.0),  # Web helps coverage
        "recency": max(current_quality.get("recency", 0), 0.9)  # Web results are usually recent
    }
