"""
Qdrant Retriever Node - Semantic search for 10-K documents.
"""
import json
from typing import Dict, Any, List
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

from ..config import config
from ..graph.state import AgentState, Document, QualityScores
from ..utils.prompts import PromptTemplates


def get_qdrant_client() -> QdrantClient:
    """Initialize Qdrant client."""
    return QdrantClient(
        url=config.qdrant.url,
        api_key=config.qdrant.api_key
    )


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using OpenAI."""
    client = OpenAI(api_key=config.openai.api_key)
    
    response = client.embeddings.create(
        model=config.openai.embedding_model,
        input=texts
    )
    
    return [item.embedding for item in response.data]


def build_metadata_filter(state: AgentState) -> Filter | None:
    """Build Qdrant filter from query analysis."""
    query_analysis = state.get("query_analysis", {})
    
    conditions = []
    
    # Filter by companies if specified
    companies = query_analysis.get("companies", [])
    if companies:
        conditions.append(
            FieldCondition(
                key="company",
                match=MatchAny(any=companies)
            )
        )
    
    # Filter by time periods if specified
    time_periods = query_analysis.get("time_periods", [])
    if time_periods:
        # Extract years from time periods
        years = []
        for period in time_periods:
            # Try to extract year (e.g., "2023", "FY2023", "2023-2024")
            import re
            year_matches = re.findall(r'20\d{2}', period)
            years.extend(year_matches)
        
        if years:
            conditions.append(
                FieldCondition(
                    key="year",
                    match=MatchAny(any=years)
                )
            )
    
    # Filter by required sections if specified
    sections = query_analysis.get("required_statements", [])
    section_mapping = {
        "income_statement": ["income statement", "revenue", "profit and loss"],
        "balance_sheet": ["balance sheet", "assets", "liabilities"],
        "cash_flow": ["cash flow", "cash flows"],
        "notes": ["notes to financial statements", "footnotes"],
        "MD&A": ["management discussion", "MD&A", "management's discussion"]
    }
    
    section_terms = []
    for section in sections:
        section_terms.extend(section_mapping.get(section, [section]))
    
    if section_terms and len(section_terms) < 20:  # Reasonable limit
        conditions.append(
            FieldCondition(
                key="section",
                match=MatchAny(any=section_terms)
            )
        )
    
    if conditions:
        return Filter(must=conditions)
    return None


def calculate_quality_score(
    results: List[Dict],
    query_analysis: Dict[str, Any]
) -> QualityScores:
    """
    Calculate quality scores for retrieved results.
    
    Considers:
    - Relevance scores from vector search
    - Coverage of required information
    - Recency of documents
    """
    if not results:
        return {
            "retrieval_quality": 0.0,
            "web_quality": 0.0,
            "combined_quality": 0.0,
            "coverage": 0.0,
            "recency": 0.0
        }
    
    # Average relevance score
    scores = [r.get("score", 0) for r in results]
    avg_score = sum(scores) / len(scores) if scores else 0
    
    # Coverage assessment
    required_statements = set(query_analysis.get("required_statements", []))
    found_sections = set()
    for r in results:
        section = r.get("metadata", {}).get("section", "").lower()
        for stmt in required_statements:
            if stmt.lower() in section:
                found_sections.add(stmt)
    
    coverage = len(found_sections) / len(required_statements) if required_statements else 1.0
    
    # Recency assessment
    import datetime
    current_year = datetime.datetime.now().year
    years = []
    for r in results:
        year = r.get("metadata", {}).get("year")
        if year:
            try:
                years.append(int(year))
            except ValueError:
                pass
    
    if years:
        avg_year = sum(years) / len(years)
        recency = max(0, min(1, (avg_year - (current_year - 5)) / 5))
    else:
        recency = 0.5  # Unknown recency
    
    # Combined quality
    retrieval_quality = avg_score * 0.5 + coverage * 0.3 + recency * 0.2
    
    return {
        "retrieval_quality": round(retrieval_quality, 3),
        "web_quality": 0.0,  # Updated by web search if triggered
        "combined_quality": round(retrieval_quality, 3),
        "coverage": round(coverage, 3),
        "recency": round(recency, 3)
    }


def retrieve_qdrant(state: AgentState) -> Dict[str, Any]:
    """
    Retrieve relevant documents from Qdrant vector database.
    
    This node:
    1. Embeds each sub-query with context from conversation history
    2. Searches Qdrant with metadata filtering
    3. Re-ranks by relevance and recency
    4. Assesses quality to determine if web search is needed
    
    Args:
        state: Current agent state
        
    Returns:
        State updates with retrieved documents and quality scores
    """
    try:
        qdrant = get_qdrant_client()
        
        # Get sub-queries to search
        sub_queries = state.get("decomposed_queries", [state["original_query"]])
        conversation_history = state.get("conversation_history", [])
        
        # Enhance queries with conversation context if relevant
        if conversation_history:
            # Add brief context to queries to improve retrieval
            last_query = next((msg["content"] for msg in reversed(conversation_history) if msg.get("role") == "user"), None)
            if last_query and last_query != state["original_query"]:
                # This might be a follow-up question
                sub_queries = [f"{last_query} {q}" for q in sub_queries]
        
        # Build metadata filter
        metadata_filter = build_metadata_filter(state)
        
        all_results: List[Document] = []
        seen_ids = set()
        
        # Embed and search for each sub-query
        embeddings = get_embeddings(sub_queries)
        
        for query, embedding in zip(sub_queries, embeddings):
            try:
                search_results = qdrant.search(
                    collection_name=config.qdrant.collection_name,
                    query_vector=embedding,
                    query_filter=metadata_filter,
                    limit=config.qdrant.top_k,
                    score_threshold=config.qdrant.score_threshold
                )
                
                for result in search_results:
                    doc_id = str(result.id)
                    if doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_results.append({
                            "id": doc_id,
                            "content": result.payload.get("content", ""),
                            "metadata": {
                                "company": result.payload.get("company", ""),
                                "year": result.payload.get("year", ""),
                                "section": result.payload.get("section", ""),
                                "source": result.payload.get("source", ""),
                                "page": result.payload.get("page", "")
                            },
                            "score": result.score,
                            "source": "qdrant"
                        })
                        
            except Exception as e:
                state_errors = state.get("errors", [])
                state_errors.append(f"Search error for query '{query[:50]}...': {str(e)}")
        
        # Re-rank results by combined score (relevance + recency)
        all_results = rerank_results(all_results, state.get("query_analysis", {}))
        
        # Calculate quality scores
        quality_scores = calculate_quality_score(
            all_results,
            state.get("query_analysis", {})
        )
        
        # Determine next action based on quality
        if quality_scores["retrieval_quality"] < config.analysis.min_quality_score:
            next_action = "web_search"
        elif quality_scores["retrieval_quality"] < config.analysis.high_quality_score:
            next_action = "human_loop"
        else:
            next_action = "analyst"
        
        return {
            "retrieved_docs": all_results,
            "quality_scores": quality_scores,
            "next_action": next_action,
            "current_node": "retriever",
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"Retrieved {len(all_results)} documents from Qdrant",
                f"Quality score: {quality_scores['retrieval_quality']:.2f}",
                f"Coverage: {quality_scores['coverage']:.2f}",
                f"Next action: {next_action}"
            ]
        }
        
    except Exception as e:
        return {
            "retrieved_docs": [],
            "quality_scores": {
                "retrieval_quality": 0.0,
                "web_quality": 0.0,
                "combined_quality": 0.0,
                "coverage": 0.0,
                "recency": 0.0
            },
            "next_action": "web_search",  # Fall back to web search
            "current_node": "retriever",
            "errors": state.get("errors", []) + [f"Qdrant retrieval error: {str(e)}"]
        }


def rerank_results(
    results: List[Document],
    query_analysis: Dict[str, Any]
) -> List[Document]:
    """
    Re-rank results by relevance, recency, and section importance.
    """
    import datetime
    current_year = datetime.datetime.now().year
    
    # Section importance weights
    section_weights = {
        "income statement": 1.2,
        "revenue": 1.2,
        "balance sheet": 1.1,
        "cash flow": 1.1,
        "md&a": 1.3,
        "management discussion": 1.3,
        "risk factors": 1.2,
        "notes": 1.0
    }
    
    for result in results:
        base_score = result.get("score", 0)
        
        # Recency boost
        try:
            year = int(result.get("metadata", {}).get("year", current_year - 2))
            recency_boost = 1 + (year - (current_year - 5)) * 0.05
        except ValueError:
            recency_boost = 1.0
        
        # Section importance boost
        section = result.get("metadata", {}).get("section", "").lower()
        section_boost = 1.0
        for key, weight in section_weights.items():
            if key in section:
                section_boost = max(section_boost, weight)
        
        # Calculate final score
        result["score"] = base_score * recency_boost * section_boost
    
    # Sort by final score
    results.sort(key=lambda x: x.get("score", 0), reverse=True)
    
    return results
