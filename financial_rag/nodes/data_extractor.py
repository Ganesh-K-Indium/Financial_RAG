"""
Precision Data Extractor Node - Targets specific data with surgical precision.

This node mimics how a human analyst specifically looks for data in:
- Footnotes and endnotes
- Detailed tables and schedules
- Management discussion sections
- Risk factor disclosures
- Accounting policy notes

It uses targeted retrieval strategies to find critical information that
might be buried deep in the 10-K.
"""
import json
import re
from typing import Dict, Any, List, Optional, Tuple
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

from ..config import config
from ..graph.state import AgentState
from ..nodes.retriever import get_embeddings


class DataExtractionTarget:
    """Defines a specific data extraction target."""
    
    def __init__(
        self,
        target_type: str,  # "footnote", "table", "policy", "risk_factor", "md&a"
        search_terms: List[str],
        expected_data_type: str,  # "numeric", "text", "table", "list"
        context_needed: str,
        priority: int = 5  # 1-10, 10 being highest
    ):
        self.target_type = target_type
        self.search_terms = search_terms
        self.expected_data_type = expected_data_type
        self.context_needed = context_needed
        self.priority = priority


class PrecisionDataExtractor:
    """
    Surgical data extraction mimicking human analyst behavior.
    
    Human analysts don't just search broadly - they know WHERE to look:
    - Revenue recognition? → Check accounting policies (Note 2)
    - Debt details? → Check long-term debt note (usually Note 10-15)
    - Risk factors? → Check Item 1A Risk Factors section
    - Segment data? → Check segment reporting note
    """
    
    # Common footnote patterns in 10-Ks
    FOOTNOTE_PATTERNS = {
        "accounting_policies": ["Note 1", "Note 2", "Summary of Significant Accounting Policies"],
        "revenue_recognition": ["Revenue Recognition", "Revenue from Contracts"],
        "debt": ["Long-term Debt", "Borrowings", "Credit Facilities", "Note [0-9]+ - Debt"],
        "leases": ["Leases", "Operating Leases", "Finance Leases"],
        "stock_compensation": ["Stock-Based Compensation", "Share-Based Compensation"],
        "pensions": ["Pension", "Retirement Plans", "Employee Benefits"],
        "income_taxes": ["Income Taxes", "Tax", "Deferred Tax"],
        "acquisitions": ["Business Combinations", "Acquisitions", "Mergers"],
        "goodwill": ["Goodwill", "Intangible Assets", "Impairment"],
        "segments": ["Segment Reporting", "Operating Segments"],
        "derivatives": ["Derivative Instruments", "Hedging", "Fair Value"],
        "commitments": ["Commitments and Contingencies", "Contingent Liabilities"],
        "equity": ["Stockholders' Equity", "Shareholders' Equity"],
        "earnings_per_share": ["Earnings Per Share", "EPS Calculation"]
    }
    
    # Section identifiers
    SECTION_IDENTIFIERS = {
        "risk_factors": ["Item 1A", "Risk Factors"],
        "md_and_a": ["Item 7", "Management's Discussion and Analysis", "MD&A"],
        "business": ["Item 1", "Business"],
        "financial_statements": ["Item 8", "Financial Statements and Supplementary Data"],
        "controls": ["Item 9A", "Controls and Procedures"]
    }

    @staticmethod
    def identify_extraction_targets(
        query: str,
        query_analysis: Dict[str, Any],
        client: OpenAI
    ) -> List[DataExtractionTarget]:
        """
        Identify specific data extraction targets based on the query.
        
        This mimics how an analyst thinks: "To answer this, I need to look at..."
        """
        prompt = f"""You are a senior equity research analyst. Given this query, identify the SPECIFIC locations in a 10-K where you would look for the needed information.

QUERY: {query}

QUERY ANALYSIS:
- Intent: {query_analysis.get('intent')}
- Required statements: {query_analysis.get('required_statements')}
- Companies: {query_analysis.get('companies')}
- Time periods: {query_analysis.get('time_periods')}

Think like an analyst:
- If they ask about revenue recognition → Look in accounting policies footnote
- If they ask about debt covenants → Look in debt footnote and MD&A
- If they ask about risk factors → Look in Item 1A Risk Factors
- If they ask about segment performance → Look in segment footnote and MD&A
- If they ask about specific line items → Look in relevant financial statement AND footnote

For each piece of information needed, specify:
1. Target type (footnote, table, md&a, risk_factors, policy, specific_section)
2. Search terms to find it
3. Expected data type (numeric, text, table, list)
4. Why this data is needed (context)
5. Priority (1-10, where 10 is critical)

RESPOND IN THIS JSON FORMAT:
{{
    "extraction_targets": [
        {{
            "target_type": "<footnote|table|md&a|risk_factors|policy|section>",
            "search_terms": ["<term1>", "<term2>"],
            "expected_data_type": "<numeric|text|table|list>",
            "context_needed": "<why we need this>",
            "priority": <1-10>,
            "typical_location": "<where analysts typically find this>"
        }}
    ],
    "analyst_reasoning": "<explain your thought process>"
}}

Examples:
- For debt questions: Target debt footnote (usually Note 10-14), search for "long-term debt", "credit facilities", "borrowings"
- For risk analysis: Target Item 1A, search for specific risk types
- For revenue breakdown: Target revenue footnote AND segment footnote"""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are an expert equity research analyst. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        targets = []
        for target_spec in result.get("extraction_targets", []):
            targets.append(
                DataExtractionTarget(
                    target_type=target_spec["target_type"],
                    search_terms=target_spec["search_terms"],
                    expected_data_type=target_spec["expected_data_type"],
                    context_needed=target_spec["context_needed"],
                    priority=target_spec.get("priority", 5)
                )
            )
        
        # Sort by priority
        targets.sort(key=lambda x: x.priority, reverse=True)
        return targets

    @staticmethod
    def targeted_retrieval(
        target: DataExtractionTarget,
        state: AgentState,
        qdrant_client: QdrantClient,
        max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Perform targeted retrieval for a specific extraction target.
        
        Uses multiple strategies:
        1. Semantic search with target-specific query
        2. Metadata filtering for known sections
        3. Keyword boosting for footnote numbers
        """
        query_analysis = state.get("query_analysis", {})
        companies = query_analysis.get("companies", [])
        time_periods = query_analysis.get("time_periods", [])
        
        # Build enhanced query for this specific target
        enhanced_query = " ".join(target.search_terms)
        enhanced_query += f" {target.context_needed}"
        
        # Get embedding for enhanced query
        embeddings = get_embeddings([enhanced_query])
        query_embedding = embeddings[0]
        
        # Build metadata filter
        filter_conditions = []
        
        if companies:
            filter_conditions.append(
                FieldCondition(key="company", match=MatchAny(any=companies))
            )
        
        # Add section-specific filters based on target type
        if target.target_type == "footnote":
            # Look for content tagged as notes/footnotes
            filter_conditions.append(
                FieldCondition(
                    key="section",
                    match=MatchAny(any=["notes", "footnotes", "note"])
                )
            )
        elif target.target_type == "risk_factors":
            filter_conditions.append(
                FieldCondition(
                    key="section",
                    match=MatchAny(any=["risk factors", "item 1a", "risks"])
                )
            )
        elif target.target_type == "md&a":
            filter_conditions.append(
                FieldCondition(
                    key="section",
                    match=MatchAny(any=["md&a", "management discussion", "item 7"])
                )
            )
        
        metadata_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        # Perform search with proper error handling
        try:
            search_results = qdrant_client.search(
                collection_name=config.qdrant.collection_name,
                query_vector=query_embedding,
                query_filter=metadata_filter,
                limit=max_results,
                with_payload=True
            )
            
            # Convert to document format
            documents = []
            for result in search_results:
                documents.append({
                    "id": str(result.id),
                    "content": result.payload.get("text", ""),
                    "metadata": result.payload,
                    "score": result.score,
                    "source": "qdrant_targeted",
                    "target_type": target.target_type
                })
            
            return documents
            
        except Exception as e:
            # Gracefully handle missing collection or connection issues
            # This is expected when vector DB hasn't been populated yet
            error_msg = str(e)
            if "Not found" in error_msg or "doesn't exist" in error_msg:
                print(f"⚠️  Vector DB collection not found - will rely on web search for {target.target_type}")
            else:
                print(f"Targeted retrieval error for {target.target_type}: {e}")
            return []  # Return empty - web search will fill the gap

    @staticmethod
    def extract_structured_data(
        documents: List[Dict[str, Any]],
        target: DataExtractionTarget,
        client: OpenAI
    ) -> Dict[str, Any]:
        """
        Extract structured data from retrieved documents for a specific target.
        
        This is like an analyst reading a footnote and extracting key data points.
        """
        # Limit document content
        context_parts = []
        for doc in documents[:15]:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "Unknown")
            
            context_parts.append(f"[Source: {source}]\n{content}\n")
        
        context = "\n---\n".join(context_parts)
        
        prompt = f"""You are a CFA analyst extracting specific data from 10-K documents.

EXTRACTION TARGET:
- Type: {target.target_type}
- Looking for: {", ".join(target.search_terms)}
- Context: {target.context_needed}
- Expected data type: {target.expected_data_type}

DOCUMENTS:
{context[:12000]}

EXTRACTION TASK:
Extract ALL relevant data points related to this target. Be thorough like a real analyst would be.

For NUMERIC data:
- Extract exact values with units
- Note time periods
- Capture comparison figures
- Include any footnote references

For TABLE data:
- Extract the full table structure
- Preserve column headers and row labels
- Note any footnotes to the table

For TEXT data:
- Extract key qualitative information
- Capture important disclosures
- Note management commentary

RESPOND IN THIS JSON FORMAT:
{{
    "found": <true/false>,
    "extracted_data": {{
        // Structure depends on expected_data_type
        // For numeric: {{"metric": value, "unit": "...", "period": "..."}}
        // For table: {{"headers": [...], "rows": [[...]]}}
        // For text: {{"key_points": [...], "full_text": "..."}}
    }},
    "source_references": ["<where each piece came from>"],
    "confidence": <0.0-1.0>,
    "analyst_notes": "<any important context or caveats>",
    "related_footnotes": ["<footnote numbers or references>"]
}}"""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are a precise data extractor. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=3000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        return result


def extract_precise_data(state: AgentState) -> Dict[str, Any]:
    """
    Main node function for precision data extraction.
    
    This node is called when:
    1. The query requires specific data from footnotes or detailed sections
    2. Initial retrieval didn't capture the precise data needed
    3. Financial calculations require specific inputs
    
    It mimics how a human analyst would:
    1. Identify EXACTLY where to look
    2. Go directly to those sections
    3. Extract specific data points with context
    4. Validate and cross-reference
    """
    client = OpenAI(api_key=config.openai.api_key)
    from ..nodes.retriever import get_qdrant_client
    qdrant_client = get_qdrant_client()
    extractor = PrecisionDataExtractor()
    
    query = state["original_query"]
    query_analysis = state.get("query_analysis", {})
    existing_docs = state.get("retrieved_docs", [])
    extracted_metrics = state.get("extracted_metrics", {})
    
    # Check if we already have data requirements from calculator
    data_requirements = extracted_metrics.get("data_requirements", [])
    
    # Step 1: Identify extraction targets
    extraction_targets = extractor.identify_extraction_targets(
        query,
        query_analysis,
        client
    )
    
    if not extraction_targets:
        # No specific extraction needed
        return {
            "next_action": "analyst",
            "current_node": "data_extractor",
            "reasoning_steps": state.get("reasoning_steps", []) + [
                "No specific data extraction targets identified"
            ]
        }
    
    # Step 2: Perform targeted retrieval for each target
    all_targeted_docs = []
    extraction_results = {}
    
    for target in extraction_targets[:5]:  # Limit to top 5 targets
        # Retrieve documents specific to this target
        targeted_docs = extractor.targeted_retrieval(
            target,
            state,
            qdrant_client,
            max_results=10
        )
        
        if targeted_docs:
            # Extract structured data from these documents
            extracted = extractor.extract_structured_data(
                targeted_docs,
                target,
                client
            )
            
            extraction_results[target.target_type] = {
                "target_info": {
                    "search_terms": target.search_terms,
                    "context": target.context_needed,
                    "priority": target.priority
                },
                "extraction": extracted,
                "document_count": len(targeted_docs)
            }
            
            # Add to document pool
            all_targeted_docs.extend(targeted_docs)
    
    # Step 3: Update state with extracted data
    extracted_metrics["precise_extractions"] = extraction_results
    
    # Build reasoning steps
    reasoning = state.get("reasoning_steps", [])
    reasoning.append(f"Identified {len(extraction_targets)} specific extraction targets")
    reasoning.append(f"Performed targeted retrieval for {len(extraction_results)} targets")
    
    found_count = sum(1 for r in extraction_results.values() if r["extraction"].get("found"))
    reasoning.append(f"Successfully extracted data from {found_count}/{len(extraction_results)} targets")
    
    # Determine next action
    if found_count / max(len(extraction_results), 1) >= 0.7:
        next_action = "calculator"  # Have good data, proceed to calculations
        reasoning.append("Sufficient precise data extracted - ready for calculations")
    elif found_count > 0:
        next_action = "analyst"  # Have some data, proceed with caveats
        reasoning.append("Partial data extracted - proceeding with available information")
    else:
        next_action = "web_search"  # Need external data
        reasoning.append("Insufficient data in 10-K - searching external sources")
    
    return {
        "retrieved_docs": all_targeted_docs,  # Add targeted docs to existing pool
        "extracted_metrics": extracted_metrics,
        "reasoning_steps": reasoning,
        "next_action": next_action,
        "current_node": "data_extractor",
        "iteration": state.get("iteration", 0) + 1
    }
