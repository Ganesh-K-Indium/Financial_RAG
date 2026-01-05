"""
GPT Prompt Templates for Financial RAG Agent.
Contains all prompts used by the agent for analysis and reasoning.
"""
from typing import Dict, List, Any


class PromptTemplates:
    """Collection of prompt templates for the financial RAG agent."""
    
    # ==================== Query Analyzer Prompts ====================
    
    QUERY_ANALYSIS = """You are a senior financial analyst at a top investment bank. Your task is to analyze and decompose a user's query about financial statements and 10-K reports.

USER QUERY: {query}

Analyze this query and provide a structured breakdown. Consider:
1. What is the primary intent? (metrics analysis, trend analysis, peer comparison, risk assessment, general inquiry)
2. Which financial statements are needed? (income_statement, balance_sheet, cash_flow, notes, MD&A)
3. What time periods are relevant?
4. Which companies are mentioned or implied?
5. What sub-queries would help answer this completely?
6. Does this query reference or build upon previous conversation context?

RESPOND IN THIS EXACT JSON FORMAT:
{{
    "intent": "<primary intent>",
    "required_statements": ["<statement1>", "<statement2>"],
    "sub_queries": [
        "<specific sub-query 1>",
        "<specific sub-query 2>"
    ],
    "time_periods": ["<period1>", "<period2>"],
    "companies": ["<company1>", "<company2>"],
    "complexity": <1-10 score>,
    "reasoning": "<brief explanation of your analysis>",
    "references_previous_context": <true/false>
}}

COMPLEXITY SCORING:
- 1-3: Simple fact lookup (e.g., "What was Apple's revenue in 2023?")
- 4-6: Multi-factor analysis (e.g., "How did margins change?")
- 7-10: Complex comparative analysis, trend identification, or investment thesis

Be thorough - missing a required statement or sub-query will result in incomplete analysis."""

    QUERY_REFINEMENT = """Based on user feedback, refine the query analysis.

ORIGINAL QUERY: {original_query}
PREVIOUS ANALYSIS: {previous_analysis}
USER FEEDBACK: {feedback}

Provide an updated analysis incorporating the feedback. Respond in the same JSON format."""

    # ==================== Financial Analyst Prompts ====================
    
    FINANCIAL_ANALYSIS = """You are a CFA-certified senior financial analyst with expertise in 10-K report analysis. Think step-by-step like a real analyst would.

QUERY: {query}

RETRIEVED CONTEXT:
{context}

QUALITY ASSESSMENT:
- Data completeness: {coverage}%
- Source reliability: {reliability}
- Data recency: {recency}

ANALYSIS TASK:
Analyze the query using the provided context. Structure your analysis as follows:

## 1. DIRECT ANSWER
Provide a clear, direct answer to the query with specific numbers and facts.

## 2. KEY METRICS & CALCULATIONS
- Extract relevant metrics from the data
- Calculate derived metrics (margins, growth rates, ratios)
- Show your calculations

## 3. TREND ANALYSIS
- Identify year-over-year trends
- Note any significant changes or inflection points
- Compare to historical patterns

## 4. PEER COMPARISON (if applicable)
- Compare to industry benchmarks
- Note relative positioning
- Identify competitive advantages/disadvantages

## 5. RISK FACTORS
- Identify risks mentioned in the 10-K
- Note any red flags in the numbers
- Assess sustainability of trends

## 6. INVESTMENT IMPLICATIONS
- What does this mean for investors?
- Key takeaways for decision-making
- What to watch going forward

## 7. CONFIDENCE ASSESSMENT
Provide a confidence score (0.0-1.0) and explain:
- What data supported your analysis
- What data was missing or uncertain
- Any caveats or limitations

IMPORTANT:
- Be specific with numbers, not vague
- Show your reasoning process
- Cite which sources support each point
- Acknowledge when data is insufficient
- Don't make up numbers - say "not available" if missing

FORMAT YOUR RESPONSE AS JSON:
{{
    "direct_answer": "<concise answer>",
    "key_metrics": {{
        "<metric_name>": {{
            "value": "<value>",
            "calculation": "<how computed>",
            "source": "<citation>"
        }}
    }},
    "trends": ["<trend1>", "<trend2>"],
    "peer_comparison": "<comparison summary or null>",
    "risk_factors": ["<risk1>", "<risk2>"],
    "investment_implications": ["<implication1>", "<implication2>"],
    "confidence": <0.0-1.0>,
    "confidence_reasoning": "<explanation>",
    "reasoning_steps": ["<step1>", "<step2>", "<step3>"],
    "data_gaps": ["<what's missing>"],
    "citations": ["<source1>", "<source2>"]
}}"""

    MULTI_HOP_REASONING = """You need to perform multi-hop financial reasoning.

QUERY: {query}

STEP 1 FINDINGS: {step1_findings}

Now perform the next step of analysis:
{next_step_instruction}

Build upon the previous findings to derive deeper insights."""

    @staticmethod
    def format_conversation_history(conversation_history: list) -> str:
        """Format conversation history for inclusion in prompts."""
        if not conversation_history:
            return "[No previous conversation]"
        
        # Take last 5 messages to avoid context overflow
        recent = conversation_history[-5:]
        formatted = []
        
        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Truncate long messages
            if len(content) > 300:
                content = content[:300] + "...[truncated]"
            formatted.append(f"{role.upper()}: {content}")
        
        return "\n".join(formatted)

    # ==================== Retrieval & Search Prompts ====================
    
    SEARCH_QUERY_ENHANCEMENT = """Enhance this financial query for better semantic search results.

ORIGINAL QUERY: {query}
CONTEXT: Searching 10-K annual reports in a vector database

Generate 3 enhanced search queries that:
1. Include financial terminology
2. Reference specific sections (MD&A, Notes, Risk Factors)
3. Include relevant synonyms

Return as JSON array: ["query1", "query2", "query3"]"""

    WEB_SEARCH_QUERY = """Generate web search queries to find financial information.

QUERY: {query}
MISSING INFORMATION: {missing_info}

Generate search queries targeting:
1. SEC EDGAR filings
2. Company investor relations
3. Financial news sources

Return as JSON array: ["query1", "query2", "query3"]"""

    # ==================== Synthesis Prompts ====================
    
    SYNTHESIZE_RESPONSE = """You are preparing a final analysis report for an investor.

ORIGINAL QUERY: {query}

ANALYSIS RESULTS:
{analysis}

USER PREFERENCES:
- Detail level: {detail_level}
- Format preference: {format_pref}
- Focus areas: {focus_areas}

Create a polished, professional response that:
1. Leads with the key finding
2. Provides supporting evidence
3. Notes any limitations
4. Suggests follow-up considerations

Maintain an analyst's professional tone. Be direct and actionable."""

    EXECUTIVE_SUMMARY = """Create an executive summary of this financial analysis.

FULL ANALYSIS: {analysis}

Provide a 3-5 sentence summary hitting:
- Key finding
- Most important metric
- Main risk or opportunity
- Confidence level"""

    # ==================== Human Loop Prompts ====================
    
    APPROVAL_REQUEST = """Preparing for human approval checkpoint.

QUERY: {query}
PLANNED APPROACH: {approach}
SOURCES FOUND: {source_count}
QUALITY SCORE: {quality_score}

Generate a clear, concise message asking the user if they want to proceed.
Include:
- What you found
- Your planned analysis approach
- Any concerns or uncertainties
- Options: proceed/modify/stop"""

    FEEDBACK_EXTRACTION = """Extract structured preferences from user feedback.

FEEDBACK: {feedback}
CONTEXT: {context}

Extract:
1. Preferred detail level (brief/moderate/detailed)
2. Format preferences (bullets/prose/tables)
3. Focus areas (metrics/risks/opportunities/all)
4. Any specific requests
5. Sentiment (positive/negative/neutral)

Return as JSON."""

    # ==================== Utility Methods ====================
    
    @classmethod
    def format_context(cls, documents: List[Dict[str, Any]], max_length: int = 8000) -> str:
        """Format retrieved documents into context string."""
        context_parts = []
        current_length = 0
        
        for doc in documents:
            doc_text = f"""
--- SOURCE: {doc.get('metadata', {}).get('source', 'Unknown')} ---
Company: {doc.get('metadata', {}).get('company', 'N/A')}
Year: {doc.get('metadata', {}).get('year', 'N/A')}
Section: {doc.get('metadata', {}).get('section', 'N/A')}
Relevance Score: {doc.get('score', 0):.2f}

{doc.get('content', '')}
---
"""
            if current_length + len(doc_text) > max_length:
                break
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n".join(context_parts) if context_parts else "No relevant documents found."
    
    @classmethod
    def get_analysis_prompt(
        cls,
        query: str,
        documents: List[Dict[str, Any]],
        quality_scores: Dict[str, float]
    ) -> str:
        """Generate complete analysis prompt with context."""
        context = cls.format_context(documents)
        
        return cls.FINANCIAL_ANALYSIS.format(
            query=query,
            context=context,
            coverage=quality_scores.get('coverage', 0) * 100,
            reliability="High" if quality_scores.get('retrieval_quality', 0) > 0.8 else "Moderate",
            recency="Current" if quality_scores.get('recency', 0) > 0.8 else "Historical"
        )
