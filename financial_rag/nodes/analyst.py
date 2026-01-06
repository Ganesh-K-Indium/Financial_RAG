"""
Financial Analyst Node - CFA-level analysis and reasoning.
"""
import json
from typing import Dict, Any, List
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState, Insight
from ..utils.prompts import PromptTemplates


def analyze_financial(state: AgentState) -> Dict[str, Any]:
    """
    Perform CFA-level financial analysis.
    
    This is the core reasoning node that:
    1. Synthesizes all retrieved information
    2. Performs multi-step financial reasoning
    3. Calculates derived metrics
    4. Identifies trends, risks, and opportunities
    5. Provides investment implications
    6. Uses conversation history for contextual understanding
    
    Args:
        state: Current agent state with retrieved documents
        
    Returns:
        State updates with analysis results
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    # Combine all sources
    all_docs = state.get("retrieved_docs", [])
    web_results = state.get("web_results", [])
    conversation_history = state.get("conversation_history", [])
    
    # Extract structured metrics from web results for better analysis
    structured_data = {}
    for web_result in web_results:
        # Check if this result has structured metrics
        if "structured_metrics" in web_result:
            company = web_result.get("company", "Unknown")
            year = web_result.get("year", "Unknown")
            key = f"{company}_{year}"
            
            if key not in structured_data:
                structured_data[key] = {
                    "company": company,
                    "year": year,
                    "metrics": {},
                    "source": web_result.get("url", "")
                }
            
            # Merge metrics
            for metric_name, metric_data in web_result.get("structured_metrics", {}).items():
                if metric_name not in structured_data[key]["metrics"]:
                    structured_data[key]["metrics"][metric_name] = metric_data
        
        # Also check time_series data
        if "time_series" in web_result:
            for company, years_data in web_result.get("time_series", {}).items():
                for year, metrics in years_data.items():
                    key = f"{company}_{year}"
                    if key not in structured_data:
                        structured_data[key] = {
                            "company": company,
                            "year": year,
                            "metrics": {},
                            "source": web_result.get("url", "")
                        }
                    structured_data[key]["metrics"].update(metrics)
    
    # Convert web results to document format for unified processing
    for web_result in web_results:
        content = web_result.get("content", "")
        
        # Enrich content with structured metrics if available
        if "structured_metrics" in web_result:
            metrics_summary = "\\n\\nExtracted Financial Metrics:\\n"
            for metric, data in web_result.get("structured_metrics", {}).items():
                if data.get("values"):
                    avg_val = sum(data["values"]) / len(data["values"])
                    metrics_summary += f"- {metric}: {avg_val:.2f} {data.get('unit', 'M')}\\n"
            content += metrics_summary
        
        all_docs.append({
            "id": f"web_{hash(web_result.get('url', ''))}",
            "content": content,
            "metadata": {
                "source": web_result.get("url", ""),
                "source_type": web_result.get("source_type", "web"),
                "title": web_result.get("title", ""),
                "has_structured_data": "structured_metrics" in web_result
            },
            "score": web_result.get("relevance_score", 0.5),
            "source": "web"
        })
    
    # Get user preferences for formatting
    prefs = state.get("learned_prefs", {})
    
    # Build the analysis prompt with structured data
    prompt = PromptTemplates.get_analysis_prompt(
        query=state["original_query"],
        documents=all_docs,
        quality_scores=state.get("quality_scores", {})
    )
    
    # Add structured financial data if available
    if structured_data:
        prompt += "\\n\\n=== STRUCTURED FINANCIAL DATA (High Confidence) ===\\n"
        for key, data in structured_data.items():
            prompt += f"\\n{data['company']} - FY{data['year']}:\\n"
            for metric, value in data["metrics"].items():
                if isinstance(value, dict):
                    avg = sum(value.get("values", [0])) / len(value.get("values", [1]))
                    prompt += f"  - {metric}: {avg:.2f} {value.get('unit', 'M')}\\n"
                else:
                    prompt += f"  - {metric}: {value}\\n"
            prompt += f"Source: {data['source']}\\n"
    
    # Add conversation history context if available
    if conversation_history:
        conversation_context = PromptTemplates.format_conversation_history(conversation_history)
        prompt += f"\n\nRECENT CONVERSATION CONTEXT:\n{conversation_context}\n"
        prompt += "\nIMPORTANT: If this query references previous questions or analyses, build upon that context in your response.\n"
    
    try:
        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {
                    "role": "system",
                    "content": """You are a CFA-certified senior financial analyst with 15+ years of experience 
                    analyzing 10-K reports. You think step-by-step, show your calculations, and provide 
                    investment-grade analysis. Always cite your sources and acknowledge uncertainty.
                    When conversation history is provided, reference and build upon previous context appropriately.
                    Respond only with valid JSON."""
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=config.openai.max_tokens,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Extract and structure insights
        insights = extract_insights(result)
         
        # Determine confidence and next action
        confidence = float(result.get("confidence", 0.5))
        
        if confidence < config.analysis.min_confidence:
            next_action = "human_loop"
        else:
            next_action = "synthesizer"
        
        return {
            "insights": insights,
            "final_analysis": format_analysis(result),
            "confidence": confidence,
            "extracted_metrics": result.get("key_metrics", {}),
            "risk_factors": result.get("risk_factors", []),
            "peer_comparison": result.get("peer_comparison"),
            "reasoning_steps": state.get("reasoning_steps", []) + result.get("reasoning_steps", []),
            "next_action": next_action,
            "current_node": "analyst",
            "session_context": {
                **state.get("session_context", {}),
                "analysis_result": result,
                "data_gaps": result.get("data_gaps", []),
                "citations": result.get("citations", [])
            }
        }
        
    except Exception as e:
        return {
            "errors": state.get("errors", []) + [f"Financial analysis error: {str(e)}"],
            "confidence": 0.3,
            "next_action": "human_loop",
            "current_node": "analyst"
        }


def extract_insights(analysis_result: Dict[str, Any]) -> List[Insight]:
    """Extract structured insights from analysis result."""
    insights = []
    
    # Direct answer insight
    if analysis_result.get("direct_answer"):
        insights.append({
            "category": "answer",
            "content": analysis_result["direct_answer"],
            "confidence": analysis_result.get("confidence", 0.5),
            "supporting_docs": analysis_result.get("citations", [])[:3]
        })
    
    # Metric insights
    for metric_name, metric_data in analysis_result.get("key_metrics", {}).items():
        if isinstance(metric_data, dict):
            insights.append({
                "category": "metric",
                "content": f"{metric_name}: {metric_data.get('value', 'N/A')} - {metric_data.get('calculation', '')}",
                "confidence": 0.8,
                "supporting_docs": [metric_data.get("source", "")]
            })
    
    # Trend insights
    for trend in analysis_result.get("trends", []):
        insights.append({
            "category": "trend",
            "content": trend,
            "confidence": analysis_result.get("confidence", 0.5),
            "supporting_docs": []
        })
    
    # Risk insights
    for risk in analysis_result.get("risk_factors", []):
        insights.append({
            "category": "risk",
            "content": risk,
            "confidence": 0.7,
            "supporting_docs": []
        })
    
    # Investment implications
    for implication in analysis_result.get("investment_implications", []):
        insights.append({
            "category": "opportunity",
            "content": implication,
            "confidence": analysis_result.get("confidence", 0.5),
            "supporting_docs": []
        })
    
    return insights


def format_analysis(result: Dict[str, Any]) -> str:
    """Format analysis result into readable text."""
    sections = []
    
    # Direct Answer
    if result.get("direct_answer"):
        sections.append(f"## Key Finding\n{result['direct_answer']}")
    
    # Key Metrics
    if result.get("key_metrics"):
        metrics_text = "## Key Metrics\n"
        for name, data in result["key_metrics"].items():
            if isinstance(data, dict):
                metrics_text += f"- **{name}**: {data.get('value', 'N/A')}"
                if data.get('calculation'):
                    metrics_text += f" (Calculation: {data['calculation']})"
                metrics_text += "\n"
            else:
                metrics_text += f"- **{name}**: {data}\n"
        sections.append(metrics_text)
    
    # Trends
    if result.get("trends"):
        trends_text = "## Trends\n"
        for trend in result["trends"]:
            trends_text += f"- {trend}\n"
        sections.append(trends_text)
    
    # Peer Comparison
    if result.get("peer_comparison"):
        sections.append(f"## Peer Comparison\n{result['peer_comparison']}")
    
    # Risk Factors
    if result.get("risk_factors"):
        risks_text = "## Risk Factors\n"
        for risk in result["risk_factors"]:
            risks_text += f"- ⚠️ {risk}\n"
        sections.append(risks_text)
    
    # Investment Implications
    if result.get("investment_implications"):
        impl_text = "## Investment Implications\n"
        for impl in result["investment_implications"]:
            impl_text += f"- {impl}\n"
        sections.append(impl_text)
    
    # Confidence & Limitations
    confidence = result.get("confidence", 0.5)
    confidence_emoji = "🟢" if confidence >= 0.8 else "🟡" if confidence >= 0.6 else "🔴"
    conf_text = f"## Analysis Confidence\n{confidence_emoji} **{confidence:.0%}** - {result.get('confidence_reasoning', 'Based on available data')}"
    
    if result.get("data_gaps"):
        conf_text += "\n\n**Data Limitations:**\n"
        for gap in result["data_gaps"]:
            conf_text += f"- {gap}\n"
    
    sections.append(conf_text)
    
    return "\n\n".join(sections)


def perform_multi_hop_reasoning(
    state: AgentState,
    reasoning_chain: List[Dict[str, str]]
) -> Dict[str, Any]:
    """
    Perform multi-hop reasoning for complex queries.
    
    Used when a single analysis pass isn't sufficient.
    """
    client = OpenAI(api_key=config.openai.api_key)
    
    accumulated_findings = []
    
    for step in reasoning_chain:
        prompt = PromptTemplates.MULTI_HOP_REASONING.format(
            query=state["original_query"],
            step1_findings=json.dumps(accumulated_findings),
            next_step_instruction=step["instruction"]
        )
        
        try:
            response = client.chat.completions.create(
                model=config.openai.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a CFA analyst performing multi-step analysis. Build on previous findings."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=1500
            )
            
            accumulated_findings.append({
                "step": step["name"],
                "finding": response.choices[0].message.content
            })
            
        except Exception as e:
            accumulated_findings.append({
                "step": step["name"],
                "error": str(e)
            })
    
    return {
        "reasoning_steps": [f["step"] + ": " + f.get("finding", f.get("error", ""))[:100] 
                          for f in accumulated_findings],
        "multi_hop_results": accumulated_findings
    }


def calculate_derived_metrics(raw_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate derived financial metrics from raw data.
    
    Examples:
    - Profit margins from revenue and expenses
    - Growth rates from year-over-year data
    - Ratios from balance sheet items
    """
    derived = {}
    
    try:
        # Gross margin
        if "revenue" in raw_metrics and "cost_of_goods_sold" in raw_metrics:
            revenue = float(raw_metrics["revenue"])
            cogs = float(raw_metrics["cost_of_goods_sold"])
            if revenue > 0:
                derived["gross_margin"] = {
                    "value": f"{((revenue - cogs) / revenue * 100):.1f}%",
                    "calculation": "(Revenue - COGS) / Revenue"
                }
        
        # Operating margin
        if "operating_income" in raw_metrics and "revenue" in raw_metrics:
            op_income = float(raw_metrics["operating_income"])
            revenue = float(raw_metrics["revenue"])
            if revenue > 0:
                derived["operating_margin"] = {
                    "value": f"{(op_income / revenue * 100):.1f}%",
                    "calculation": "Operating Income / Revenue"
                }
        
        # Current ratio
        if "current_assets" in raw_metrics and "current_liabilities" in raw_metrics:
            ca = float(raw_metrics["current_assets"])
            cl = float(raw_metrics["current_liabilities"])
            if cl > 0:
                derived["current_ratio"] = {
                    "value": f"{(ca / cl):.2f}",
                    "calculation": "Current Assets / Current Liabilities"
                }
        
        # Debt to equity
        if "total_debt" in raw_metrics and "total_equity" in raw_metrics:
            debt = float(raw_metrics["total_debt"])
            equity = float(raw_metrics["total_equity"])
            if equity > 0:
                derived["debt_to_equity"] = {
                    "value": f"{(debt / equity):.2f}",
                    "calculation": "Total Debt / Total Equity"
                }
        
        # Revenue growth
        if "revenue_current" in raw_metrics and "revenue_prior" in raw_metrics:
            current = float(raw_metrics["revenue_current"])
            prior = float(raw_metrics["revenue_prior"])
            if prior > 0:
                derived["revenue_growth"] = {
                    "value": f"{((current - prior) / prior * 100):.1f}%",
                    "calculation": "(Current - Prior) / Prior"
                }
                
    except (ValueError, TypeError, ZeroDivisionError):
        pass  # Skip metrics that can't be calculated
    
    return derived
