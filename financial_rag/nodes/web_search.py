"""
Enhanced Web Search Node - Retrieves financial data when 10-K retrieval is insufficient.

This node now integrates with the enhanced financial analysis features:
- Supports calculator's data requirement retrieval
- Targeted extraction like data_extractor for specific information
- Structured data extraction (not just content)
- Calculation support for missing values
"""
import json
import re
from typing import Dict, Any, List, Optional
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState, WebResult
from ..utils.prompts import PromptTemplates


# ==================== SEC Filing Parser ====================

class SECFilingParser:
    """Parse structured financial data from SEC filings."""
    
    @staticmethod
    def extract_financial_metrics(text: str, companies: List[str], years: List[str]) -> Dict[str, Any]:
        """
        Extract structured financial metrics from SEC filing text.
        
        Looks for:
        - Revenue, Net Income, Operating Income
        - Earnings Per Share (EPS)
        - Assets, Liabilities, Equity
        - Cash flows
        - Margins and ratios
        """
        metrics = {}
        
        # Patterns for common financial metrics
        patterns = {
            "revenue": r"(?:revenue|net sales|total revenue)\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "net_income": r"(?:net income|net earnings)\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "operating_income": r"operating income\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "eps": r"(?:earnings per share|eps)\D+(\d+\.\d+)",
            "total_assets": r"total assets\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "total_liabilities": r"total liabilities\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "stockholders_equity": r"(?:stockholders|shareholders).{0,20}equity\D+(\d+[,\d]*(?:\.\d+)?)\s*(?:million|billion|M|B)?",
        }
        
        text_lower = text.lower()
        
        for metric_name, pattern in patterns.items():
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            values = []
            for match in matches:
                value_str = match.group(1).replace(",", "")
                try:
                    value = float(value_str)
                    # Detect unit (billion or million)
                    context = text_lower[max(0, match.start()-50):match.end()+20]
                    if "billion" in context or " b" in context:
                        value *= 1000  # Convert to millions for consistency
                    values.append(value)
                except ValueError:
                    continue
            
            if values:
                metrics[metric_name] = {
                    "values": values,
                    "unit": "million",
                    "count": len(values)
                }
        
        return metrics
    
    @staticmethod
    def extract_time_series(text: str, companies: List[str], years: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Extract multi-year financial data from tables or comparisons.
        
        Returns: {company: {year: {metric: value}}}
        """
        time_series = {}
        
        # Look for table-like structures with years
        year_pattern = r"(20\d{2})"
        years_in_text = re.findall(year_pattern, text)
        
        if not years_in_text:
            return time_series
        
        # For each company and year combination, try to find metrics
        for company in companies:
            if company.lower() not in text.lower():
                continue
                
            time_series[company] = {}
            
            for year in set(years_in_text):
                # Find section mentioning this year
                year_sections = []
                for match in re.finditer(year, text):
                    start = max(0, match.start() - 500)
                    end = min(len(text), match.end() + 500)
                    year_sections.append(text[start:end])
                
                # Extract metrics from year sections
                year_metrics = {}
                for section in year_sections:
                    metrics = SECFilingParser.extract_financial_metrics(section, [company], [year])
                    for metric, data in metrics.items():
                        if data["values"]:
                            year_metrics[metric] = data["values"][0]  # Take first value
                
                if year_metrics:
                    time_series[company][year] = year_metrics
        
        return time_series


class EnhancedWebSearcher:
    """
    Enhanced web searcher that supports all financial analysis features.
    
    Capabilities:
    - Targeted search for specific data requirements
    - Structured data extraction (not just content)
    - Support for calculations
    - Cross-reference validation
    - Source authority weighting
    """
    
    # Source authority ranking
    SOURCE_AUTHORITY = {
        "sec.gov": 1.0,      # SEC EDGAR - highest authority
        "edgar": 0.95,       # EDGAR documents
        "investor": 0.90,    # Company IR pages
        "ir.": 0.90,         # Investor Relations
        "yahoo-finance": 0.85,  # Yahoo Finance
        "bloomberg": 0.85,   # Bloomberg
        "cnbc": 0.80,        # CNBC
        "wsj": 0.80,         # Wall Street Journal
        "reuters": 0.80,     # Reuters
        "ft.com": 0.80,      # Financial Times
        "marketwatch": 0.75, # MarketWatch
        "seeking-alpha": 0.70, # Seeking Alpha
    }
    
    def __init__(self, client: OpenAI):
        self.client = client
    
    def search_for_data_requirements(
        self,
        data_requirements: List[Dict[str, Any]],
        query: str,
        state: AgentState
    ) -> List[WebResult]:
        """
        Search web for specific data requirements with structured extraction.
        
        This is the ENHANCED version that extracts structured financial metrics from SEC filings.
        """
        results = []
        
        companies = state.get("query_analysis", {}).get("companies", [])
        years = state.get("query_analysis", {}).get("time_periods", [])
        
        # Group requirements by company and year for efficient batch searching
        company_year_groups = {}
        for req in data_requirements:
            if req.get("status") == "found":
                continue
            
            company = req.get("company", companies[0] if companies else "")
            year = req.get("year", years[0] if years else "2023")
            key = f"{company}_{year}"
            
            if key not in company_year_groups:
                company_year_groups[key] = []
            company_year_groups[key].append(req)
        
        # Search for each company-year combination
        for key, reqs in company_year_groups.items():
            parts = key.rsplit("_", 1)
            company = parts[0] if len(parts) > 1 else companies[0] if companies else "Unknown"
            year = parts[1] if len(parts) > 1 else years[0] if years else "2023"
            
            metrics_needed = [r.get("metric", "") for r in reqs]
            
            # Build comprehensive search query
            search_query = f"{company} SEC 10-K fiscal year {year} financial statements {' '.join(metrics_needed[:3])}"
            
            # Search using OpenAI search-preview model
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini-search-preview",
                    messages=[{
                        "role": "user",
                        "content": search_query
                    }],
                    max_tokens=1500  # Increased for more data
                )
                
                text = response.choices[0].message.content
                
                # Use SEC parser to extract structured metrics
                structured_metrics = SECFilingParser.extract_financial_metrics(
                    text=text,
                    companies=[company],
                    years=[year]
                )
                
                time_series = SECFilingParser.extract_time_series(
                    text=text,
                    companies=[company],
                    years=[year]
                )
                
                # Convert to web results format
                urls = re.findall(r"https?://[^\s\)\"\]<>]+", text)
                sec_url = next((u for u in urls if "sec.gov" in u.lower()), urls[0] if urls else "")
                
                # Create comprehensive result
                results.append({
                    "title": f"{company} Financial Data FY{year}",
                    "url": sec_url,
                    "content": text[:1000],
                    "source_type": "edgar" if "sec.gov" in sec_url else "other",
                    "relevance_score": 0.95 if "sec.gov" in sec_url else 0.7,
                    "structured_metrics": structured_metrics,
                    "time_series": time_series,
                    "extraction_method": "web_structured",
                    "companies": [company],
                    "years": [year]
                })
                
            except Exception as e:
                print(f"⚠️  Search failed for {company} {year}: {e}")
                continue
        
        return results
    
    def search_for_extraction_targets(
        self,
        targets: List[Dict[str, Any]],
        state: AgentState
    ) -> List[WebResult]:
        """
        Search for extraction targets identified by data_extractor.
        
        Example targets:
        - Footnote: "Long-term debt covenants"
        - Table: "Segment revenue breakdown"
        - MD&A: "Risk factor analysis"
        """
        client = OpenAI(api_key=config.openai.api_key)
        all_results = []
        
        companies = state.get('query_analysis', {}).get('companies', [])
        company = companies[0] if companies else "company"
        
        for target in targets[:3]:
            target_type = target.get('target_type', '')
            search_terms = target.get('search_terms', [])
            search_query = f"{company} {' OR '.join(search_terms)} 10-K SEC filing"
            
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini-search-preview",
                    messages=[
                        {
                            "role": "user",
                            "content": f"""Find {target_type} information: {', '.join(search_terms)}
                            
Company: {company}
Target type: {target_type}
Context: {target.get('context_needed', '')}

Return complete information with URLs and exact quotes."""
                        }
                    ]
                )
                
                response_text = response.choices[0].message.content
                results = self._extract_targeted_info(
                    response_text,
                    target_type,
                    search_terms
                )
                all_results.extend(results)
            except Exception as e:
                print(f"Error searching for {target_type}: {e}")
                continue
        
        return all_results
    
    def search_for_calculations(
        self,
        calculation_requirements: List[Dict[str, Any]],
        state: AgentState
    ) -> List[WebResult]:
        """
        Search for data needed to support financial calculations.
        
        When calculator needs specific inputs:
        - "Current assets for balance sheet"
        - "Operating cash flow for FCF calculation"
        - "Historical earnings for CAGR"
        """
        client = OpenAI(api_key=config.openai.api_key)
        all_results = []
        
        companies = state.get('query_analysis', {}).get('companies', [])
        
        for calc_req in calculation_requirements[:3]:
            calc_type = calc_req.get('calculation_type', '')
            inputs_needed = calc_req.get('inputs_needed', [])
            
            for company in companies:
                search_query = f"{company} {calc_type} {' '.join(inputs_needed)} SEC filing"
                
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini-search-preview",
                        messages=[
                            {
                                "role": "user",
                                "content": f"""Find financial data for {calc_type} calculation:
                                
Company: {company}
Calculation: {calc_type}
Required inputs: {', '.join(inputs_needed)}

Return exact numerical values with units and fiscal periods."""
                            }
                        ]
                    )
                    
                    response_text = response.choices[0].message.content
                    results = self._extract_calculation_data(
                        response_text,
                        company,
                        calc_type,
                        inputs_needed
                    )
                    all_results.extend(results)
                except Exception as e:
                    print(f"Error searching for {calc_type}: {e}")
                    continue
        
        return all_results
    
    def _extract_structured_data(
        self,
        text: str,
        requirement: str,
        data_type: str
    ) -> List[WebResult]:
        """Extract structured data from search results."""
        results = []
        
        # Extract URLs
        url_pattern = r'https?://[^\s\)"\]<>]+'
        urls = re.findall(url_pattern, text)
        
        for url in urls[:3]:
            # Determine source authority
            authority = self._get_source_authority(url)
            
            results.append({
                "title": f"Data: {requirement}",
                "url": url,
                "content": text[:500],
                "source_type": self._classify_source(url),
                "relevance_score": authority,
                "data_type": data_type,
                "extraction_method": "web_structured"
            })
        
        return results
    
    def _extract_targeted_info(
        self,
        text: str,
        target_type: str,
        search_terms: List[str]
    ) -> List[WebResult]:
        """Extract targeted information matching extraction patterns."""
        results = []
        
        url_pattern = r'https?://[^\s\)"\]<>]+'
        urls = re.findall(url_pattern, text)
        
        # Calculate relevance based on how many search terms appear in text
        text_lower = text.lower()
        matching_terms = sum(1 for term in search_terms if term.lower() in text_lower)
        relevance = min(0.5 + (matching_terms * 0.1), 1.0)
        
        for url in urls[:3]:
            authority = self._get_source_authority(url)
            
            results.append({
                "title": f"{target_type.upper()}: {', '.join(search_terms[:2])}",
                "url": url,
                "content": text[:800],  # More context for targeted extraction
                "source_type": self._classify_source(url),
                "relevance_score": authority * relevance,
                "target_type": target_type,
                "extraction_method": "web_targeted"
            })
        
        return results
    
    def _extract_calculation_data(
        self,
        text: str,
        company: str,
        calc_type: str,
        inputs_needed: List[str]
    ) -> List[WebResult]:
        """Extract data specifically for calculations."""
        results = []
        
        # Extract numerical values
        number_pattern = r'\$?[\d,]+\.?\d*\s*(?:B|M|billion|million)?'
        numbers = re.findall(number_pattern, text)
        
        url_pattern = r'https?://[^\s\)"\]<>]+'
        urls = re.findall(url_pattern, text)
        
        for url in urls[:3]:
            authority = self._get_source_authority(url)
            
            results.append({
                "title": f"Calc Input: {calc_type}",
                "url": url,
                "content": text[:600],
                "source_type": self._classify_source(url),
                "relevance_score": authority,
                "calculation_type": calc_type,
                "numerical_values": numbers,
                "extraction_method": "web_calculation"
            })
        
        return results
    
    def _get_source_authority(self, url: str) -> float:
        """Get authority score for URL."""
        url_lower = url.lower()
        
        for source, authority in self.SOURCE_AUTHORITY.items():
            if source in url_lower:
                return authority
        
        return 0.6  # Default authority
    
    def _classify_source(self, url: str) -> str:
        """Classify source type based on URL."""
        url_lower = url.lower()
        
        if "sec.gov" in url_lower or "edgar" in url_lower:
            return "edgar"
        elif "investor" in url_lower or "ir." in url_lower:
            return "ir_site"
        elif any(x in url_lower for x in ["bloomberg", "cnbc", "reuters", "wsj", "ft.com"]):
            return "news"
        elif "yahoo" in url_lower or "finance" in url_lower:
            return "finance_data"
        else:
            return "other"


def search_web(state: AgentState) -> Dict[str, Any]:
    """
    Enhanced web search node supporting all financial analysis features.
    
    This node is triggered when:
    1. Vector DB retrieval quality is below threshold
    2. Calculator needs specific data
    3. Data extractor couldn't find targeted information
    4. More recent data is needed
    
    Returns data in formats compatible with:
    - Financial Calculator (structured numeric data)
    - Data Extractor (targeted extraction results)
    - Analyst (rich context for synthesis)
    """
    client = OpenAI(api_key=config.openai.api_key)
    searcher = EnhancedWebSearcher(client)
    
    original_query = state["original_query"]
    query_analysis = state.get("query_analysis", {})
    extracted_metrics = state.get("extracted_metrics", {})
    extraction_targets = state.get("extraction_targets", [])
    data_gaps = state.get("data_gaps", [])  # NEW: Handle data gaps from data_extractor
    
    reasoning = state.get("reasoning_steps", [])
    all_web_results: List[WebResult] = []
    
    companies = query_analysis.get("companies", [])
    years = query_analysis.get("time_periods", [])
    
    # Priority 1: Fill data gaps identified by data_extractor
    if data_gaps:
        reasoning.append(f"🔍 Filling {len(data_gaps)} data gaps from extraction failures")
        for gap in data_gaps:
            gap_type = gap.get("type", "")
            search_terms = gap.get("search_terms", [])
            
            # Build targeted search for this gap
            search_query = f"{' '.join(companies)} {' '.join(search_terms)} {' '.join(years)} SEC 10-K"
            
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini-search-preview",
                    messages=[{
                        "role": "user",
                        "content": f"Find specific financial data: {search_query}"
                    }],
                    max_tokens=1500
                )
                
                text = response.choices[0].message.content
                
                # Extract structured metrics
                structured_metrics = SECFilingParser.extract_financial_metrics(
                    text=text,
                    companies=companies,
                    years=years
                )
                
                urls = re.findall(r"https?://[^\s\)\"\]<>]+", text)
                sec_url = next((u for u in urls if "sec.gov" in u.lower()), urls[0] if urls else "")
                
                all_web_results.append({
                    "title": f"Gap Fill: {gap_type}",
                    "url": sec_url,
                    "content": text[:1000],
                    "source_type": "edgar" if "sec.gov" in sec_url else "other",
                    "relevance_score": 0.9,
                    "structured_metrics": structured_metrics,
                    "extraction_method": "gap_fill",
                    "filled_gap": gap
                })
                
            except Exception as e:
                reasoning.append(f"⚠️  Failed to fill gap {gap_type}: {str(e)[:50]}")
    
    # Priority 2: Search for missing data requirements (from calculator)
    if extracted_metrics.get("data_requirements"):
        missing_requirements = [
            r for r in extracted_metrics["data_requirements"]
            if not r.get('found', False)
        ]
        
        if missing_requirements:
            reasoning.append(f"Searching web for {len(missing_requirements)} missing data requirements")
            web_results = searcher.search_for_data_requirements(
                missing_requirements,
                original_query,
                state
            )
            all_web_results.extend(web_results)
    
    # Strategy 2: Search for extraction targets (from data_extractor)
    if extraction_targets:
        reasoning.append(f"Searching web for {len(extraction_targets)} extraction targets")
        web_results = searcher.search_for_extraction_targets(
            extraction_targets,
            state
        )
        all_web_results.extend(web_results)
    
    # Strategy 3: Search for calculation support
    if extracted_metrics.get("pending_calculations"):
        reasoning.append(f"Searching web to support {len(extracted_metrics['pending_calculations'])} calculations")
        web_results = searcher.search_for_calculations(
            extracted_metrics["pending_calculations"],
            state
        )
        all_web_results.extend(web_results)
    
    # Fallback: Broad search if no specific targets - WITH STRUCTURED EXTRACTION
    if not all_web_results:
        reasoning.append("⚠️  No vector DB data - performing comprehensive web search")
        missing_info = identify_missing_info(state)
        
        # For comparison queries, search each company separately for better results
        if len(companies) > 1 and ("compare" in original_query.lower() or "vs" in original_query.lower()):
            reasoning.append(f"📊 Comparative analysis detected - searching {len(companies)} companies individually")
            
            for company in companies:
                for year in years[:3]:  # Limit to 3 years
                    search_query = f"{company} SEC 10-K fiscal year {year} profitability revenue net income operating income financial performance"
                    
                    try:
                        response = client.chat.completions.create(
                            model="gpt-4o-mini-search-preview",
                            messages=[{
                                "role": "user",
                                "content": search_query
                            }],
                            max_tokens=1500
                        )
                        
                        text = response.choices[0].message.content
                        
                        # Extract structured metrics
                        structured_metrics = SECFilingParser.extract_financial_metrics(
                            text=text,
                            companies=[company],
                            years=[year]
                        )
                        
                        time_series = SECFilingParser.extract_time_series(
                            text=text,
                            companies=[company],
                            years=[year]
                        )
                        
                        urls = re.findall(r"https?://[^\s\)\"\]<>]+", text)
                        sec_url = next((u for u in urls if "sec.gov" in u.lower()), urls[0] if urls else "")
                        
                        all_web_results.append({
                            "title": f"{company} Financial Data FY{year}",
                            "url": sec_url,
                            "content": text[:1000],
                            "source_type": "edgar" if "sec.gov" in sec_url else "other",
                            "relevance_score": 0.85,
                            "structured_metrics": structured_metrics,
                            "time_series": time_series,
                            "extraction_method": "comprehensive_search",
                            "company": company,
                            "year": year
                        })
                        
                    except Exception as e:
                        reasoning.append(f"⚠️  Search failed for {company} {year}: {str(e)[:30]}")
        else:
            # Standard broad search for non-comparison queries
            search_queries = generate_search_queries(
                original_query,
                query_analysis,
                missing_info
            )
            
            for search_query in search_queries[:3]:
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini-search-preview",
                        messages=[{
                            "role": "user",
                            "content": f"""Find financial data: {search_query}

Original query: {original_query}

Return results with URLs, exact data, and sources."""
                        }]
                    )
                    
                    response_text = response.choices[0].message.content
                    web_results = _extract_web_results_from_text(response_text, search_query)
                    all_web_results.extend(web_results)
                except Exception as e:
                    reasoning.append(f"Web search error: {str(e)[:50]}")
                    print(f"Web search error: {e}")
    
    # Update quality scores
    updated_quality = _update_quality_with_web_results(
        state.get("quality_scores", {}),
        all_web_results
    )
    
    # Determine next action based on combined quality and retrieved data
    next_action = "analyst"  # Default to analyst
    
    if updated_quality["combined_quality"] < 0.5:
        next_action = "human_loop"
        reasoning.append("Combined quality still low - escalating to human review")
    elif extracted_metrics.get("pending_calculations"):
        next_action = "calculator"
        reasoning.append("Web results retrieved - ready for calculations")
    elif extraction_targets:
        next_action = "analyst"  # Can proceed with extraction results
        reasoning.append("Web extraction complete - ready for analysis")
    
    reasoning.append(f"Retrieved {len(all_web_results)} web results (combined quality: {updated_quality['combined_quality']:.2f})")
    
    return {
        "web_results": all_web_results,
        "quality_scores": updated_quality,
        "next_action": next_action,
        "current_node": "web_search",
        "reasoning_steps": reasoning
    }



def identify_missing_info(state: AgentState) -> List[str]:
    """Identify what information is missing based on query analysis and retrieved docs."""
    query_analysis = state.get("query_analysis", {})
    retrieved_docs = state.get("retrieved_docs", [])
    extracted_metrics = state.get("extracted_metrics", {})
    
    missing = []
    
    # Check for missing data requirements from calculator
    if extracted_metrics.get("data_requirements"):
        missing_data_reqs = [
            req for req in extracted_metrics["data_requirements"]
            if not req.get('found', False)
        ]
        if missing_data_reqs:
            missing.extend([f"{req.get('metric_name', 'data')}" for req in missing_data_reqs[:3]])
    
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


def _extract_web_results_from_text(response_text: str, search_query: str) -> List[WebResult]:
    """Extract web results from Chat Completions API response text."""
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


def _update_quality_with_web_results(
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

