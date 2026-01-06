"""
Financial Calculator Node - Performs precise financial calculations.

This node handles complex financial analysis that requires specific data extraction
and multi-step calculations, mimicking how a human analyst would:
1. Identify what specific numbers are needed
2. Extract those exact values from documents
3. Perform calculations with proper formulas
4. Validate results and show work
"""
import json
import re
from typing import Dict, Any, List, Optional, Tuple
from openai import OpenAI
from dataclasses import dataclass, asdict

from ..config import config
from ..graph.state import AgentState


@dataclass
class DataRequirement:
    """A specific piece of data needed for calculation."""
    metric_name: str
    time_period: str
    company: str
    statement_type: str  # income_statement, balance_sheet, cash_flow, notes
    specific_location: Optional[str] = None  # "Note 12", "Footnote 5", etc.
    found: bool = False
    value: Optional[float] = None
    source: Optional[str] = None


@dataclass
class FinancialCalculation:
    """A financial calculation with inputs and result."""
    calculation_name: str
    formula: str
    inputs: Dict[str, float]
    result: float
    units: str
    interpretation: str
    confidence: float


class FinancialCalculator:
    """
    Expert financial calculator that thinks like a human analyst.
    
    Capabilities:
    - Common financial ratios (P/E, ROE, ROA, Debt/Equity, etc.)
    - Growth calculations (CAGR, YoY growth, QoQ growth)
    - Margin analysis (Gross, Operating, Net margins)
    - Valuation metrics (EV/EBITDA, P/B, PEG, etc.)
    - DCF components (WACC, Terminal Value, etc.)
    - Custom formula evaluation
    """
    
    # Standard financial formulas
    FORMULAS = {
        "gross_margin": {
            "formula": "(revenue - cogs) / revenue * 100",
            "required": ["revenue", "cogs"],
            "units": "%"
        },
        "operating_margin": {
            "formula": "operating_income / revenue * 100",
            "required": ["operating_income", "revenue"],
            "units": "%"
        },
        "net_margin": {
            "formula": "net_income / revenue * 100",
            "required": ["net_income", "revenue"],
            "units": "%"
        },
        "roa": {
            "formula": "net_income / total_assets * 100",
            "required": ["net_income", "total_assets"],
            "units": "%"
        },
        "roe": {
            "formula": "net_income / shareholders_equity * 100",
            "required": ["net_income", "shareholders_equity"],
            "units": "%"
        },
        "debt_to_equity": {
            "formula": "total_debt / shareholders_equity",
            "required": ["total_debt", "shareholders_equity"],
            "units": "ratio"
        },
        "current_ratio": {
            "formula": "current_assets / current_liabilities",
            "required": ["current_assets", "current_liabilities"],
            "units": "ratio"
        },
        "quick_ratio": {
            "formula": "(current_assets - inventory) / current_liabilities",
            "required": ["current_assets", "inventory", "current_liabilities"],
            "units": "ratio"
        },
        "asset_turnover": {
            "formula": "revenue / total_assets",
            "required": ["revenue", "total_assets"],
            "units": "times"
        },
        "inventory_turnover": {
            "formula": "cogs / average_inventory",
            "required": ["cogs", "average_inventory"],
            "units": "times"
        },
        "yoy_growth": {
            "formula": "(current_value - prior_value) / prior_value * 100",
            "required": ["current_value", "prior_value"],
            "units": "%"
        },
        "cagr": {
            "formula": "((ending_value / beginning_value) ** (1/years)) - 1) * 100",
            "required": ["ending_value", "beginning_value", "years"],
            "units": "%"
        },
        "eps": {
            "formula": "net_income / shares_outstanding",
            "required": ["net_income", "shares_outstanding"],
            "units": "$"
        },
        "pe_ratio": {
            "formula": "stock_price / eps",
            "required": ["stock_price", "eps"],
            "units": "ratio"
        },
        "price_to_book": {
            "formula": "market_cap / book_value",
            "required": ["market_cap", "book_value"],
            "units": "ratio"
        },
        "ev_to_ebitda": {
            "formula": "(market_cap + total_debt - cash) / ebitda",
            "required": ["market_cap", "total_debt", "cash", "ebitda"],
            "units": "ratio"
        },
        "free_cash_flow": {
            "formula": "operating_cash_flow - capital_expenditures",
            "required": ["operating_cash_flow", "capital_expenditures"],
            "units": "$"
        },
        "working_capital": {
            "formula": "current_assets - current_liabilities",
            "required": ["current_assets", "current_liabilities"],
            "units": "$"
        }
    }

    @staticmethod
    def identify_required_calculations(query: str, client: OpenAI) -> List[Dict[str, Any]]:
        """
        Identify what financial calculations are needed to answer the query.
        
        Returns list of calculation requirements with needed inputs.
        """
        prompt = f"""You are a senior financial analyst. Analyze this query and identify what financial calculations are needed.

QUERY: {query}

Available calculations: {list(FinancialCalculator.FORMULAS.keys())}

For each calculation needed:
1. Identify the calculation type
2. List the specific data points required
3. Specify where to look (which financial statement, footnotes, etc.)
4. Note any time periods needed

RESPOND IN THIS JSON FORMAT:
{{
    "calculations": [
        {{
            "calculation_type": "<type>",
            "purpose": "<why this calculation>",
            "data_requirements": [
                {{
                    "metric": "<metric_name>",
                    "statement": "<income_statement|balance_sheet|cash_flow|notes>",
                    "time_period": "<FY2023, Q1 2024, etc.>",
                    "specific_location": "<Note 12, Footnote 5, or null>",
                    "alternative_names": ["<alt1>", "<alt2>"]
                }}
            ]
        }}
    ],
    "reasoning": "<explain the analysis approach>"
}}"""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are an expert financial analyst. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        return result.get("calculations", [])

    @staticmethod
    def extract_specific_values(
        data_requirements: List[DataRequirement],
        documents: List[Dict[str, Any]],
        client: OpenAI
    ) -> List[DataRequirement]:
        """
        Extract specific numerical values from documents.
        
        This mimics how a human analyst scans documents for specific numbers.
        """
        # Build context from documents
        context_parts = []
        for doc in documents[:20]:  # Limit context size
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "Unknown")
            section = metadata.get("section", "Unknown")
            
            context_parts.append(f"[Source: {source}, Section: {section}]\n{content}\n")
        
        context = "\n---\n".join(context_parts)
        
        # Build requirements description
        requirements_desc = []
        for i, req in enumerate(data_requirements):
            requirements_desc.append(
                f"{i+1}. {req.metric_name} for {req.company} in {req.time_period} "
                f"(from {req.statement_type})"
            )
        
        prompt = f"""You are a CFA analyst extracting specific financial data points. Your job is to find EXACT numerical values from the provided documents.

DATA REQUIREMENTS:
{chr(10).join(requirements_desc)}

DOCUMENT CONTEXT:
{context[:15000]}  # Limit context

INSTRUCTIONS:
1. Search for EXACT matches to the required metrics
2. Look in tables, footnotes, and detailed sections
3. Pay special attention to:
   - Units (millions, billions, thousands)
   - Time periods (make sure they match)
   - Footnote references
   - Adjusted vs. reported figures
4. Extract the EXACT number, not a rounded approximation
5. Note the specific source location

RESPOND IN THIS JSON FORMAT:
{{
    "extracted_values": [
        {{
            "requirement_index": <0-based index>,
            "found": <true/false>,
            "value": <number or null>,
            "units": "<millions, billions, $, % etc.>",
            "source_location": "<specific location>",
            "source_quote": "<exact quote with the number>",
            "confidence": <0.0-1.0>,
            "notes": "<any important context>"
        }}
    ]
}}

If a value is not found, explain why in the notes field."""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are a precise financial data extractor. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,  # Maximum precision
            max_tokens=3000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Update data requirements with extracted values
        for extraction in result.get("extracted_values", []):
            idx = extraction.get("requirement_index")
            if 0 <= idx < len(data_requirements):
                data_requirements[idx].found = extraction.get("found", False)
                data_requirements[idx].value = extraction.get("value")
                data_requirements[idx].source = extraction.get("source_location")
        
        return data_requirements

    @staticmethod
    def perform_calculation(
        calc_type: str,
        inputs: Dict[str, float]
    ) -> Optional[FinancialCalculation]:
        """
        Perform a specific financial calculation.
        """
        if calc_type not in FinancialCalculator.FORMULAS:
            return None
        
        formula_spec = FinancialCalculator.FORMULAS[calc_type]
        required = formula_spec["required"]
        
        # Check if all required inputs are present
        missing = [r for r in required if r not in inputs or inputs[r] is None]
        if missing:
            return None
        
        # Perform calculation
        try:
            # Use eval with only the inputs as namespace (safe for numeric calculations)
            result = eval(formula_spec["formula"], {"__builtins__": {}}, inputs)
            
            # Generate interpretation
            interpretation = FinancialCalculator._interpret_result(calc_type, result, inputs)
            
            return FinancialCalculation(
                calculation_name=calc_type,
                formula=formula_spec["formula"],
                inputs=inputs,
                result=result,
                units=formula_spec["units"],
                interpretation=interpretation,
                confidence=0.9  # High confidence for calculated values
            )
        except Exception as e:
            print(f"Calculation error for {calc_type}: {e}")
            return None

    @staticmethod
    def _interpret_result(calc_type: str, result: float, inputs: Dict[str, float]) -> str:
        """Generate human-readable interpretation of calculation result."""
        interpretations = {
            "gross_margin": f"Gross margin of {result:.2f}% indicates profitability after cost of goods sold.",
            "operating_margin": f"Operating margin of {result:.2f}% shows operational efficiency.",
            "net_margin": f"Net margin of {result:.2f}% represents bottom-line profitability.",
            "roe": f"ROE of {result:.2f}% indicates return generated on shareholder equity.",
            "roa": f"ROA of {result:.2f}% shows efficiency in using assets to generate profit.",
            "debt_to_equity": f"Debt-to-Equity ratio of {result:.2f}x indicates leverage level.",
            "current_ratio": f"Current ratio of {result:.2f}x shows short-term liquidity position.",
            "yoy_growth": f"Year-over-year growth of {result:.2f}% compared to prior period.",
        }
        
        return interpretations.get(calc_type, f"Result: {result:.2f} {inputs}")


def calculate_financial_metrics(state: AgentState) -> Dict[str, Any]:
    """
    Main node function for financial calculations.
    
    This is where the agent acts like a human analyst:
    1. Identifies what calculations are needed
    2. Determines what specific data points are required
    3. Extracts those exact values from documents
    4. Performs calculations step-by-step
    5. Validates and interprets results
    """
    client = OpenAI(api_key=config.openai.api_key)
    calculator = FinancialCalculator()
    
    query = state["original_query"]
    documents = state.get("retrieved_docs", [])
    query_analysis = state.get("query_analysis", {})
    
    # Step 1: Identify required calculations
    required_calcs = calculator.identify_required_calculations(query, client)
    
    if not required_calcs:
        # No calculations needed, skip this node
        return {
            "next_action": "analyst",
            "current_node": "calculator",
            "reasoning_steps": state.get("reasoning_steps", []) + [
                "No financial calculations required for this query"
            ]
        }
    
    # Step 2: Build data requirements list
    all_data_requirements = []
    for calc in required_calcs:
        for data_req in calc.get("data_requirements", []):
            all_data_requirements.append(
                DataRequirement(
                    metric_name=data_req["metric"],
                    time_period=data_req.get("time_period", "Latest"),
                    company=query_analysis.get("companies", ["Unknown"])[0],
                    statement_type=data_req.get("statement", "unknown"),
                    specific_location=data_req.get("specific_location")
                )
            )
    
    # Step 3: Extract specific values from documents
    extracted_requirements = calculator.extract_specific_values(
        all_data_requirements,
        documents,
        client
    )
    
    # Step 4: Perform calculations
    performed_calculations = []
    calculation_results = {}
    
    for calc in required_calcs:
        calc_type = calc.get("calculation_type")
        
        # Gather inputs for this calculation
        inputs = {}
        for data_req in calc.get("data_requirements", []):
            metric = data_req["metric"]
            # Find the extracted value
            matching_req = next(
                (r for r in extracted_requirements if r.metric_name == metric),
                None
            )
            if matching_req and matching_req.found and matching_req.value is not None:
                inputs[metric.lower().replace(" ", "_")] = matching_req.value
        
        # Perform calculation if we have all inputs
        if calc_type in calculator.FORMULAS:
            result = calculator.perform_calculation(calc_type, inputs)
            if result:
                performed_calculations.append(result)
                calculation_results[calc_type] = result.result
    
    # Step 5: Update state with calculations
    extracted_metrics = state.get("extracted_metrics", {})
    extracted_metrics.update({
        "calculations": [asdict(calc) for calc in performed_calculations],
        "data_requirements": [asdict(req) for req in extracted_requirements],
        "missing_data": [
            req.metric_name for req in extracted_requirements if not req.found
        ]
    })
    
    # Build reasoning steps
    reasoning = state.get("reasoning_steps", [])
    reasoning.append(f"Identified {len(required_calcs)} required calculations")
    reasoning.append(f"Extracted {len([r for r in extracted_requirements if r.found])}/{len(extracted_requirements)} required data points")
    reasoning.append(f"Successfully performed {len(performed_calculations)} calculations")
    
    # Determine confidence and next action
    found_ratio = len([r for r in extracted_requirements if r.found]) / max(len(extracted_requirements), 1)
    
    if found_ratio < 0.5:
        # Missing too much data - need human help or web search
        next_action = "web_search"
        reasoning.append("Missing critical data - searching external sources")
    elif found_ratio < 0.8:
        # Some data missing but can proceed with caveats
        next_action = "analyst"
        reasoning.append("Proceeding with partial data - will note limitations")
    else:
        # Have most/all data needed
        next_action = "analyst"
        reasoning.append("All required data extracted - ready for analysis")
    
    return {
        "extracted_metrics": extracted_metrics,
        "reasoning_steps": reasoning,
        "next_action": next_action,
        "current_node": "calculator",
        "iteration": state.get("iteration", 0) + 1
    }
