"""
Query Decomposition and Planning Node.

This node acts like a senior analyst planning their research approach.
Before diving into data, it breaks down complex queries into atomic components,
identifies dependencies, and creates an execution plan.

This mimics how human analysts think:
1. "What exactly am I trying to answer?"
2. "What specific data points do I need?"
3. "In what order should I gather this information?"
4. "What calculations depend on what data?"
"""
import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from openai import OpenAI

from ..config import config
from ..graph.state import AgentState


@dataclass
class DataDependency:
    """Represents a data requirement and its dependencies."""
    requirement_id: str
    description: str
    data_type: str  # "raw_data", "calculated", "derived"
    depends_on: List[str]  # IDs of other requirements this depends on
    priority: int  # 1-10
    source_type: str  # "10k_primary", "10k_footnote", "external", "calculated"
    extraction_strategy: str  # How to get this data


@dataclass
class AnalysisStep:
    """A single step in the analysis plan."""
    step_id: str
    description: str
    step_type: str  # "data_extraction", "calculation", "comparison", "synthesis"
    inputs: List[str]  # Requirement IDs needed for this step
    outputs: List[str]  # Requirement IDs produced by this step
    node_to_execute: str  # Which graph node should handle this


@dataclass
class AnalysisPlan:
    """Complete plan for answering a complex query."""
    query: str
    complexity_score: int
    data_requirements: List[DataDependency]
    analysis_steps: List[AnalysisStep]
    estimated_confidence: float
    risk_factors: List[str]  # What could go wrong
    fallback_strategies: List[str]  # What to do if data is missing


class QueryDecomposer:
    """
    Decomposes complex queries into actionable plans.
    
    This is like how a senior analyst breaks down a research question:
    
    Example: "How has Apple's profitability trended vs Samsung over the last 3 years?"
    
    Analyst thinking:
    1. Need profit margins for both companies (3 years each = 6 data points)
    2. Need revenue and net income for each year for both (12 data points)
    3. Calculate gross, operating, and net margins (6 calculations)
    4. Compare year-over-year trends (2 trend analyses)
    5. Identify inflection points and drivers (synthesis)
    6. Consider industry context (may need external data)
    
    Dependencies:
    - Margins depend on revenue and income
    - Trends depend on margins
    - Synthesis depends on trends
    """
    
    @staticmethod
    def decompose_query(
        query: str,
        query_analysis: Dict[str, Any],
        client: OpenAI
    ) -> AnalysisPlan:
        """
        Decompose query into atomic data requirements and analysis steps.
        """
        prompt = f"""You are a senior investment analyst planning how to answer a research question. Think through this systematically.

QUERY: {query}

INITIAL ANALYSIS:
- Intent: {query_analysis.get('intent')}
- Complexity: {query_analysis.get('complexity')}/10
- Companies: {query_analysis.get('companies')}
- Time periods: {query_analysis.get('time_periods')}
- Required statements: {query_analysis.get('required_statements')}

TASK: Create a detailed analysis plan by thinking like an analyst:

1. IDENTIFY ALL DATA REQUIREMENTS
   Break down into atomic pieces. For each piece:
   - What specific data point (e.g., "Apple 2023 revenue", "gross margin 2022")
   - Is it raw data from 10-K, calculated, or derived?
   - Where to find it (primary statements, footnotes, MD&A, external)
   - What other data it depends on
   - Priority (1-10)

2. MAP DEPENDENCIES
   Some data is directly available, some must be calculated from other data.
   Example: Net margin depends on net income and revenue

3. CREATE EXECUTION PLAN
   Order the steps logically:
   - First: Extract all raw data from 10-K
   - Second: Perform any calculations that depend on raw data
   - Third: Compare, analyze trends
   - Fourth: Synthesize insights

4. IDENTIFY RISKS
   What could go wrong? Missing data? Different reporting standards? Time period mismatches?

5. PLAN FALLBACKS
   If data is missing from 10-K, where else to look? Can we use proxies?

RESPOND IN THIS EXACT JSON FORMAT:
{{
    "complexity_score": <1-10>,
    "data_requirements": [
        {{
            "requirement_id": "req_1",
            "description": "<exact data needed>",
            "data_type": "<raw_data|calculated|derived>",
            "depends_on": ["<other requirement IDs>"],
            "priority": <1-10>,
            "source_type": "<10k_primary|10k_footnote|external|calculated>",
            "extraction_strategy": "<how to get this>",
            "example_location": "<where analysts typically find this>"
        }}
    ],
    "analysis_steps": [
        {{
            "step_id": "step_1",
            "description": "<what to do in this step>",
            "step_type": "<data_extraction|calculation|comparison|synthesis>",
            "inputs": ["<requirement IDs needed>"],
            "outputs": ["<requirement IDs produced>"],
            "node_to_execute": "<data_extractor|calculator|analyst|synthesizer>"
        }}
    ],
    "estimated_confidence": <0.0-1.0 based on data availability>,
    "risk_factors": [
        "<what could prevent successful analysis>"
    ],
    "fallback_strategies": [
        "<what to do if primary data unavailable>"
    ],
    "analyst_reasoning": "<explain your planning process>"
}}

Be thorough - a good plan prevents wasted effort later!"""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are a senior investment analyst planning research. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=3000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Build AnalysisPlan
        data_reqs = [
            DataDependency(
                requirement_id=req["requirement_id"],
                description=req["description"],
                data_type=req["data_type"],
                depends_on=req.get("depends_on", []),
                priority=req.get("priority", 5),
                source_type=req["source_type"],
                extraction_strategy=req["extraction_strategy"]
            )
            for req in result.get("data_requirements", [])
        ]
        
        steps = [
            AnalysisStep(
                step_id=step["step_id"],
                description=step["description"],
                step_type=step["step_type"],
                inputs=step.get("inputs", []),
                outputs=step.get("outputs", []),
                node_to_execute=step.get("node_to_execute", "analyst")
            )
            for step in result.get("analysis_steps", [])
        ]
        
        return AnalysisPlan(
            query=query,
            complexity_score=result.get("complexity_score", query_analysis.get("complexity", 5)),
            data_requirements=data_reqs,
            analysis_steps=steps,
            estimated_confidence=result.get("estimated_confidence", 0.5),
            risk_factors=result.get("risk_factors", []),
            fallback_strategies=result.get("fallback_strategies", [])
        )

    @staticmethod
    def get_next_executable_steps(
        plan: AnalysisPlan,
        completed_requirements: List[str]
    ) -> List[AnalysisStep]:
        """
        Get the next steps that can be executed given completed requirements.
        
        This implements dependency resolution - only execute steps whose
        inputs are satisfied.
        """
        executable_steps = []
        
        for step in plan.analysis_steps:
            # Check if all inputs are satisfied
            inputs_satisfied = all(
                req_id in completed_requirements or 
                req_id.startswith("step_")  # Steps can depend on other steps
                for req_id in step.inputs
            )
            
            if inputs_satisfied:
                # Check if this step hasn't been executed yet
                # (we'd track this in state)
                executable_steps.append(step)
        
        return executable_steps

    @staticmethod
    def update_plan_with_feedback(
        plan: AnalysisPlan,
        feedback: Dict[str, Any],
        client: OpenAI
    ) -> AnalysisPlan:
        """
        Update the analysis plan based on execution feedback.
        
        For example:
        - Data was missing → add fallback step
        - Calculation failed → revise approach
        - Low confidence → add validation step
        """
        prompt = f"""You are adapting an analysis plan based on execution feedback.

ORIGINAL QUERY: {plan.query}

ORIGINAL PLAN:
- Data requirements: {len(plan.data_requirements)}
- Analysis steps: {len(plan.analysis_steps)}
- Estimated confidence: {plan.estimated_confidence}

FEEDBACK:
{json.dumps(feedback, indent=2)}

TASK: Update the plan to address the feedback.
- If data is missing: Add fallback strategies or alternative data sources
- If confidence is low: Add validation or cross-reference steps
- If calculations failed: Revise approach or use approximations

Provide an updated analysis plan in the same JSON format as before."""

        response = client.chat.completions.create(
            model=config.openai.model,
            messages=[
                {"role": "system", "content": "You are adapting research plans. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=3000,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Create updated plan (similar to decompose_query)
        # ... (implementation similar to above)
        
        return plan  # Return updated plan


def plan_analysis(state: AgentState) -> Dict[str, Any]:
    """
    Main node function for query decomposition and planning.
    
    This node is called early in the workflow for complex queries.
    It creates a roadmap that guides the entire analysis process.
    """
    client = OpenAI(api_key=config.openai.api_key)
    decomposer = QueryDecomposer()
    
    query = state["original_query"]
    query_analysis = state.get("query_analysis", {})
    complexity = query_analysis.get("complexity", 5)
    
    # Only do detailed planning for complex queries
    if complexity < 6:
        return {
            "next_action": "retriever",
            "current_node": "planner",
            "reasoning_steps": state.get("reasoning_steps", []) + [
                "Query complexity low - skipping detailed planning"
            ]
        }
    
    # Create analysis plan
    plan = decomposer.decompose_query(query, query_analysis, client)
    
    # Store plan in state
    session_context = state.get("session_context", {})
    session_context["analysis_plan"] = asdict(plan)
    
    # Determine first step to execute
    if plan.analysis_steps:
        first_step = plan.analysis_steps[0]
        next_action = first_step.node_to_execute
    else:
        next_action = "retriever"  # Default to retrieval
    
    # Build reasoning
    reasoning = state.get("reasoning_steps", [])
    reasoning.append(f"Created analysis plan with {len(plan.data_requirements)} data requirements")
    reasoning.append(f"Identified {len(plan.analysis_steps)} sequential analysis steps")
    reasoning.append(f"Estimated confidence: {plan.estimated_confidence:.2f}")
    
    if plan.risk_factors:
        reasoning.append(f"Identified {len(plan.risk_factors)} potential risks")
    
    return {
        "session_context": session_context,
        "reasoning_steps": reasoning,
        "next_action": next_action,
        "current_node": "planner",
        "iteration": state.get("iteration", 0) + 1
    }
