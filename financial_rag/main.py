"""
Financial RAG Agent - Main Entry Point

An intelligent agentic RAG system for analyzing 10-K reports
with CFA-level analysis, adaptive sourcing, and human-in-the-loop learning.
"""
import sys
import argparse
from typing import Optional, Generator, Dict, Any

from .config import config, validate_config
from .graph.builder import build_graph, build_simple_graph, build_web_enabled_graph, visualize_graph
from .graph.state import create_initial_state
from .utils.memory import memory, get_context


def run_query(
    query: str,
    thread_id: str = "default",
    mode: str = "full",
    verbose: bool = False
) -> Generator[Dict[str, Any], None, None]:
    """
    Run a financial analysis query through the RAG agent.
    
    Args:
        query: The user's question about financial data
        thread_id: Unique identifier for conversation threading
        mode: Graph mode - 'full', 'simple', or 'auto'
        verbose: Whether to print detailed progress
        
    Yields:
        State updates from each node execution
    """
    # Build the appropriate graph
    if mode == "simple":
        app = build_simple_graph()
    elif mode == "auto":
        app = build_web_enabled_graph()
    else:
        app = build_graph(with_memory=True)
    
    # Get user context from memory
    context = get_context(query, thread_id)
    learned_prefs = context.get("preferences", {})
    
    # Retrieve conversation history from memory
    conversation_history = memory.get_conversation_history(thread_id, limit=20)
    
    # Create initial state
    initial_state = create_initial_state(
        query=query,
        thread_id=thread_id,
        learned_prefs=learned_prefs,
        conversation_history=conversation_history
    )
    
    # Configuration for the run
    run_config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    
    # Stream through the graph
    if verbose:
        print(f"\n{'='*60}")
        print(f"🔍 Starting Financial Analysis")
        print(f"📋 Query: {query}")
        print(f"🧵 Thread: {thread_id}")
        
        # Show memory context
        if conversation_history:
            print(f"💬 Retrieved {len(conversation_history)} messages from conversation history")
        if context.get("similar_queries"):
            print(f"📚 Found {len(context['similar_queries'])} similar past queries")
        if context.get("recent_feedback"):
            print(f"💬 Found {len(context['recent_feedback'])} recent feedback entries")
        if learned_prefs:
            print(f"⚙️  Using learned preferences: {learned_prefs}")
        
        print(f"{'='*60}\n")
    
    for output in app.stream(initial_state, run_config):
        if verbose:
            # Print progress
            for node_name, node_output in output.items():
                current_node = node_output.get("current_node", node_name)
                print(f"✅ Completed: {current_node}")
                
                if node_output.get("reasoning_steps"):
                    for step in node_output["reasoning_steps"][-3:]:
                        print(f"   → {step}")
                
                if node_output.get("errors"):
                    for error in node_output["errors"]:
                        print(f"   ⚠️ Error: {error}")
        
        yield output
    
    if verbose:
        print(f"\n{'='*60}")
        print("✨ Analysis Complete")
        print(f"{'='*60}\n")


def analyze(query: str, thread_id: str = "default") -> str:
    """
    Simplified interface for running a query and getting the final analysis.
    
    Args:
        query: The user's question
        thread_id: Thread identifier for memory
        
    Returns:
        The final analysis text
    """
    final_analysis = ""
    
    for output in run_query(query, thread_id, mode="full", verbose=False):
        for node_name, node_output in output.items():
            if node_output.get("final_analysis"):
                final_analysis = node_output["final_analysis"]
    
    return final_analysis


def interactive_session(thread_id: str = "interactive"):
    """
    Run an interactive analysis session.
    
    Allows users to ask multiple questions in a conversation.
    """
    print("\n" + "="*60)
    print("💼 Financial RAG Agent - Interactive Mode")
    print("="*60)
    print("Ask questions about 10-K reports and financial data.")
    print("Type 'quit' to exit, 'clear' to reset memory.\n")
    
    while True:
        try:
            query = input("📊 Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break
            
            if query.lower() == "clear":
                memory.clear_thread_memory(thread_id)
                print("🧹 Memory cleared.\n")
                continue
            
            if query.lower() == "help":
                print_help()
                continue
            
            # Run the analysis
            print("\n🔄 Analyzing...\n")
            
            for output in run_query(query, thread_id, mode="full", verbose=True):
                for node_name, node_output in output.items():
                    # Check for human_loop output
                    if node_name == "human_loop":
                        # The human_loop node handles its own I/O
                        pass
                    
                    # Display final analysis
                    if node_output.get("final_analysis") and node_name == "synthesizer":
                        print("\n" + "="*60)
                        print("📈 ANALYSIS RESULT")
                        print("="*60)
                        print(node_output["final_analysis"])
                        print("="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            if config.debug:
                import traceback
                traceback.print_exc()


def print_help():
    """Print help information."""
    print("""
📖 Financial RAG Agent Help
---------------------------
This agent analyzes 10-K reports and financial data using:
• Qdrant vector database for semantic search
• OpenAI GPT-4 for CFA-level analysis
• Web search fallback for missing data
• Human-in-the-loop for quality control

Example queries:
• "What was Apple's revenue in 2023?"
• "Compare Microsoft and Google profit margins for 2022-2023"
• "Analyze Tesla's risk factors from the latest 10-K"
• "How did Amazon's operating expenses trend over the last 3 years?"

Commands:
• quit/exit - End the session
• clear - Reset conversation memory
• help - Show this message
""")


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Financial RAG Agent - Intelligent 10-K Report Analysis"
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Financial analysis query"
    )
    
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    
    parser.add_argument(
        "-t", "--thread",
        default="default",
        help="Thread ID for conversation memory"
    )
    
    parser.add_argument(
        "-m", "--mode",
        choices=["full", "simple", "auto"],
        default="full",
        help="Graph mode: full (with human loop), simple (no loop), auto (web fallback)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Print the graph visualization"
    )
    
    args = parser.parse_args()
    
    # Validate configuration
    if not validate_config():
        print("❌ Configuration validation failed. Please check your API keys.")
        sys.exit(1)
    
    # Handle visualize
    if args.visualize:
        app = build_graph()
        print("\n📊 Graph Visualization (Mermaid):\n")
        print(visualize_graph(app))
        return
    
    # Handle interactive mode
    if args.interactive:
        interactive_session(args.thread)
        return
    
    # Handle single query
    if args.query:
        for output in run_query(
            args.query,
            thread_id=args.thread,
            mode=args.mode,
            verbose=args.verbose
        ):
            for node_name, node_output in output.items():
                if node_output.get("final_analysis") and node_name == "synthesizer":
                    print("\n" + node_output["final_analysis"])
    else:
        # No query provided, show help
        parser.print_help()
        print("\n💡 Tip: Use -i for interactive mode or provide a query.")


if __name__ == "__main__":
    main()
