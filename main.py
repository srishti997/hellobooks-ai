"""
main.py
Entry point for the Hellobooks AI accounting assistant.
Runs an interactive CLI Q&A loop using the RAG pipeline.
"""

import os
import sys
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.prompt import Prompt
from rich.table import Table
from rich import box

from src.knowledge_base import load_markdown_files
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine

load_dotenv()

console = Console()

BANNER = """
██╗  ██╗███████╗██╗     ██╗      ██████╗ ██████╗  ██████╗ ██╗  ██╗███████╗
██║  ██║██╔════╝██║     ██║     ██╔═══██╗██╔══██╗██╔═══██╗██║ ██╔╝██╔════╝
███████║█████╗  ██║     ██║     ██║   ██║██████╔╝██║   ██║█████╔╝ ███████╗
██╔══██║██╔══╝  ██║     ██║     ██║   ██║██╔══██╗██║   ██║██╔═██╗ ╚════██║
██║  ██║███████╗███████╗███████╗╚██████╔╝██████╔╝╚██████╔╝██║  ██╗███████║
╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝ ╚═════╝ ╚═════╝  ╚═════╝ ╚═╝  ╚═╝╚══════╝
                         AI-Powered Bookkeeping Assistant
"""

SAMPLE_QUESTIONS = [
    "What is the difference between accounts payable and accounts receivable?",
    "How do I calculate gross profit margin?",
    "What is a cash flow statement and why does it matter?",
    "Explain the double-entry bookkeeping system.",
    "What are the three sections of a cash flow statement?",
    "What is Days Sales Outstanding (DSO)?",
    "How is net profit calculated on a P&L statement?",
    "What is the accounting equation?",
]


def print_banner():
    console.print(Text(BANNER, style="bold cyan"))
    console.print(
        Panel(
            "Ask any accounting or bookkeeping question. Type [bold]'quit'[/bold] to exit, "
            "[bold]'examples'[/bold] for sample questions, or [bold]'sources'[/bold] to see retrieved chunks.",
            style="dim",
            border_style="cyan",
        )
    )


def display_result(result: dict, show_sources: bool = False):
    """Render the RAG result to the console."""
    console.print()
    console.print(Panel(
        result["answer"],
        title="[bold green]📚 Hellobooks AI Answer[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    # Always show which documents were referenced
    source_files = result.get("sources", [])
    if source_files:
        source_text = "  •  ".join(source_files)
        console.print(f"[dim]📁 Sources: {source_text}[/dim]")

    # Optionally show full chunk details
    if show_sources and result.get("retrieved_chunks"):
        console.print()
        table = Table(
            title="Retrieved Chunks",
            box=box.ROUNDED,
            style="dim",
            header_style="bold magenta",
        )
        table.add_column("Rank", style="bold", width=6)
        table.add_column("Title", style="cyan")
        table.add_column("Score", justify="right", width=8)
        table.add_column("Preview")

        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            table.add_row(
                f"#{i}",
                chunk["title"],
                f"{chunk['score']:.3f}",
                chunk["preview"][:120] + "..." if len(chunk["preview"]) > 120 else chunk["preview"],
            )
        console.print(table)


def show_examples():
    console.print()
    console.print(Rule("[bold yellow]Sample Questions[/bold yellow]", style="yellow"))
    for i, q in enumerate(SAMPLE_QUESTIONS, 1):
        console.print(f"  [yellow]{i}.[/yellow] {q}")
    console.print()


def initialize_rag() -> RAGEngine:
    """Initialize the vector store and RAG engine."""
    with console.status("[bold cyan]Initializing Hellobooks AI...[/bold cyan]", spinner="dots"):
        vector_store = VectorStore()

        # Try to use cached index; rebuild if not available
        if not vector_store.load_cache():
            console.print("[yellow]Building FAISS index from knowledge base...[/yellow]")
            documents = load_markdown_files("knowledge_base")
            vector_store.build_index(documents)
        else:
            console.print("[green]✅ Using cached FAISS index.[/green]")

        rag = RAGEngine(vector_store)

    console.print("[bold green]✅ Hellobooks AI is ready![/bold green]")
    return rag


def main():
    print_banner()

    # Check API key early
    if not os.environ.get("ANTHROPIC_API_KEY"):
        console.print(
            Panel(
                "[red]❌ ANTHROPIC_API_KEY is not set.[/red]\n\n"
                "Please set it in your environment:\n"
                "  [cyan]export ANTHROPIC_API_KEY=your_key_here[/cyan]\n\n"
                "Or create a [bold].env[/bold] file with:\n"
                "  [cyan]ANTHROPIC_API_KEY=your_key_here[/cyan]",
                title="Configuration Error",
                border_style="red",
            )
        )
        sys.exit(1)

    rag = initialize_rag()
    show_sources = False

    console.print()
    console.print("[dim]Tip: Type 'examples' to see sample questions, 'sources' to toggle chunk visibility.[/dim]")
    console.print()

    while True:
        try:
            console.print(Rule(style="dim"))
            question = Prompt.ask("[bold cyan]You[/bold cyan]").strip()

            if not question:
                continue

            if question.lower() in ("quit", "exit", "q"):
                console.print("[bold cyan]Goodbye! Happy bookkeeping! 📒[/bold cyan]")
                break

            if question.lower() == "examples":
                show_examples()
                continue

            if question.lower() == "sources":
                show_sources = not show_sources
                status = "ON" if show_sources else "OFF"
                console.print(f"[yellow]Source chunk display: {status}[/yellow]")
                continue

            # Run the RAG pipeline
            with console.status("[bold green]Thinking...[/bold green]", spinner="dots"):
                result = rag.answer(question)

            display_result(result, show_sources=show_sources)

        except KeyboardInterrupt:
            console.print("\n[bold cyan]Goodbye! Happy bookkeeping! 📒[/bold cyan]")
            break
        except Exception as e:
            console.print(f"[red]❌ Error: {e}[/red]")


if __name__ == "__main__":
    main()
