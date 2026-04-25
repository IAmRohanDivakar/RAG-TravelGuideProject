"""
main.py - Interactive Travel Planning Assistant CLI

Usage:
1. Put travel guide PDF files inside `data/`
2. Run `python ingestion.py`
3. Run `python main.py`

STUDENT: Rohan Sawant
USE CASE: Travel Planning Assistant
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from ingestion import CHROMA_DB_DIR
from rag_agent import query_rag


load_dotenv()


def print_banner() -> None:
    """Display a welcome banner for the Travel Planning Assistant."""
    print("=" * 60)
    print("  Travel Planning Assistant - RAG AI Agent")
    print("  Powered by LangGraph + ChromaDB + OpenAI")
    print("=" * 60)
    print()
    print("Ask me anything about destinations, itineraries,")
    print("travel tips, safety, or budgeting!")


def vector_database_exists() -> bool:
    """Check whether ingestion has already created the Chroma database."""
    return os.path.exists(CHROMA_DB_DIR)


def print_setup_instructions() -> None:
    """Tell the user how to prepare the project if ingestion has not been run."""
    print("No travel knowledge base found.")
    print()
    print("Run these steps first:")
    print("1. Put travel guide PDF files inside the 'data/' folder")
    print("   (e.g. destination guides, tourism brochures, itinerary PDFs)")
    print("2. Run: python ingestion.py")
    print("3. Then run: python main.py")


def run_chat_loop() -> None:
    """Start the interactive travel question-answering loop."""
    print()
    print("Ask a travel question based on your uploaded documents.")
    print("Examples:")
    print("  - What are the best places to visit in Rajasthan?")
    print("  - How much budget do I need for a 7-day trip to Goa?")
    print("  - What travel tips should I know before visiting Kerala?")
    print()
    print("Type 'quit' to exit.")
    print()

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print("Safe travels! Goodbye!")
            return

        print()
        print("Searching travel documents...")
        answer = query_rag(question)
        print()
        print(f"Travel Assistant: {answer}")
        print()
        print("-" * 60)


def main() -> None:
    """Run the Travel Planning Assistant CLI application."""
    print_banner()
    print()

    if not vector_database_exists():
        print_setup_instructions()
        return

    print(f"Travel knowledge base loaded from '{CHROMA_DB_DIR}/'.")
    run_chat_loop()


if __name__ == "__main__":
    main()
