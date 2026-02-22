"""
chat.py — Interactive CLI chat interface for the RAG pipeline.
Runs a conversational loop, streaming questions through the local Mistral model
and displaying grounded answers with source document references.
"""

import sys
from chain import build_rag_chain, ask


BANNER = """
╔══════════════════════════════════════════════════╗
║         📄  RAG Document Chat  📄               ║
║    Powered by Ollama (Mistral) + ChromaDB        ║
║         Fully local — no API keys needed         ║
╚══════════════════════════════════════════════════╝

Type your question and press Enter.
Type 'exit' or 'quit' to stop.
"""


def format_sources(sources: list) -> str:
    """Format source references for display."""
    if not sources:
        return ""
    seen = set()
    lines = ["\n📎 Sources:"]
    for s in sources:
        key = (s["source"], s["page"])
        if key not in seen:
            seen.add(key)
            fname = s["source"].split("/")[-1]
            lines.append(f"  • {fname} — page {s['page']}")
    return "\n".join(lines)


def main():
    print(BANNER)

    try:
        print("Loading RAG chain (this may take a moment on first run)...")
        chain = build_rag_chain()
        print("✅ Chain ready. Start asking questions!\n")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        print("\nThinking...\n")
        result = ask(chain, question)

        print(f"Assistant: {result['answer']}")
        print(format_sources(result["sources"]))
        print()


if __name__ == "__main__":
    main()
