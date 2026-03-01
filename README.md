# RAG Document Chat

> A fully local, zero-cost Retrieval-Augmented Generation (RAG) pipeline for conversational Q&amp;A over private PDF document collections. Powered by **Ollama (Mistral)**, **ChromaDB**, and **sentence-transformers** — no API keys, no cloud, no data leakage.

## Architecture

```
                  ┌─────────────┐
  PDF Files  ───► │  ingest.py  │ ── chunk + embed ──►  ChromaDB
  (local only)    └─────────────┘                      (vectorstore/)
                                                              │
  User Query ──► chat.py ──► chain.py ──► retriever ─────────┘
                                │                    top-k chunks
                                ▼
                         Ollama (Mistral)
                         [runs 100% locally]
                                │
                                ▼
                    Grounded Answer + Source Citations
```

## Features

- **100% Private** — documents never leave your machine
- **Zero Cost** — no OpenAI, Anthropic, or any paid API required
- **Semantic Search** — `all-MiniLM-L6-v2` embeddings via `sentence-transformers`
- **Source Citations** — every answer references the source document and page number
- **Any PDF** — works with research papers, reports, lecture notes, or books
- **Persistent Store** — ChromaDB persists embeddings across sessions (no re-ingestion needed)

## Tech Stack

| Component | Library | Cost |
|---|---|---|
| **LLM** | Ollama + Mistral 7B | Free (local) |
| **Embeddings** | sentence-transformers `all-MiniLM-L6-v2` | Free (local) |
| **Vector Store** | ChromaDB | Free (local) |
| **PDF Parsing** | PyMuPDF | Free (open source) |
| **Orchestration** | LangChain | Free (open source) |

## Setup

### 1. Install Ollama and pull Mistral

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
```

### 2. Clone and install dependencies

```bash
git clone https://github.com/a1lor/rag-document-chat.git
cd rag-document-chat

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add your documents

Drop your PDF files into the `docs/` folder:

```bash
cp your_report.pdf docs/
```

> **Privacy note:** The `docs/` folder is listed in `.gitignore` and will never be committed to version control. Your documents stay private.

### 4. Ingest your documents

```bash
python src/ingest.py
```

This will:
1. Load all PDFs from `docs/`
2. Split them into semantic chunks (512 tokens, 64 overlap)
3. Generate embeddings locally using `sentence-transformers`
4. Persist everything to a local `vectorstore/` folder

### 5. Start chatting

```bash
python src/chat.py
```

```
╔══════════════════════════════════════════════════╗
║         📄  RAG Document Chat  📄               ║
║    Powered by Ollama (Mistral) + ChromaDB        ║
║         Fully local — no API keys needed         ║
╚══════════════════════════════════════════════════╝

You: What are the main conclusions of the report?

Thinking...
