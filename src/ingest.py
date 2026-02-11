"""
ingest.py — Document ingestion pipeline
Loads PDFs from the docs/ directory, splits them into chunks,
and stores embeddings in a local ChromaDB vector store.
"""

import os
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DOCS_DIR = Path(__file__).parent.parent / "docs"
VECTORSTORE_DIR = Path(__file__).parent.parent / "vectorstore"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def load_documents(docs_dir: Path) -> list:
    """Load all PDFs from the docs directory."""
    docs = []
    pdf_files = list(docs_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{docs_dir}'.\n"
            "Drop your PDFs into the docs/ folder and re-run."
        )

    print(f"Found {len(pdf_files)} PDF(s) in '{docs_dir}':")
    for pdf in pdf_files:
        print(f"  → {pdf.name}")
        loader = PyMuPDFLoader(str(pdf))
        docs.extend(loader.load())

    print(f"\nLoaded {len(docs)} pages total.")
    return docs


def split_documents(docs: list) -> list:
    """Split documents into semantic chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def build_vectorstore(chunks: list) -> Chroma:
    """Generate embeddings and persist to ChromaDB."""
    print(f"\nLoading embedding model: '{EMBED_MODEL}'...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Building ChromaDB vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )
    vectorstore.persist()
    print(f"Vector store saved to '{VECTORSTORE_DIR}'.")
    return vectorstore


def main():
    print("=== RAG Ingestion Pipeline ===\n")
    docs = load_documents(DOCS_DIR)
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("\n✅ Ingestion complete. Run 'python src/chat.py' to start chatting.")


if __name__ == "__main__":
    main()
