"""
vectorstore.py — Vector store loader
Loads the persisted ChromaDB instance and returns a retriever.
"""

from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

VECTORSTORE_DIR = Path(__file__).parent.parent / "vectorstore"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_vectorstore() -> Chroma:
    """Load the persisted ChromaDB vector store."""
    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            "Vector store not found. Run 'python src/ingest.py' first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=embeddings,
    )
    return vectorstore


def get_retriever(k: int = 5):
    """
    Returns a retriever that fetches the top-k most relevant chunks
    for any given query.
    """
    vectorstore = load_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
