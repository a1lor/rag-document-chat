"""
chain.py — RAG Q&A chain using a local Ollama LLM
Constructs a LangChain RetrievalQA chain backed by a local Mistral model.
No API keys required — all computation runs locally via Ollama.
"""

from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from vectorstore import get_retriever

OLLAMA_MODEL = "mistral"

PROMPT_TEMPLATE = """You are an intelligent assistant that answers questions 
strictly based on the provided document context. 

If the context does not contain enough information to answer the question, 
say: "I could not find a clear answer in the provided documents."

Do not make up information. Be concise and precise.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain() -> RetrievalQA:
    """
    Builds a RetrievalQA chain using:
    - Local Mistral model via Ollama (zero cost, fully private)
    - ChromaDB retriever for document lookup
    - Custom prompt for grounded, accurate answers
    """
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1)

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    retriever = get_retriever(k=5)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )

    return chain


def ask(chain: RetrievalQA, question: str) -> dict:
    """Run a question through the RAG chain and return answer + sources."""
    result = chain({"query": question})
    return {
        "answer": result["result"],
        "sources": [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
            }
            for doc in result.get("source_documents", [])
        ],
    }
