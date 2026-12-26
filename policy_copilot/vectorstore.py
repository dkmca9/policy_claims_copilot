from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from policy_copilot.config import (
    OPENAI_EMBEDDING_MODEL, PINECONE_INDEX_NAME, required_env
)

def get_embeddings():
    required_env("OPENAI_API_KEY")
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)

def get_vectorstore(policy_id: str):
    """Return a Pinecone vector store scoped to one policy namespace."""
    api_key = required_env("PINECONE_API_KEY")
    pinecone = Pinecone(api_key=api_key)
    index_description = pinecone.describe_index(PINECONE_INDEX_NAME)
    if getattr(index_description, "dimension", None) != 1536:
        raise ValueError(
            "The configured Pinecone index must use dimension 1536 "
            "for text-embedding-3-small."
        )
    if getattr(index_description, "vector_type", "dense") != "dense":
        raise ValueError(
            "The configured Pinecone index must use the dense vector type."
        )
    if getattr(index_description, "embed", None) is not None:
        raise ValueError(
            "The configured Pinecone index uses a document schema. "
            "Recreate it as a dense vector index with dimension 1536 "
            "and cosine metric before indexing documents."
        )
    return PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=get_embeddings(),
        namespace=policy_id,
    )

def index_documents(documents, policy_id: str):
    if not documents:
        raise ValueError("No readable text was found in this PDF.")
    store = get_vectorstore(policy_id)
    store.add_documents(documents)
    return len(documents)
