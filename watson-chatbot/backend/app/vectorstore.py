"""
Vector database layer (Chroma by default).

Swappable: replace `Chroma` with `Milvus` or `Pinecone` LangChain integrations
without touching any other module, since the rest of the app only calls
`get_vectorstore()` / `.as_retriever()`.
"""
import logging
from langchain_chroma import Chroma
from app.config import settings
from app.llm import get_embeddings

logger = logging.getLogger("watson_chatbot.vectorstore")

_vectorstore = None


def get_vectorstore() -> Chroma:
    """Singleton accessor for the Chroma vector store."""
    global _vectorstore
    if _vectorstore is None:
        embeddings = get_embeddings()
        _vectorstore = Chroma(
            collection_name=settings.VECTOR_COLLECTION,
            embedding_function=embeddings,
            persist_directory=settings.VECTOR_DB_DIR,
        )
        logger.info("Chroma vector store ready at %s", settings.VECTOR_DB_DIR)
    return _vectorstore


def get_retriever(k: int = None):
    return get_vectorstore().as_retriever(search_kwargs={"k": k or settings.TOP_K})


# --- Milvus / Pinecone reference snippets (uncomment + install deps to switch) ---
#
# def get_vectorstore_milvus():
#     from langchain_milvus import Milvus
#     return Milvus(
#         embedding_function=get_embeddings(),
#         collection_name=settings.VECTOR_COLLECTION,
#         connection_args={"uri": os.getenv("MILVUS_URI", "http://localhost:19530")},
#     )
#
# def get_vectorstore_pinecone():
#     from langchain_pinecone import PineconeVectorStore
#     return PineconeVectorStore(
#         index_name=settings.VECTOR_COLLECTION,
#         embedding=get_embeddings(),
#         pinecone_api_key=os.getenv("PINECONE_API_KEY"),
#     )
