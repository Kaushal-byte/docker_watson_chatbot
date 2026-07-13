"""
Central configuration for the IBM Watson-Powered Chatbot.
All values are read from environment variables (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- watsonx.ai credentials -------------------------------------------------
    WATSONX_API_KEY: str = os.getenv("WATSONX_API_KEY", "")
    WATSONX_PROJECT_ID: str = os.getenv("WATSONX_PROJECT_ID", "")
    WATSONX_URL: str = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    WATSONX_LLM_MODEL_ID: str = os.getenv("WATSONX_LLM_MODEL_ID", "ibm/granite-3-8b-instruct")
    WATSONX_EMBED_MODEL_ID: str = os.getenv("WATSONX_EMBED_MODEL_ID", "ibm/slate-125m-english-rtrvr")

    # --- Fallback (used automatically if watsonx credentials are absent) --------
    # Lets the whole pipeline run locally/offline for development & demos.
    USE_LOCAL_FALLBACK: bool = os.getenv("USE_LOCAL_FALLBACK", "auto")  # "auto" | "true" | "false"
    LOCAL_EMBED_MODEL: str = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- Vector store -------------------------------------------------------------
    VECTOR_DB_DIR: str = os.getenv("VECTOR_DB_DIR", "./chroma_db")
    VECTOR_COLLECTION: str = os.getenv("VECTOR_COLLECTION", "enterprise_kb")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 50))
    TOP_K: int = int(os.getenv("TOP_K", 3))

    # --- Conversational memory -----------------------------------------------------
    REDIS_URL: str = os.getenv("REDIS_URL", "")  # e.g. redis://localhost:6379/0 ; blank => in-memory
    MEMORY_WINDOW: int = int(os.getenv("MEMORY_WINDOW", 4))  # turns to keep (4 => 8 messages)

    # --- Data ingestion --------------------------------------------------------------
    KNOWLEDGE_BASE_DIR: str = os.getenv("KNOWLEDGE_BASE_DIR", "../sample_data")

    # --- App --------------------------------------------------------------------------
    APP_TITLE: str = "Enterprise Assistant (Watson-Powered)"
    CORS_ORIGINS: list = os.getenv("CORS_ORIGINS", "*").split(",")

    SYSTEM_PROMPT: str = (
        "You are a secure, professional enterprise assistant.\n"
        "Use ONLY the following pieces of retrieved context to answer the user's question.\n"
        "If you do not know the answer based on the context, state clearly that you cannot "
        "find the information in the knowledge base. Do not invent facts.\n"
        "Be concise, accurate, and maintain a professional tone at all times."
    )

    def resolve_local_fallback(self) -> bool:
        """Decide whether to use local/open-source models instead of watsonx.ai."""
        if self.USE_LOCAL_FALLBACK == "true":
            return True
        if self.USE_LOCAL_FALLBACK == "false":
            return False
        # auto: fall back to local if watsonx creds are missing
        return not (self.WATSONX_API_KEY and self.WATSONX_PROJECT_ID)


settings = Settings()
