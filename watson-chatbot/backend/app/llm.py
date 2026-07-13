"""
NLP / LLM provider layer.

Primary path : IBM watsonx.ai (Granite / Llama-3 family) via `langchain_ibm`.
Fallback path: open-source Hugging Face models, so the whole stack still runs
               end-to-end without cloud credentials (useful for local dev/demo).
"""
import logging
from app.config import settings

logger = logging.getLogger("watson_chatbot.llm")


def get_llm():
    """Return a LangChain-compatible chat/completion model."""
    if not settings.resolve_local_fallback():
        try:
            from langchain_ibm import WatsonxLLM

            logger.info("Using watsonx.ai model: %s", settings.WATSONX_LLM_MODEL_ID)
            return WatsonxLLM(
                model_id=settings.WATSONX_LLM_MODEL_ID,
                url=settings.WATSONX_URL,
                apikey=settings.WATSONX_API_KEY,
                project_id=settings.WATSONX_PROJECT_ID,
                params={
                    "decoding_method": "greedy",
                    "max_new_tokens": 500,
                    "temperature": 0.2,
                    "repetition_penalty": 1.1,
                },
            )
        except Exception as exc:  # pragma: no cover - network/credential errors
            logger.warning("watsonx.ai LLM init failed (%s); falling back to local model.", exc)

    # ---- Local / open-source fallback (Hugging Face) ----------------------------
    from langchain_huggingface import HuggingFacePipeline
    from transformers import pipeline

    logger.info("Using local Hugging Face fallback LLM (google/flan-t5-base).")
    hf_pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=400,
    )
    return HuggingFacePipeline(pipeline=hf_pipe)


def get_embeddings():
    """Return a LangChain-compatible embeddings model."""
    if not settings.resolve_local_fallback():
        try:
            from langchain_ibm import WatsonxEmbeddings

            logger.info("Using watsonx.ai embeddings: %s", settings.WATSONX_EMBED_MODEL_ID)
            return WatsonxEmbeddings(
                model_id=settings.WATSONX_EMBED_MODEL_ID,
                url=settings.WATSONX_URL,
                apikey=settings.WATSONX_API_KEY,
                project_id=settings.WATSONX_PROJECT_ID,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("watsonx.ai embeddings init failed (%s); falling back to local model.", exc)

    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Using local sentence-transformers embeddings: %s", settings.LOCAL_EMBED_MODEL)
    return HuggingFaceEmbeddings(model_name=settings.LOCAL_EMBED_MODEL)
