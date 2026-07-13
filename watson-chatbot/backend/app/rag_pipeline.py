"""
Steps 3 + 4: Retrieval Pipeline and Prompt Construction / Generation.

This is the orchestration core (the "LangChain" piece of the stack):
query -> retrieve top-k chunks -> build strict RAG prompt (with history) -> LLM -> answer
"""
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from app.config import settings
from app.vectorstore import get_retriever
from app.llm import get_llm
from app import memory

logger = logging.getLogger("watson_chatbot.rag_pipeline")

PROMPT_TEMPLATE = """{system_prompt}

Conversation history (for follow-up questions):
{chat_history}

Retrieved Context:
{context}

User Question: {question}
Answer:"""

_prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
_llm = None


def _get_llm_cached():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


def _format_docs(docs) -> str:
    if not docs:
        return "(no relevant documents found in the knowledge base)"
    return "\n\n".join(f"[Chunk {i+1} | source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
                        for i, d in enumerate(docs))


def retrieve_context(question: str, k: int = None):
    retriever = get_retriever(k=k)
    docs = retriever.invoke(question)
    logger.info("Retrieved %d chunks for query: %s", len(docs), question[:80])
    return docs


def answer_question(question: str, session_id: str = "default") -> dict:
    """
    Full RAG turn:
      1. embed query + similarity search (top-k)
      2. build prompt with system instructions + history + context
      3. call the LLM
      4. persist the turn to conversational memory
    """
    docs = retrieve_context(question)
    context_text = _format_docs(docs)
    chat_history = memory.format_history_for_prompt(session_id)

    chain = _prompt | RunnableLambda(lambda p: _get_llm_cached().invoke(p)) | StrOutputParser()

    raw_answer = chain.invoke(
        {
            "system_prompt": settings.SYSTEM_PROMPT,
            "chat_history": chat_history,
            "context": context_text,
            "question": question,
        }
    )
    answer = raw_answer.strip()

    memory.append_turn(session_id, question, answer)

    return {
        "answer": answer,
        "sources": sorted({d.metadata.get("source", "unknown") for d in docs}),
        "chunks_used": len(docs),
    }
