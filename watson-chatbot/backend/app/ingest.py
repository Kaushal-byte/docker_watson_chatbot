"""
Step 2 of the guide: Prepare and Embed Your Data.

Usage:
    python -m app.ingest --source ../sample_data

Pipeline:
    1. Extract  - load & clean text from PDF / Markdown / TXT files
    2. Chunk    - split into ~500-char chunks with 50-char overlap
    3. Embed    - handled implicitly by Chroma via the embeddings function
    4. Upsert   - persist vectors + metadata into the vector database
"""
import argparse
import logging
import os
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    TextLoader,
)

from app.config import settings
from app.vectorstore import get_vectorstore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("watson_chatbot.ingest")

LOADERS = {
    ".pdf": PyPDFLoader,
    ".md": UnstructuredMarkdownLoader,
    ".txt": TextLoader,
}


def load_documents(source_dir: str):
    """Extract Text: walk a directory and load every supported file."""
    docs = []
    for root, _, files in os.walk(source_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            loader_cls = LOADERS.get(ext)
            if not loader_cls:
                continue
            path = os.path.join(root, fname)
            try:
                loaded = loader_cls(path).load()
                for d in loaded:
                    d.metadata["source"] = fname
                docs.extend(loaded)
                logger.info("Loaded %s (%d doc segments)", fname, len(loaded))
            except Exception as exc:
                logger.warning("Failed to load %s: %s", path, exc)
    return docs


def chunk_documents(docs):
    """Chunk Data: semantic paragraphs, 500 chars with 50-char overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split %d source documents into %d chunks", len(docs), len(chunks))
    return chunks


def upsert_chunks(chunks):
    """Generate Embeddings + Upsert to Database (Chroma handles embedding call)."""
    if not chunks:
        logger.warning("No chunks to upsert. Check your source directory.")
        return
    store = get_vectorstore()
    ids = [str(uuid.uuid4()) for _ in chunks]
    store.add_documents(documents=chunks, ids=ids)
    logger.info("Upserted %d chunks into collection '%s'", len(chunks), settings.VECTOR_COLLECTION)


def run_ingestion(source_dir: str):
    docs = load_documents(source_dir)
    chunks = chunk_documents(docs)
    upsert_chunks(chunks)
    return len(docs), len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a knowledge base into the vector store.")
    parser.add_argument("--source", default=settings.KNOWLEDGE_BASE_DIR, help="Directory of PDFs/MD/TXT files")
    args = parser.parse_args()
    n_docs, n_chunks = run_ingestion(args.source)
    print(f"Done. {n_docs} source documents -> {n_chunks} chunks embedded and stored.")
