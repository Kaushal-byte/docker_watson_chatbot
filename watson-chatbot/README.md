# Enterprise Assistant — IBM Watson-Powered Chatbot (RAG)

A production-shaped Retrieval-Augmented Generation chatbot built on **IBM watsonx.ai**,
**LangChain**, **Chroma**, **FastAPI**, and **Streamlit** — following the six-step
architecture: tech stack → data ingestion → retrieval → prompting/generation →
conversational memory → frontend/deploy.

It runs two ways with **zero code changes**:
- **Cloud mode**: real watsonx.ai LLM + embeddings (Granite / Llama-3), if you supply credentials.
- **Local fallback mode**: open-source Hugging Face models (`flan-t5-base` + `all-MiniLM-L6-v2`),
  automatically used when watsonx credentials are absent — so you can develop and demo offline.

```
watson-chatbot/
├── backend/
│   ├── app/
│   │   ├── config.py         # env-driven settings
│   │   ├── llm.py            # watsonx.ai / HF LLM + embeddings provider
│   │   ├── vectorstore.py    # Chroma wrapper (swappable for Milvus/Pinecone)
│   │   ├── ingest.py         # Step 2: extract -> chunk -> embed -> upsert
│   │   ├── memory.py         # Step 5: window buffer memory (Redis or in-process)
│   │   ├── rag_pipeline.py   # Steps 3-4: retrieval + prompt + generation
│   │   └── main.py           # FastAPI endpoints
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── streamlit_app.py      # Step 6: chat UI
│   ├── requirements.txt
│   └── Dockerfile
├── sample_data/
│   └── faq.md                # sample knowledge base to test the pipeline
├── docker-compose.yml
└── README.md
```

## 1. Tech stack used

| Layer            | Choice                                                          |
|-------------------|------------------------------------------------------------------|
| Orchestration     | LangChain (LCEL runnables)                                       |
| NLP/LLM provider  | watsonx.ai (`ibm/granite-3-8b-instruct`) via `langchain-ibm`, with Hugging Face fallback |
| Vector database   | Chroma (persisted locally); Milvus/Pinecone swap-in snippets included in `vectorstore.py` |
| Backend           | FastAPI                                                           |
| Memory            | Redis-backed window buffer (last N turns); in-process fallback   |
| Frontend          | Streamlit                                                         |
| Deployment        | Docker + docker-compose (portable to IBM Cloud Code Engine / AWS ECS / Kubernetes) |

## 2. Quick start (local, no Docker)

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in WATSONX_* keys, or leave blank for local fallback

# Step 2: ingest the sample knowledge base
python -m app.ingest --source ../sample_data

# Step 3-5: start the API
uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
cd frontend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export BACKEND_URL=http://localhost:8000
streamlit run streamlit_app.py
```

Open the Streamlit URL (usually `http://localhost:8501`), then ask e.g.
*"How do I reset my account password?"*

## 3. Quick start (Docker Compose — recommended)

```bash
cp backend/.env.example backend/.env   # fill in watsonx.ai creds, or leave blank for fallback
docker compose up --build
```

- Backend API → `http://localhost:8000` (docs at `/docs`)
- Frontend UI → `http://localhost:8501`
- Redis (memory cache) → `localhost:6379`

Then either call `POST /ingest` from the API docs, or click **"(Re)ingest sample data"**
in the Streamlit sidebar, to populate the vector store before chatting.

## 4. Using real watsonx.ai models

1. Create a watsonx.ai project in IBM Cloud and generate an API key.
2. Fill in `backend/.env`:
   ```
   WATSONX_API_KEY=your-key
   WATSONX_PROJECT_ID=your-project-id
   WATSONX_URL=https://us-south.ml.cloud.ibm.com
   WATSONX_LLM_MODEL_ID=ibm/granite-3-8b-instruct
   USE_LOCAL_FALLBACK=false
   ```
3. Restart the backend. All generation and embeddings now route through watsonx.ai.

## 5. How each guide step maps to code

| Step | Where |
|------|-------|
| 1. Tech stack | `requirements.txt` files, `docker-compose.yml` |
| 2. Prepare & embed data | `backend/app/ingest.py` |
| 3. Retrieval pipeline | `rag_pipeline.retrieve_context()` |
| 4. Prompt + generation | `rag_pipeline.PROMPT_TEMPLATE`, `answer_question()` |
| 5. Conversational memory | `backend/app/memory.py` (Redis window buffer) |
| 6. Frontend + deploy | `frontend/streamlit_app.py`, Dockerfiles, `docker-compose.yml` |

## 6. API reference

- `POST /chat` — `{"message": "...", "session_id": "optional"}` → grounded answer + sources
- `POST /chat/reset?session_id=...` — clear a session's memory
- `GET /chat/history?session_id=...` — view stored turns
- `POST /ingest` — `{"source_dir": "optional path"}` — re-run Step 2 ingestion
- `GET /health` — liveness check

## 7. Deploying to the cloud

The images in `docker-compose.yml` are cloud-portable as-is:

- **IBM Cloud Code Engine**: `ibmcloud ce application create --image <backend-image> ...` for each service; use IBM Cloud Databases for Redis instead of the local container.
- **AWS ECS / Fargate**: push images to ECR, define a task with the three containers (or split Redis to ElastiCache), expose the frontend via an ALB.
- **Kubernetes**: convert `docker-compose.yml` with `kompose convert`, or write Deployment/Service manifests for `backend`, `frontend`, and `redis` (or use a managed Redis).

In all cases, mount a persistent volume (or swap Chroma for a managed vector DB
like Milvus/Pinecone) so embeddings survive container restarts.

## 8. Notes on the "hallucination-free" guarantee

The system prompt strictly instructs the model to answer **only** from retrieved
context and to say so explicitly when the answer isn't found — this is enforced
in `config.SYSTEM_PROMPT` and is not user-overridable through the chat endpoint.
This mirrors watsonx Discovery/Assistant's grounded, rule-constrained answering
behavior instead of open-ended generation.
