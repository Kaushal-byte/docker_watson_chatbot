"""
Step 6 (frontend half): Clean web UI for the Watson-powered enterprise chatbot.

Run locally:
    streamlit run streamlit_app.py
"""
import os
import uuid

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise Assistant", page_icon="🤖", layout="centered")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("🤖 Enterprise Assistant")
    st.caption("IBM Watson-powered RAG chatbot")
    st.divider()
    st.text_input("Backend URL", value=BACKEND_URL, key="backend_url_display", disabled=True)
    st.caption(f"Session: `{st.session_state.session_id[:8]}`")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        try:
            requests.post(f"{BACKEND_URL}/chat/reset", params={"session_id": st.session_state.session_id})
        except requests.RequestException:
            pass
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Knowledge base")
    if st.button("🔄 (Re)ingest sample data", use_container_width=True):
        with st.spinner("Extracting, chunking, embedding, and upserting documents..."):
            try:
                resp = requests.post(f"{BACKEND_URL}/ingest", json={})
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Ingested {data['documents']} docs → {data['chunks']} chunks.")
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

st.title("Ask the Enterprise Assistant")
st.caption("Answers are grounded strictly in your ingested knowledge base — no hallucinated context.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("📎 Sources: " + ", ".join(msg["sources"]))

if prompt := st.chat_input("How do I reset my account password?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")
        try:
            resp = requests.post(
                f"{BACKEND_URL}/chat",
                json={"message": prompt, "session_id": st.session_state.session_id},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            answer = data["answer"]
            sources = data.get("sources", [])
            placeholder.markdown(answer)
            if sources:
                st.caption("📎 Sources: " + ", ".join(sources))
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except requests.RequestException as exc:
            error_msg = f"⚠️ Could not reach backend: {exc}"
            placeholder.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
