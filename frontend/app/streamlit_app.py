import streamlit as st
import requests
import os
import json

API_URL = os.environ.get("API_URL", "http://api:8000")

st.set_page_config(
    page_title="Document Q&A",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- SIDEBAR --------------------
st.sidebar.title("📄 Document Q&A")

st.sidebar.markdown("Upload a document to start asking questions.")

uploaded = st.sidebar.file_uploader(
    "Upload PDF / DOCX / TXT",
    type=["pdf", "docx", "txt"]
)

if uploaded:
    files = {"file": (uploaded.name, uploaded.getvalue())}
    resp = requests.post(f"{API_URL}/upload", files=files)
    if resp.status_code == 200:
        data = resp.json()
        st.sidebar.success(f"Uploaded: {uploaded.name}")
        st.sidebar.code(f"Document ID:\n{data['document_id']}")
    else:
        st.sidebar.error("Upload failed")

st.sidebar.divider()

st.sidebar.subheader("🧠 Session")
session_id_input = st.sidebar.text_input(
    "Session ID (leave blank for new)"
)

# -------------------- MAIN CONTENT --------------------
st.title("📘 Document Q&A")
st.caption("Gemini batched prototype (Mock mode supported)")

st.divider()

# -------------------- ASK QUESTION --------------------
st.subheader("Ask a question")

question = st.text_area(
    "Enter your question",
    placeholder="e.g. Summarize the document",
    height=100
)

ask_clicked = st.button("Ask", type="primary")

if ask_clicked and question.strip():
    payload = {
        "question": question,
        "session_id": session_id_input or None,
        "document_ids": []  # backend auto-selects all
    }

    with st.spinner("Thinking..."):
        resp = requests.post(f"{API_URL}/ask", json=payload)

    if resp.status_code != 200:
        st.error("Failed to get answer")
    else:
        result = resp.json()

        # -------------------- ANSWER --------------------
        st.divider()
        st.subheader("Answer")

        answer_text = result.get("answer", "")
        st.markdown(
            f"""
            <div style="
                background-color:#1e1e1e;
                padding:16px;
                border-radius:8px;
                line-height:1.6;
                font-size:16px;
            ">
            {answer_text}
            </div>
            """,
            unsafe_allow_html=True
        )

        # -------------------- METADATA --------------------
        col1, col2 = st.columns(2)
        col1.metric("Chunks used", len(result.get("source_chunks", [])))
        col2.metric("Tokens used", result.get("tokens_used", 0))

        # -------------------- SOURCE CHUNKS --------------------
        st.subheader("Source Chunks")

        source_chunks = result.get("source_chunks", [])
        if not source_chunks:
            st.info("No source chunks returned.")
        else:
            for i, sc in enumerate(source_chunks, start=1):
                with st.expander(f"Chunk {i}"):
                    st.code(
                        f"Document ID: {sc['document_id']}\nChunk ID: {sc['chunk_id']}",
                        language="text"
                    )

        # -------------------- SESSION --------------------
        session_id = result.get("session_id")
        if session_id:
            st.divider()
            st.subheader("Session")
            st.code(session_id)

# -------------------- SESSION EXPORT --------------------
st.divider()
st.subheader("Session History / Export")

session_to_view = st.text_input(
    "Session ID to load / export",
    value=session_id_input or ""
)

colA, colB = st.columns(2)

with colA:
    if st.button("Load session"):
        r = requests.get(f"{API_URL}/session/{session_to_view}")
        if r.status_code == 200:
            st.json(r.json())
        else:
            st.error("Session not found")

with colB:
    if st.button("Export session as PDF"):
        r = requests.get(f"{API_URL}/session/{session_to_view}/export")
        if r.status_code == 200:
            st.download_button(
                "Download PDF",
                r.content,
                file_name=f"session_{session_to_view}.pdf",
                mime="application/pdf"
            )
        else:
            st.error("Export failed")
