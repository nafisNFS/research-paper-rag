import streamlit as st
from pathlib import Path
from typing import List
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import ollama


# =====================
# CONFIG
# =====================
EMBEDDING_MODEL = "nomic-embed-text"
MODEL_NAME = "qwen3.5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

INDEX_DIR = Path("rag_index")
PDF_DIR = Path("pdfs")   # ✅ store uploaded PDFs here


# =====================
# INIT FOLDERS
# =====================
INDEX_DIR.mkdir(exist_ok=True)
PDF_DIR.mkdir(exist_ok=True)


# =====================
# SAVE UPLOADED PDFs
# =====================
def save_uploaded_pdfs(uploaded_files):
    paths = []
    for file in uploaded_files:
        save_path = PDF_DIR / file.name
        with open(save_path, "wb") as f:
            f.write(file.read())
        paths.append(save_path)
    return paths


# =====================
# LOAD PDFS
# =====================
def find_pdfs():
    return sorted(PDF_DIR.glob("*.pdf"))


def load_documents(pdf_paths: List[Path]):
    docs = []
    for p in pdf_paths:
        loader = PyPDFLoader(str(p))
        docs.extend(loader.load())
    return docs


# =====================
# BUILD INDEX
# =====================
def build_index():
    pdf_paths = find_pdfs()

    if not pdf_paths:
        st.error("No PDFs found in pdfs/")
        return None

    docs = load_documents(pdf_paths)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    index = FAISS.from_documents(chunks, embeddings)

    index.save_local(str(INDEX_DIR))

    return index


# =====================
# LOAD INDEX
# =====================
def load_index():
    if not INDEX_DIR.exists():
        return None

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    return FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )


# =====================
# RETRIEVAL
# =====================
def query_index(index, query, k=4):
    return index.similarity_search(query, k=k)


# =====================
# PROMPT BUILDER
# =====================
def build_prompt(question, docs):
    context = "\n\n---\n\n".join([d.page_content for d in docs])

    return f"""
You are a strict QA assistant.

Rules:
- Only answer from context
- If answer not in context, say "I don't know"

Context:
{context}

Question:
{question}

Answer:
"""


# =====================
# OLLAMA CALL
# =====================
def call_ollama(prompt: str):
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"].strip()


# =====================
# STREAMLIT UI
# =====================
st.set_page_config(page_title="RAG Chat", layout="wide")
st.title("📚 Research Paper Assistant")


# =====================
# SESSION STATE
# =====================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index = load_index()


# =====================
# SIDEBAR
# =====================
with st.sidebar:
    st.header("Settings")
    st.text(f"Embedding: {EMBEDDING_MODEL}")
    st.text(f"LLM: {MODEL_NAME}")

    st.divider()

    st.header("Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    if st.button("Build / Update Index"):
        if uploaded_files:
            save_uploaded_pdfs(uploaded_files)
            st.session_state.index = build_index()
            st.success("Index built successfully!")
        else:
            st.error("Upload PDFs first")


# =====================
# CHAT HISTORY
# =====================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# =====================
# INPUT
# =====================
query = st.chat_input("Ask something...")

if query:

    if st.session_state.index is None:
        st.error("No index found. Please build index first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    docs = query_index(st.session_state.index, query)

    prompt = build_prompt(query, docs)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = call_ollama(prompt)
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})