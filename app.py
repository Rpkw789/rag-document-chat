import os
from dotenv import load_dotenv
import streamlit as st
from openai import OpenAI
import chromadb
import hashlib
from typing import List, Dict, Any
from io import BytesIO
from pypdf import PdfReader

# ---------------------
# Configuration
# ---------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5.4-mini"

COLLECTION_NAME = "rag_documents"
CHROMA_PATH = "./chroma_db"

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not defined in .env")
    st.stop()

openai_client = OpenAI(api_key=OPENAI_API_KEY)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

# ---------------------
# Helper functions
# ---------------------

def file_hash(file_bytes: bytes) -> str:
    """Create a short stable ID for each upload file."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]

def read_pdf(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text from a PDF, page by page"""
    reader = PdfReader(BytesIO(file_bytes))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages

def read_txt(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text from a TXT file"""
    print("reading from txt...")
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    print(f"read from text: {text}")

    if not text:
        return []
    
    return [{
        "page": 1,
        "text": text
    }]

def chunk_text(text: str, chunk_size: int = 180, overlap: int = 40) -> List[str]:
    """
    Split text into overlapping word chunks 
    (Word-based chunking instead of token-based chunking)
    for beginner
    """
    words = text.split()

    if not words:
        return []
    
    chunks = []
    start = 0
    print("chunking... specifically")
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break
        
        start = end - overlap

    print("done chunking...")
    return chunks

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Create embeddings using OpenAI"""
    all_embedding = []
    batch_size = 64
    
    for i in range(0,len(texts),batch_size):
        batch_input = texts[i:i+batch_size]
        print("sending out query to openai...")
        embed_response = openai_client.embeddings.create(
            input=batch_input, 
            model=EMBEDDING_MODEL
            )
        batch_embeddings = [item.embedding for item in embed_response.data]
        all_embedding.extend(batch_embeddings)

    return all_embedding

def index_uploaded_file(uploaded_file) -> int:
    """
    Read an uploaded file, chunk it, embed chunks, and store them in Chroma
    Returns the number of chunks indexed.
    """

    file_bytes = uploaded_file.getvalue()
    file_id = file_hash(file_bytes)
    filename = uploaded_file.name

    print(f"file_bytes: {file_bytes}")
    if filename.lower().endswith(".pdf"):
        pages = read_pdf(file_bytes)
    elif filename.lower().endswith(".txt"):
        pages = read_txt(file_bytes)
    else:
        raise ValueError("Unsupported file type. Please upload PDF or txt files")

    ids = []
    documents = []
    metadatas = []

    for page in pages:
        text = page["text"]
        chunks = chunk_text(text)
        page_number = page["page"]

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"{file_id}-{page_number}-{chunk_index}"

            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "source": filename,
                "page": page_number,
                "chunk": chunk_index
            })

    if not documents:
        return 0
    
    print(f"documents: {documents}")
    embeddings = embed_texts(documents)

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents
    )

    return len(documents)

def retrieve_context(question: str, k: int = 5) -> List[Dict[str, Any]]:
    """Retrieve the most relevant document chunks for the question."""
    question_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    contexts = []

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, distance in zip(docs, metas, distances):
        contexts.append({
            "text":doc,
            "source": meta.get("source", "Unknown"),
            "page": meta.get("page", "Unknown"),
            "chunk": meta.get("chunk", "Unknown"),
            "distance": distance
        })

    return contexts

def generate_answer(question: str, contexts: List[Dict[str, Any]]) -> str:
    """Ask the LLM to answer using only retrieved context."""
    context_text = ""

    for i, context in enumerate(contexts):
        context_text += (
            f"\n[Source {i}]\n"
            f"File: {context['source']}\n"
            f"Page: {context['page']}\n"
            f"Text: {context['text']}\n"
        )
    
    prompt = f"""
You are a helpful teaching assitant.

Answer the student's question using ONLY the context below.
If the answer is not found in the context, say:
"I could not find that information in the uploaded documents."

When possible, cite the source file and page number.

Context:
{context_text}

Question:
{question}
"""

    response = openai_client.responses.create(
        model=CHAT_MODEL,
        input=[
            {
                "role": "system",
                "content": "You answer questions using retrieved document context."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.output_text

# --------------------
# Streamlit UI
# --------------------

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚")

st.title("📚 RAG Document Q&A")
st.write("Upload PDF or TXT files, index them, and ask questions about their content.")

with st.sidebar:
    st.header("Document Upload")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf","txt"],
        accept_multiple_files=True
    )

    if st.button("Index uploaded documents"):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            total_chunks = 0

            with st.spinner("Indexing documents..."):
                for uploaded_file in uploaded_files:
                    print("Chunking...")
                    chunks_added = index_uploaded_file(uploaded_file)
                    print("Chunked")
                    total_chunks += chunks_added

            st.success(f"Indexed {total_chunks} chunks.")
    
    st.divider()

    if st.button("Clear vector database"):
        chroma_client.delete_collection(COLLECTION_NAME)
        collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
        st.success("Vector database cleared. Refresh the app if needed.")
    
    st.write(f"Stored chunks: {collection.count()}")

st.header("Ask a question")

question = st.text_input(
    "Question",
    placeholder="Example: What are the main points in the uploaded documents?"
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif collection.count() == 0:
        st.warning("Please upload and index documents first.")
    else:
        with st.spinner("Retrieving relevant chunks..."):
            contexts = retrieve_context(question)
        with st.spinner("Generating answer..."):
            answer = generate_answer(question, contexts)
        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved source chunks")
        for i, context in enumerate(contexts, start=1):
            with st.expander(
                f"Source {i}: {context['source']} | Page {context['page']} | Distance {context['distance']:.4f}" 
            ):
                st.write(context["text"])
