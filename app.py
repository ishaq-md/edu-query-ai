import os
import io
import math
import time
import json
import requests
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Set page layout and config
st.set_page_config(
    page_title="EduQuery AI - PDF Engineering Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
        /* Modern theme adjustments and transitions */
        .main {
            background-color: #0F172A;
            color: #F8FAFC;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        
        /* Neon gradient header banner */
        .header-container {
            background: linear-gradient(135deg, #4F46E5 0%, #312E81 50%, #1E1B4B 100%);
            padding: 2.5rem 2rem;
            border-radius: 16px;
            margin-bottom: 2rem;
            border: 1px solid rgba(99, 102, 241, 0.2);
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
            text-align: center;
        }
        .header-title {
            color: #FFFFFF;
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.025em;
            text-shadow: 0 2px 10px rgba(99, 102, 241, 0.4);
        }
        .header-subtitle {
            color: #C7D2FE;
            font-size: 1.1rem;
            margin-top: 0.5rem;
            font-weight: 400;
        }
        
        /* Sidebar custom styles */
        section[data-testid="stSidebar"] {
            background-color: #1E293B !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Styled information card */
        .info-card {
            background-color: #1E293B;
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        
        /* Source Citation Styling */
        .source-badge {
            display: inline-block;
            background-color: rgba(99, 102, 241, 0.15);
            color: #A5B4FC;
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 6px;
            margin-bottom: 6px;
        }
        
        /* Custom scrollbars */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #0F172A;
        }
        ::-webkit-scrollbar-thumb {
            background: #334155;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #475569;
        }
    </style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE INIT -----------------
if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}  # {filename: page_count}
if "chunks" not in st.session_state:
    st.session_state.chunks = []  # [{"text", "source", "page", "embedding"}]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

# ----------------- OLLAMA HELPERS -----------------
OLLAMA_URL = "http://localhost:11434"

def test_ollama_connection(base_url=OLLAMA_URL) -> bool:
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=2)
        return response.status_code == 200
    except:
        return False

def get_ollama_models(base_url=OLLAMA_URL) -> list[str]:
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
    except:
        pass
    return []

def generate_ollama_embeddings_batch(texts: list[str], model: str, base_url=OLLAMA_URL) -> list[list[float]]:
    embeddings = []
    batch_size = 20
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            # Try newer batch embed API
            payload = {"model": model, "input": batch}
            response = requests.post(f"{base_url}/api/embed", json=payload, timeout=30)
            if response.status_code == 200:
                embeddings.extend(response.json()["embeddings"])
            else:
                # Fallback to legacy single embedding endpoint
                for text in batch:
                    legacy_payload = {"model": model, "prompt": text}
                    legacy_resp = requests.post(f"{base_url}/api/embeddings", json=legacy_payload, timeout=10)
                    if legacy_resp.status_code == 200:
                        embeddings.append(legacy_resp.json()["embedding"])
                    else:
                        raise Exception(f"Ollama legacy embedding failed with code {legacy_resp.status_code}")
        except Exception as e:
            st.error(f"Ollama embedding failure: {e}")
            raise e
    return embeddings

def generate_ollama_chat_stream(messages: list[dict], model: str, base_url=OLLAMA_URL):
    payload = {
        "model": model,
        "messages": messages,
        "stream": True
    }
    try:
        response = requests.post(f"{base_url}/api/chat", json=payload, stream=True, timeout=60)
        if response.status_code != 200:
            raise Exception(f"Ollama chat generation failed: {response.text}")
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line.decode('utf-8'))
                yield chunk.get("message", {}).get("content", "")
    except Exception as e:
        st.error(f"Error streaming response from Ollama: {e}")
        raise e

# ----------------- HELPER FUNCTIONS -----------------

def clean_text(text: str) -> str:
    """Removes null bytes and collapses excessive whitespaces."""
    if not text:
        return ""
    text = text.replace('\x00', '')
    return " ".join(text.split())

def chunk_text(text: str, source_name: str, page_num: int, chunk_size=800, overlap=200):
    """Splits text into chunks of clean character size trying not to break sentences."""
    chunks = []
    text_len = len(text)
    if text_len == 0:
        return chunks
    if text_len <= chunk_size:
        return [{"text": text, "source": source_name, "page": page_num}]
        
    start = 0
    while start < text_len:
        end = start + chunk_size
        if end >= text_len:
            chunks.append({"text": text[start:text_len], "source": source_name, "page": page_num})
            break
            
        # Try to find a space or period to break at within the last 100 characters of the chunk
        break_point = end
        search_range = text[end-100:end]
        dot_idx = search_range.rfind('.')
        space_idx = search_range.rfind(' ')
        
        if dot_idx != -1:
            break_point = end - 100 + dot_idx + 1
        elif space_idx != -1:
            break_point = end - 100 + space_idx + 1
            
        chunks.append({
            "text": text[start:break_point].strip(),
            "source": source_name,
            "page": page_num
        })
        start = break_point - overlap
        if start < 0:
            start = break_point
    return chunks

def extract_pdf_pages(file_bytes, filename: str):
    """Reads PDF bytes and returns list of page texts with metadata."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_data = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text()
        cleaned = clean_text(text)
        if cleaned:
            pages_data.append({
                "text": cleaned,
                "page_num": idx + 1
            })
    return pages_data

def get_gemini_client(api_key: str):
    """Returns the official Google Gen AI Client."""
    return genai.Client(api_key=api_key)

def generate_embeddings_batch(client, texts: list[str]) -> list[list[float]]:
    """Generates content embeddings in batches to respect API limits."""
    embeddings = []
    batch_size = 50  # Gemini API handles batching
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
            )
            # Fetch vectors from response
            for emb in response.embeddings:
                embeddings.append(emb.values)
        except Exception as e:
            st.error(f"Error generating embeddings: {e}")
            raise e
    return embeddings

def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Computes cosine similarity between two float vectors."""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude1 = math.sqrt(sum(a * a for a in v1))
    magnitude2 = math.sqrt(sum(b * b for b in v2))
    if not magnitude1 or not magnitude2:
        return 0.0
    return dot_product / (magnitude1 * magnitude2)

def retrieve_top_matches(query_vector: list[float], chunks: list[dict], top_k=4) -> list[dict]:
    """Scores all chunks based on cosine similarity and returns top_k hits."""
    scored_chunks = []
    for chunk in chunks:
        sim = cosine_similarity(query_vector, chunk["embedding"])
        scored_chunks.append({**chunk, "similarity": sim})
    
    # Sort descending by similarity
    scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
    return scored_chunks[:top_k]

# ----------------- SIDEBAR & PROVIDER SELECTION -----------------
with st.sidebar:
    st.markdown("## 🎓 EduQuery AI Setup")
    
    # Select AI Provider
    provider = st.selectbox("AI Provider", ["Google Gemini (Cloud)", "Ollama (Local)"], key="provider")
    
    # Reset state if provider changed
    if "last_provider" not in st.session_state:
         st.session_state.last_provider = provider
    elif st.session_state.last_provider != provider:
         st.session_state.last_provider = provider
         st.session_state.processed_files = {}
         st.session_state.chunks = []
         st.session_state.messages = []
         st.toast("AI Provider changed. Session database cleared to avoid vector mismatches.", icon="⚠️")

    # API Configuration per Provider
    if provider == "Google Gemini (Cloud)":
        # API Key Configuration
        env_key = os.environ.get("GEMINI_API_KEY", "")
        if env_key:
            st.session_state.api_key = env_key
            st.success("API Key detected from environment variable.")
        else:
            st.text_input("Enter Google Gemini API Key", type="password", key="api_key")
    else:
        # Ollama local check
        ollama_online = test_ollama_connection()
        if not ollama_online:
            st.error("❌ Cannot connect to Ollama.")
            st.markdown("""
            **Ollama Setup in Google Cloud Shell:**
            1. Open a new terminal tab.
            2. Install Ollama:
               ```bash
               curl -fsSL https://ollama.com/install.sh | sh
               ```
            3. Start the server:
               ```bash
               ollama serve > ollama.log 2>&1 &
               ```
            4. Pull an embedding model (fast/light):
               ```bash
               ollama pull nomic-embed-text
               ```
            5. Pull a lightweight chat model:
               ```bash
               ollama pull qwen2.5:1.5b
               ```
               *(Highly recommended for Cloud Shell CPUs!)*
            """)
        else:
            st.success("🤖 Connected to Ollama local server!")
            local_models = get_ollama_models()
            
            # Select Embedding Model
            embed_default = next((i for i, m in enumerate(local_models) if "embed" in m), 0)
            ollama_embed_model = st.selectbox("Embedding Model", local_models, index=embed_default)
            
            # Select Chat Model
            chat_default = next((i for i, m in enumerate(local_models) if "embed" not in m), 0)
            ollama_chat_model = st.selectbox("Chat Model", local_models, index=chat_default)

    st.markdown("---")
    
    # PDF Document Uploader
    uploaded_files = st.file_uploader(
        "Upload Engineering PDFs (textbooks, lab manual, syllabus)", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    
    # Database Actions
    if st.button("Clear Indexed Documents", type="secondary"):
        st.session_state.processed_files = {}
        st.session_state.chunks = []
        st.session_state.messages = []
        st.success("Database cleared!")
        st.rerun()

# ----------------- INGESTION PROCESSOR -----------------
# Determine if ingestion config is complete
config_complete = False
if provider == "Google Gemini (Cloud)" and st.session_state.api_key:
    config_complete = True
elif provider == "Ollama (Local)" and test_ollama_connection() and 'ollama_embed_model' in locals():
    config_complete = True

if uploaded_files and config_complete:
    new_files_found = False
    
    # Filter only files we haven't processed yet
    files_to_process = []
    for f in uploaded_files:
        if f.name not in st.session_state.processed_files:
            files_to_process.append(f)
            new_files_found = True
            
    if new_files_found:
        with st.status(f"Ingesting documents using {provider}...", expanded=True) as status:
            try:
                all_new_chunks = []
                temp_processed_files = {}
                
                for f in files_to_process:
                    status.update(label=f"Extracting text from {f.name}...")
                    file_bytes = f.read()
                    pages_data = extract_pdf_pages(file_bytes, f.name)
                    
                    if not pages_data:
                        st.warning(f"⚠️ Could not extract any text from '{f.name}'. It might be empty or a scanned image PDF.")
                        temp_processed_files[f.name] = 0
                        continue
                    
                    temp_processed_files[f.name] = len(pages_data)
                    
                    # Chunk each page
                    for page in pages_data:
                        page_chunks = chunk_text(page["text"], f.name, page["page_num"])
                        all_new_chunks.extend(page_chunks)
                
                if all_new_chunks:
                    # Ingest using selected provider
                    if provider == "Google Gemini (Cloud)":
                        status.update(label=f"Embedding {len(all_new_chunks)} content chunks using gemini-embedding-001...")
                        client = get_gemini_client(st.session_state.api_key)
                        chunk_texts = [c["text"] for c in all_new_chunks]
                        vectors = generate_embeddings_batch(client, chunk_texts)
                    else:
                        status.update(label=f"Embedding {len(all_new_chunks)} content chunks using local Ollama model '{ollama_embed_model}'...")
                        chunk_texts = [c["text"] for c in all_new_chunks]
                        vectors = generate_ollama_embeddings_batch(chunk_texts, ollama_embed_model)
                    
                    # Attach vector embedding to chunks
                    for idx, vec in enumerate(vectors):
                        all_new_chunks[idx]["embedding"] = vec
                    
                    # Append new chunks to database
                    st.session_state.chunks.extend(all_new_chunks)
                    
                # Commit processed files only on total success
                st.session_state.processed_files.update(temp_processed_files)
                
                status.update(label="Ingestion completed successfully!", state="complete")
                st.toast(f"Successfully processed {len(files_to_process)} document(s)!", icon="✅")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Failed during document ingestion: {e}")
                status.update(label="Failed during document processing.", state="error")

elif uploaded_files and not config_complete:
    if provider == "Google Gemini (Cloud)":
        st.sidebar.warning("⚠️ Please provide a Gemini API Key to process documents.")
    else:
        st.sidebar.warning("⚠️ Please run Ollama and configure models in the sidebar to process documents.")

# ----------------- MAIN UI -----------------
# Header Banner
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">🎓 EduQuery AI Agent</h1>
        <p class="header-subtitle">Your interactive study partner. Upload course materials, textbooks, or syllabus sheets to ask questions and learn with citations.</p>
    </div>
""", unsafe_allow_html=True)

# Dashboard Overview Panel
if st.session_state.processed_files:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
            <div class="info-card">
                <h4 style='margin-top:0; color:#818CF8;'>Indexed Materials</h4>
                <p style='font-size:1.5rem; font-weight:700; margin:0;'>{len(st.session_state.processed_files)} <span style='font-size:1rem; font-weight:normal; color:#94A3B8;'>Documents Loaded</span></p>
                <div style='margin-top:10px;'>
                    {" ".join([f'<span class="source-badge">{name} ({pages} pgs)</span>' for name, pages in st.session_state.processed_files.items()])}
                </div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class="info-card">
                <h4 style='margin-top:0; color:#34D399;'>Knowledge Base Size</h4>
                <p style='font-size:1.5rem; font-weight:700; margin:0;'>{len(st.session_state.chunks)} <span style='font-size:1rem; font-weight:normal; color:#94A3B8;'>Passages indexed</span></p>
                <p style='font-size:0.85rem; color:#94A3B8; margin-top:10px;'>Active provider: <b>{provider}</b>. Semantic queries are matched instantly using local cosine similarity rankings.</p>
            </div>
        """, unsafe_allow_html=True)
else:
    st.markdown("""
        <div style='text-align: center; padding: 3rem; background-color: #1E293B; border-radius: 12px; border: 1px dashed rgba(255,255,255,0.1); margin-bottom: 2rem;'>
            <h3 style='margin-top:0; color:#F8FAFC;'>No Documents Uploaded Yet</h3>
            <p style='color:#94A3B8; max-width: 600px; margin: 10px auto;'>
                To start studying, configure the **AI Provider** in the sidebar and upload one or more **PDF documents** (syllabus, lab sheets, homework sheets, or course textbooks).
            </p>
        </div>
    """, unsafe_allow_html=True)

# ----------------- CHAT INTERFACE -----------------
# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # If there were citations and this is the assistant, render them
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Source Passages"):
                for idx, src in enumerate(msg["sources"]):
                    st.markdown(f"**[{idx+1}] File:** `{src['source']}` | **Page:** `{src['page']}` | **Match Confidence:** `{src['similarity']:.2%}`")
                    st.caption(f"\"{src['text']}\"")

# Input for User Question
if user_query := st.chat_input("Ask a question about the loaded materials..."):
    
    # 1. Show user message
    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # 2. Check credentials config
    if provider == "Google Gemini (Cloud)" and not st.session_state.api_key:
        st.error("Please enter a valid Gemini API Key in the sidebar to run queries.")
        st.stop()
    elif provider == "Ollama (Local)" and not test_ollama_connection():
        st.error("Please start Ollama locally to process queries.")
        st.stop()
        
    # 3. RAG matching & response generation
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        # Verify if database has chunks
        if not st.session_state.chunks:
            # Fallback to general LLM query if no documents are uploaded
            with st.spinner("Answering from general knowledge (no documents uploaded)..."):
                try:
                    full_response = ""
                    if provider == "Google Gemini (Cloud)":
                        client = get_gemini_client(st.session_state.api_key)
                        prompt = f"You are \"EduQuery AI\", a helpful assistant for engineering students and lecturers. The user is asking a general question since no documents are uploaded. Answer as clearly as possible: {user_query}"
                        response_stream = client.models.generate_content_stream(model="gemini-2.5-flash", contents=prompt)
                        for chunk in response_stream:
                            full_response += chunk.text
                            response_placeholder.markdown(full_response + "▌")
                    else:
                        # Ollama general fallback
                        ollama_messages = [
                            {"role": "system", "content": "You are \"EduQuery AI\", a helpful engineering assistant. The user is asking a general question since no documents are uploaded."},
                            {"role": "user", "content": user_query}
                        ]
                        ollama_stream = generate_ollama_chat_stream(ollama_messages, ollama_chat_model)
                        for chunk in ollama_stream:
                            full_response += chunk
                            response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                except Exception as e:
                    st.error(f"Error calling LLM API: {e}")
        else:
            # We have documents! Perform Semantic Search
            with st.spinner("Searching documents & drafting response..."):
                try:
                    # Embed user query
                    if provider == "Google Gemini (Cloud)":
                        client = get_gemini_client(st.session_state.api_key)
                        query_response = client.models.embed_content(
                            model="gemini-embedding-001",
                            contents=user_query
                        )
                        query_vector = query_response.embeddings[0].values
                    else:
                        query_vectors = generate_ollama_embeddings_batch([user_query], ollama_embed_model)
                        query_vector = query_vectors[0]
                    
                    # Match chunks
                    top_matches = retrieve_top_matches(query_vector, st.session_state.chunks, top_k=4)
                    
                    # Construct Context
                    context_blocks = []
                    for idx, chunk in enumerate(top_matches):
                        block = f"Snippet [{idx+1}]:\nDocument: {chunk['source']}\nPage: {chunk['page']}\nText: {chunk['text']}\n"
                        context_blocks.append(block)
                    context_str = "\n---\n".join(context_blocks)
                    
                    # Core System Instruction and prompt
                    prompt = f"""You are "EduQuery AI", a helpful engineering teaching assistant.
Use the provided document context snippets to answer the student or teacher's question accurately.

Instructions:
1. Ground your answer strictly in the provided document snippets. Highlight key engineering formulas, terms, or steps.
2. If the answer is not present in the snippets, explicitly state: "I couldn't find a direct answer in the uploaded files. However, here is standard engineering knowledge on the topic: [provide general answer, but distinguish it clearly from the context]."
3. Cite your sources using numbered brackets (e.g. [1], [2]) corresponding to the Snippet numbers in the text.
4. Format your answer nicely with clean Markdown (bullet points, bold highlights, LaTeX formulas if applicable).

Provided Context Snippets:
{context_str}

User Question:
{user_query}

Answer:"""
                    
                    # Generate response stream
                    full_response = ""
                    if provider == "Google Gemini (Cloud)":
                        response_stream = client.models.generate_content_stream(
                            model="gemini-2.5-flash",
                            contents=prompt
                        )
                        for chunk in response_stream:
                            full_response += chunk.text
                            response_placeholder.markdown(full_response + "▌")
                    else:
                        # Ollama chat stream
                        ollama_messages = [
                            {"role": "user", "content": prompt}
                        ]
                        ollama_stream = generate_ollama_chat_stream(ollama_messages, ollama_chat_model)
                        for chunk in ollama_stream:
                            full_response += chunk
                            response_placeholder.markdown(full_response + "▌")
                            
                    response_placeholder.markdown(full_response)
                    
                    # Display citations expander
                    with st.expander("📚 Source Passages"):
                        for idx, src in enumerate(top_matches):
                            st.markdown(f"**[{idx+1}] File:** `{src['source']}` | **Page:** `{src['page']}` | **Match Confidence:** `{src['similarity']:.2%}`")
                            st.caption(f"\"{src['text']}\"")
                    
                    # Save assistant message to session state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": [
                            {
                                "source": m["source"],
                                "page": m["page"],
                                "text": m["text"],
                                "similarity": m["similarity"]
                            }
                            for m in top_matches
                        ]
                    })
                    
                except Exception as e:
                    st.error(f"An unexpected error occurred during search: {e}")
