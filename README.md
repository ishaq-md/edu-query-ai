# EduQuery AI - PDF Document Q&A Agent

An interactive web-based AI assistant tailored for engineering students and lecturers. This application implements a fully local **Retrieval-Augmented Generation (RAG)** pipeline. Users can choose between a cloud-based provider (**Google Gemini**) or a completely local, free provider (**Ollama**).

---

## 🚀 AI Providers Support

1. **Google Gemini (Cloud)**:
   - Uses `gemini-embedding-001` for indexing.
   - Uses `gemini-2.5-flash` for answering questions.
   - Requires a Google AI Studio API Key.
   
2. **Ollama (Local)**:
   - Run models locally on your machine for free, offline, and without quotas.
   - Uses any local embedding model (e.g. `nomic-embed-text`).
   - Uses any local LLM (e.g. `qwen2.5:1.5b`, `llama3`).

---

## ☁️ Running on Google Cloud Shell

Google Cloud Shell is a free, temporary Linux Debian VM in the browser. You can run both the local Ollama server and the Streamlit app on Cloud Shell:

### 1. Install & Start Ollama
Open a terminal inside Google Cloud Shell and run:
```bash
# 1. Install Ollama CLI & daemon
curl -fsSL https://ollama.com/install.sh | sh

# 2. Start the Ollama background process
ollama serve > ollama.log 2>&1 &
```

### 2. Pull Lightweight Models (Recommended for Cloud Shell CPUs)
Google Cloud Shell has limited CPU and RAM (8GB). Pulling massive models like Llama 3 (8B parameters) will run extremely slowly. Instead, use these optimized, lightweight models:
```bash
# Pull a lightweight embedding model (~274MB)
ollama pull nomic-embed-text

# Pull a lightweight chat model (~900MB - runs fast on CPU)
ollama pull qwen2.5:1.5b
```

### 3. Setup the Streamlit Application
Open a new terminal tab or run in the same terminal:
```bash
# Install Python dependencies
python -m pip install -r requirements.txt

# Start the Streamlit application on port 8080 (Cloud Shell default preview port)
python -m streamlit run app.py --server.port 8080
```

### 4. Open the App in Your Browser
Click the **Web Preview** button in the top right corner of the Google Cloud Shell interface, and select **Preview on port 8080**.

---

## 🛠️ How it Works (RAG Pipeline)

```
[ Upload PDF ] ➔ [ Extract Text (pypdf) ] ➔ [ Smart Sentence Chunker ]
                                                      │
[ Retrieve Context ] ➔ [ Vector Embedding ] ➔ [ Ingestion (Gemini or Ollama) ]
         │
[ Local Cosine Search ] ➔ [ Prompt Assembly ] ➔ [ LLM Generation (Gemini or Ollama) ]
```

### 1. Document Extraction & Chunks
When a PDF is uploaded, `pypdf` extracts the raw text page-by-page. The text is sliced into overlaps of ~800 characters with 200 characters of overlap, snapping to the nearest space or period boundary.

### 2. Vector Embeddings
The app sends the text chunks to the selected provider (Gemini API or Ollama Local API) to generate 768-dimensional or 3072-dimensional vector representations.

### 3. Local Similarity Matcher
When you ask a question, the query is embedded, and the agent computes the **cosine similarity** between the query vector and every chunk vector in memory using a pure-Python math implementation.

### 4. Grounded Response
The top 4 highest-scoring chunks are retrieved and sent along with the question to the LLM (Gemini or Ollama) to stream a referenced, Markdown-formatted answer citing sources (e.g. `[1]`, `[2]`).

---

## 📂 Project Directory Structure

```
edu/
├── .streamlit/
│   └── config.toml      # Applied dark theme & custom UI colors
├── app.py               # Main application (UI + RAG core logic)
├── requirements.txt     # Python libraries (streamlit, pypdf, requests, google-genai)
└── README.md            # Project documentation (this file)
```
