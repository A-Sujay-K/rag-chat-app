# RAG Document Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** chat application that lets you have a conversation with your documents. Drop PDFs, text files, code, or Word documents into `data/` and ask questions through a clean, streaming web interface.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.14-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-green)
![Chainlit](https://img.shields.io/badge/Chainlit-2.12+-purple)

---

## Features

- **Chat with any folder** — PDFs, DOCX, TXT, Markdown, CSV, RTF, and 20+ source code/config formats
- **Multi-mode providers** — Free cloud tier (Google Gemini), OpenAI GPT-4o, or 100% local (Ollama + HuggingFace)
- **Streaming responses** — Token-by-token output with starter prompts on the landing screen
- **Source attribution** — Clickable side-panel citations with relevance match percentages
- **Isolated sessions** — Conversational memory is scoped per user session
- **Cloud-ready startup** — Cached index loading with automatic first-boot ingestion when the vector store is empty
- **Hardened security defaults** — Non-root Docker image, disabled MCP and arbitrary uploads, strict HTML escaping, constant-time optional login auth, input limits, and sanitized error handling

---

## Prerequisites

- **Python 3.11+** (3.10+ compatible)
- **For local mode:** [Ollama](https://ollama.com/download) installed and running
- **For cloud mode:** An [OpenAI API key](https://platform.openai.com/api-keys)
- **For container deployment:** Docker or Google Cloud CLI (`gcloud`)

---

## Quick Start

### 1. Clone / navigate to the project

```bash
cd rag-chat-app
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
# Cloud / lightweight (Gemini or OpenAI)
pip install -r requirements.txt

# Local HuggingFace embeddings (adds PyTorch / sentence-transformers)
pip install -r requirements-local.txt
```

### 4. Configure your environment

```bash
copy .env.example .env     # Windows
# cp .env.example .env     # macOS/Linux
```

Edit `.env` to choose your provider:

| Setting | Free Cloud (Gemini) | Local (Ollama) | OpenAI |
|---|---|---|---|
| `LLM_PROVIDER` | `gemini` | `ollama` | `openai` |
| `EMBEDDING_PROVIDER` | `gemini` | `huggingface` | `openai` |
| `GOOGLE_API_KEY` | `your-ai-studio-key` | *(not needed)* | *(not needed)* |
| `OPENAI_API_KEY` | *(not needed)* | *(not needed)* | `sk-your-key` |

### 5. Add your documents

Drop your files into `data/`. A sample file is included for testing.

```text
data/
├── your_report.pdf
├── meeting_notes.docx
├── codebase.py
└── sample_ai_overview.txt
```

### 6. Ingest the documents (optional if `AUTO_INGEST_ON_STARTUP=true`)

```bash
python ingest.py
```

Re-run this whenever you add, remove, or update files in `data/` or switch embedding providers.

### 7. Launch the chat UI

```bash
chainlit run app.py -w
```

Open **http://localhost:8000** in your browser.

---

## Security Highlights

- **Patched dependencies:** `chainlit>=2.12.0` (addresses CVE-2026-45018, CVE-2026-45019, and session security issues).
- **Hardened `.chainlit/config.toml`:** `features.mcp.enabled = false`, `features.spontaneous_file_upload.enabled = false`, `unsafe_allow_html = false`, `cot = "hidden"`.
- **Optional login gate:** Set `AUTH_USERNAME`, `AUTH_PASSWORD`, and `CHAINLIT_AUTH_SECRET` (via `chainlit create-secret`) to protect public deployments. Comparisons use constant-time `hmac.compare_digest`.
- **No leaked internals:** Errors are logged server-side; users see clean, generic error messages without tracebacks or paths. Source labels strip directory paths via `os.path.basename`.
- **Prompt-injection & abuse guards:** System prompt treats retrieved text and user inputs as untrusted data; `MAX_MESSAGE_LENGTH` bounds input size.
- **Secret exclusions:** `.env`, private keys, and credential JSONs are blocked in `.gitignore`, `.dockerignore`, and `SimpleDirectoryReader` exclusions.
- **Container hardening:** Multi-layer `Dockerfile` with non-root `appuser`, dynamic `$PORT`, `--headless`, `exec` signal handling, `HEALTHCHECK`, and ChromaDB telemetry disabled.

---

## Configuration Reference

All settings are loaded via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | LLM backend: `ollama` or `openai` |
| `EMBEDDING_PROVIDER` | `huggingface` | Embedding backend: `huggingface` or `openai` |
| `OPENAI_API_KEY` | *(empty)* | OpenAI API key (required for `openai` provider) |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`http` or `https`) |
| `OLLAMA_MODEL` | `llama3.1` | Ollama model name |
| `OLLAMA_REQUEST_TIMEOUT` | `120.0` | Request timeout in seconds for Ollama |
| `HF_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `CHUNK_SIZE` | `512` | Text chunk size in tokens |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks (`0 <= overlap < size`) |
| `SIMILARITY_TOP_K` | `3` | Number of document chunks retrieved per query (1–20) |
| `MAX_MESSAGE_LENGTH` | `4000` | Maximum allowed user prompt length |
| `AUTO_INGEST_ON_STARTUP` | `true` | Auto-ingest `data/` on boot if ChromaDB is empty |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `AUTH_USERNAME` | *(empty)* | Optional login username for public deployments |
| `AUTH_PASSWORD` | *(empty)* | Optional login password (use Secret Manager in production) |
| `CHAINLIT_AUTH_SECRET` | *(empty)* | Required signing secret when auth is enabled |
| `DATA_DIR` | `./data` | Directory containing source documents |
| `CHROMA_DB_DIR` | `./chroma_db` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION` | `rag_documents` | ChromaDB collection name |

---

## Project Structure

```text
rag-chat-app/
├── .chainlit/config.toml   # Hardened Chainlit 2.12+ UI & security settings
├── .dockerignore           # Blocks secrets, git history, and caches from image
├── .env.example            # Configuration template
├── .gitattributes          # Consistent line endings
├── .gitignore              # Git ignore rules
├── Dockerfile              # Non-root, Cloud Run-ready container build
├── LICENSE                 # MIT License
├── README.md               # Documentation
├── app.py                  # Chainlit web application
├── chainlit.md             # Welcome screen content
├── config.py               # Centralized, validated settings loader
├── data/                   # Source documents indexed by the RAG pipeline
├── ingest.py               # CLI ingestion script
├── rag_engine.py           # Core RAG engine, index cache, and helpers
├── requirements.txt        # Python dependencies with secure version floors
└── tests/                  # Unit tests for config, auth, and RAG helpers
```

---

## Running Tests & Linting

```bash
pytest -v
ruff check .
```

---

## Deploying for Free (Render + Google Gemini, No Credit Card)

This repo includes [render.yaml](render.yaml) to deploy on **Render's Free Web Service** (`$0/month`, auto-HTTPS, 512 MB RAM) powered by **Google Gemini's Free Tier** (no PyTorch installed in the container, so it stays well under 512 MB RAM):

1. Get a free Gemini API key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).
2. Push this repo to GitHub (`git push origin main`).
3. Sign in at [dashboard.render.com](https://dashboard.render.com) with GitHub → **New +** → **Blueprint** → select `A-Sujay-K/rag-chat-app`.
4. When prompted for `GOOGLE_API_KEY`, paste your key and click **Apply**.

> Note: Render free services sleep after 15 minutes of inactivity (~30–50s wake-up on the first visit). Do not index confidential documents when using Google AI Studio's free tier.

---

## Deploying to Google Cloud Run (Optional)

Build and deploy securely using Secret Manager, `--session-affinity` (required for Chainlit WebSockets), and `--max-instances` (to cap costs):

```powershell
gcloud run deploy rag-chat-app `
    --source . `
    --region us-central1 `
    --allow-unauthenticated `
    --session-affinity `
    --memory 2Gi `
    --cpu 1 `
    --timeout 300 `
    --max-instances 3 `
    --set-env-vars "LLM_PROVIDER=openai,EMBEDDING_PROVIDER=openai,OPENAI_MODEL=gpt-4o,OPENAI_EMBEDDING_MODEL=text-embedding-3-small,AUTO_INGEST_ON_STARTUP=true,LOG_LEVEL=INFO" `
    --set-secrets "OPENAI_API_KEY=openai-api-key:latest"
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `No supported files found` | Add supported files to `data/` and run `python ingest.py` |
| `OPENAI_API_KEY is required` | Set `LLM_PROVIDER=ollama` for local use, or provide your OpenAI key |
| `CHAINLIT_AUTH_SECRET is required` | Run `chainlit create-secret` and store it in `.env` or Secret Manager |
| `Dimension mismatch` | Embedding model changed — delete `chroma_db/` and re-run `python ingest.py` |
| `Connection refused (Ollama)` | Start Ollama with `ollama serve` |
| `Invalid CHUNK_OVERLAP` | Ensure `0 <= CHUNK_OVERLAP < CHUNK_SIZE` |

---

## License

MIT — see [LICENSE](LICENSE).
