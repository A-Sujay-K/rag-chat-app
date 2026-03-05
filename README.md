# Chat with Folder — RAG Application

A local **Retrieval-Augmented Generation** chat app that lets you have a conversation with your documents. Drop PDFs, text files, code, or Word documents into a folder and ask questions about them through a ChatGPT-like interface.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.14-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-green)
![Chainlit](https://img.shields.io/badge/Chainlit-2.11-purple)

---

## Features

- **Chat with any folder** — PDFs, DOCX, TXT, Markdown, code files (Python, JS, Java, C++, and 20+ more)
- **Dual-mode** — Run fully local (Ollama + HuggingFace) or use cloud APIs (OpenAI GPT-4o)
- **Streaming responses** — Tokens appear in real-time, just like ChatGPT
- **Source attribution** — See exactly which document chunks were used to generate each answer
- **Conversational memory** — Ask follow-up questions naturally
- **Persistent storage** — ChromaDB saves vectors to disk; no re-ingestion needed on restart

---

## Quick Start

```bash
cd rag-chat-app
python -m venv venv
venv\\Scripts\\activate       # Windows
pip install -r requirements.txt
copy .env.example .env
# Add your documents to data/
python ingest.py
chainlit run app.py -w
```

Open **http://localhost:8000** and start chatting!

---

## Prerequisites

- **Python 3.10+**
- **For local mode:** [Ollama](https://ollama.com/download) installed and running
- **For cloud mode:** An [OpenAI API key](https://platform.openai.com/api-keys)

---

## Project Structure

```
rag-chat-app/
|-- .env.example        # Configuration template
|-- .gitignore          # Git ignore rules
|-- requirements.txt    # Python dependencies
|-- README.md           # This file
|-- config.py           # Centralized settings loader
|-- rag_engine.py       # Core RAG pipeline (ingest + load)
|-- ingest.py           # CLI: ingest documents into vector store
|-- app.py              # Chainlit chat application
|-- chainlit.md         # Welcome message for the chat UI
|-- Dockerfile          # Container build file
|-- data/               # Your documents go here
|-- chroma_db/          # Auto-generated vector storage
```
