"""
rag_engine.py — Core RAG pipeline.

Handles document ingestion, vector storage, index caching, and helper utilities.
Supports toggling between local (Ollama + HuggingFace) and cloud (OpenAI)
providers via config.py.
"""

import hmac
import logging
import os
import threading

from config import (
    AUTO_INGEST_ON_STARTUP,
    CHROMA_COLLECTION,
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_PROVIDER,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    HF_EMBEDDING_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_REQUEST_TIMEOUT,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_MODEL,
    validate_config,
)

logger = logging.getLogger(__name__)

# ── Supported file extensions ─────────────────────────────────────
SUPPORTED_EXTENSIONS = [
    # Documents
    ".pdf", ".txt", ".md", ".docx", ".rtf", ".csv",
    # Code
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".cpp", ".c", ".h", ".hpp",
    ".go", ".rs", ".rb", ".php", ".swift",
    ".kt", ".scala", ".r", ".sql",
    ".html", ".css", ".scss", ".xml", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".sh", ".bat", ".ps1",
]
SUPPORTED_EXTENSIONS_SET = frozenset(SUPPORTED_EXTENSIONS)

# Explicit sensitive file patterns excluded even inside DATA_DIR
SENSITIVE_FILE_EXCLUDES = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "credentials.json",
    "service-account*.json",
]

# Re-entrant lock so get_or_load_index() can safely invoke ingest_documents()
_index_lock = threading.RLock()
_cached_index = None
_settings_configured = False


def is_supported_file(filename: str) -> bool:
    """Return True if filename has a supported extension (case-insensitive)."""
    _, ext = os.path.splitext(filename)
    return ext.lower() in SUPPORTED_EXTENSIONS_SET


def sanitize_filename(filename: str) -> str:
    """Strip any directory components from an uploaded or metadata filename."""
    return os.path.basename((filename or "").replace("\\", "/")).strip()


def validate_uploaded_file(
    filename: str,
    file_path: str | None,
    max_size_mb: int = 10,
) -> tuple[bool, str]:
    """
    Validate an uploaded file before indexing.

    Returns (is_valid, sanitized_name_or_error_message).
    """
    safe_name = sanitize_filename(filename)
    if not safe_name or safe_name.startswith("."):
        return False, "Hidden or unnamed files are not allowed."

    lowered = safe_name.lower()
    if lowered in {".env", "credentials.json"} or lowered.endswith(
        (".pem", ".key", ".p12", ".pfx")
    ):
        return False, f"'{safe_name}' is not allowed for security reasons."

    if not is_supported_file(safe_name):
        return False, f"Unsupported file type for '{safe_name}'."

    if not file_path or not os.path.isfile(file_path):
        return False, f"Could not access uploaded file '{safe_name}'."

    size_bytes = os.path.getsize(file_path)
    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes == 0:
        return False, f"'{safe_name}' is empty."
    if size_bytes > max_bytes:
        return False, f"'{safe_name}' exceeds the {max_size_mb} MB limit."

    return True, safe_name


def extract_safe_source_name(
    metadata: dict | None,
    chunk_index: int,
    seen_names: set[str] | None = None,
) -> str:
    """
    Build a safe, unique source display label without exposing server paths.
    """
    meta = metadata or {}
    raw_name = str(meta.get("file_name") or f"Chunk {chunk_index + 1}").strip()
    safe_name = os.path.basename(raw_name.replace("\\", "/")) or f"Chunk {chunk_index + 1}"

    page_label = str(meta.get("page_label") or "").strip()
    label = f"{safe_name} (p. {page_label})" if page_label else safe_name

    if seen_names is not None:
        if label in seen_names:
            label = f"{label} [{chunk_index + 1}]"
        seen_names.add(label)

    return label


def verify_credentials(
    username: str,
    password: str,
    expected_username: str,
    expected_password: str,
) -> bool:
    """Constant-time credential comparison to prevent timing side-channels."""
    if not expected_username or not expected_password:
        return False
    user_ok = hmac.compare_digest(
        username.encode("utf-8"), expected_username.encode("utf-8")
    )
    pass_ok = hmac.compare_digest(
        password.encode("utf-8"), expected_password.encode("utf-8")
    )
    return user_ok and pass_ok


def get_gemini_model_candidates(
    primary: str = GEMINI_MODEL,
    fallbacks: list[str] | None = None,
) -> list[str]:
    """Return an ordered, deduplicated list of Gemini models to try."""
    fb = GEMINI_FALLBACK_MODELS if fallbacks is None else fallbacks
    candidates: list[str] = []
    for model_name in [primary, *fb]:
        cleaned = (model_name or "").strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates


def is_retryable_llm_error(exc: Exception) -> bool:
    """Return True for transient overload/availability errors worth retrying/falling back."""
    err = str(exc).lower()
    return any(
        marker in err
        for marker in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "429",
            "resource_exhausted",
            "rate limit",
            "404",
            "not_found",
            "not found",
        )
    )


def get_llm(model_override: str | None = None):
    """Return the configured LLM instance."""
    if LLM_PROVIDER == "gemini":
        from llama_index.llms.google_genai import GoogleGenAI

        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER=gemini. "
                "Set it in your environment or .env file."
            )
        return GoogleGenAI(
            model=model_override or GEMINI_MODEL,
            api_key=GOOGLE_API_KEY,
            temperature=0.1,
        )

    if LLM_PROVIDER == "openai":
        from llama_index.llms.openai import OpenAI

        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai. "
                "Set it in your environment or .env file."
            )
        return OpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0.1,
        )

    if LLM_PROVIDER == "ollama":
        from llama_index.llms.ollama import Ollama

        return Ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            request_timeout=OLLAMA_REQUEST_TIMEOUT,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: '{LLM_PROVIDER}'.")


def get_embed_model():
    """Return the configured embedding model instance."""
    if EMBEDDING_PROVIDER == "gemini":
        from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is required when EMBEDDING_PROVIDER=gemini. "
                "Set it in your environment or .env file."
            )
        return GoogleGenAIEmbedding(
            model_name=GEMINI_EMBEDDING_MODEL,
            api_key=GOOGLE_API_KEY,
        )

    if EMBEDDING_PROVIDER == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding

        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai. "
                "Set it in your environment or .env file."
            )
        return OpenAIEmbedding(
            model=OPENAI_EMBEDDING_MODEL,
            api_key=OPENAI_API_KEY,
        )

    if EMBEDDING_PROVIDER == "huggingface":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        return HuggingFaceEmbedding(model_name=HF_EMBEDDING_MODEL)

    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: '{EMBEDDING_PROVIDER}'.")


def configure_settings(*, force: bool = False) -> None:
    """Apply the LLM and embedding model to global LlamaIndex Settings."""
    global _settings_configured
    if _settings_configured and not force:
        return

    from llama_index.core import Settings

    validate_config()
    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP
    _settings_configured = True
    logger.info(
        "Configured LlamaIndex settings (llm=%s, embeddings=%s, chunk_size=%d).",
        LLM_PROVIDER,
        EMBEDDING_PROVIDER,
        CHUNK_SIZE,
    )


def _get_chroma_client():
    """Create a persistent ChromaDB client with anonymized telemetry disabled."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    return chromadb.PersistentClient(
        path=CHROMA_DB_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _get_chroma_vector_store(chroma_client=None):
    """Create or connect to the persistent ChromaDB vector store."""
    from llama_index.vector_stores.chroma import ChromaVectorStore

    client = chroma_client or _get_chroma_client()
    chroma_collection = client.get_or_create_collection(CHROMA_COLLECTION)
    return ChromaVectorStore(chroma_collection=chroma_collection), chroma_collection


def get_collection_count() -> int:
    """Return the number of indexed chunks currently in ChromaDB."""
    client = _get_chroma_client()
    collection = client.get_or_create_collection(CHROMA_COLLECTION)
    return collection.count()


def ingest_documents():
    """
    Read all supported files from DATA_DIR, chunk them, embed them,
    and store the resulting vectors in ChromaDB.

    Returns the built VectorStoreIndex.
    """
    global _cached_index
    from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex

    configure_settings()

    if not os.path.isdir(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        raise FileNotFoundError(
            f"No documents found. Please add files to the '{DATA_DIR}/' folder."
        )

    has_files = any(
        is_supported_file(f)
        for _, _, files in os.walk(DATA_DIR)
        for f in files
        if not f.startswith(".")
    )
    if not has_files:
        raise FileNotFoundError(
            f"No supported files found in '{DATA_DIR}/'. "
            "Add PDFs, text files, code, or Word documents and try again."
        )

    logger.info("Scanning '%s' for supported documents...", DATA_DIR)

    reader = SimpleDirectoryReader(
        input_dir=DATA_DIR,
        recursive=True,
        required_exts=SUPPORTED_EXTENSIONS,
        exclude=SENSITIVE_FILE_EXCLUDES,
        exclude_hidden=True,
    )
    documents = reader.load_data()
    if not documents:
        raise FileNotFoundError(
            f"No readable supported files were loaded from '{DATA_DIR}/'."
        )
    logger.info("Loaded %d document sections from '%s'.", len(documents), DATA_DIR)

    # Clear existing collection to prevent duplicates or dimension mismatches
    chroma_client = _get_chroma_client()
    existing_names = [
        c if isinstance(c, str) else c.name for c in chroma_client.list_collections()
    ]
    if CHROMA_COLLECTION in existing_names:
        chroma_client.delete_collection(CHROMA_COLLECTION)
        logger.info("Cleared previous ChromaDB collection '%s'.", CHROMA_COLLECTION)

    vector_store, _ = _get_chroma_vector_store(chroma_client)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    logger.info("Embedding and indexing documents...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=False,
    )

    with _index_lock:
        _cached_index = index

    logger.info("Ingestion complete. Vector store saved to '%s'.", CHROMA_DB_DIR)
    return index


def load_uploaded_documents(file_entries: list[tuple[str, str]]):
    """
    Load user-uploaded files into LlamaIndex Document objects with sanitized names.

    Each entry is (sanitized_display_name, temporary_file_path).
    """
    from llama_index.core import SimpleDirectoryReader

    all_docs = []
    for display_name, file_path in file_entries:
        reader = SimpleDirectoryReader(input_files=[file_path])
        docs = reader.load_data()
        for doc in docs:
            doc.metadata = dict(doc.metadata or {})
            doc.metadata["file_name"] = display_name
            # Drop server temporary paths so they never leak into citations
            doc.metadata.pop("file_path", None)
        all_docs.extend(docs)
    return all_docs


def build_session_index(documents):
    """
    Build an isolated in-memory VectorStoreIndex for a single user's uploaded docs.

    Keeps user uploads strictly scoped to their session (zero cross-user leakage
    and no writes to the shared ChromaDB collection).
    """
    from llama_index.core import VectorStoreIndex

    configure_settings()
    return VectorStoreIndex.from_documents(documents, show_progress=False)


def load_index():
    """
    Load an existing index from ChromaDB without re-ingesting documents.
    """
    from llama_index.core import VectorStoreIndex

    configure_settings()
    vector_store, _ = _get_chroma_vector_store()
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def get_or_load_index():
    """
    Return the cached VectorStoreIndex, loading from ChromaDB once per process.

    If AUTO_INGEST_ON_STARTUP is enabled and the collection is empty (for example,
    on a fresh Cloud Run container), documents in DATA_DIR are ingested automatically.
    """
    global _cached_index

    if _cached_index is not None:
        return _cached_index

    with _index_lock:
        if _cached_index is not None:
            return _cached_index

        configure_settings()
        count = get_collection_count()
        if count == 0:
            if AUTO_INGEST_ON_STARTUP:
                logger.info(
                    "Vector store '%s' is empty. Running automatic startup ingestion.",
                    CHROMA_COLLECTION,
                )
                _cached_index = ingest_documents()
                return _cached_index
            raise RuntimeError(
                f"Vector store '{CHROMA_COLLECTION}' is empty. "
                "Run 'python ingest.py' first or enable AUTO_INGEST_ON_STARTUP=true."
            )

        logger.info(
            "Loading existing ChromaDB collection '%s' (%d indexed chunks).",
            CHROMA_COLLECTION,
            count,
        )
        _cached_index = load_index()
        return _cached_index
