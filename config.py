"""
config.py — Centralized, validated configuration loader.

All settings are loaded from a .env file (or environment variables).
No secrets or hardcoded credentials exist anywhere in the project.
"""

import os
import re
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

VALID_LLM_PROVIDERS = frozenset({"openai", "ollama", "gemini"})
VALID_EMBEDDING_PROVIDERS = frozenset({"openai", "huggingface", "gemini"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
COLLECTION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


def _get_int(name: str, default: int) -> int:
    """Parse an integer environment variable with a clear error message."""
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got '{raw}'.") from exc


def _get_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name, str(default)).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got '{raw}'.")


# ── Provider Toggles ──────────────────────────────────────────────
# Set to "gemini" (free tier), "openai", or "ollama" (local)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower().strip()
# Set to "gemini" (free tier), "openai", or "huggingface" (local)
EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower().strip()

# ── Google Gemini (Free Tier via Google AI Studio) ────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
GEMINI_FALLBACK_MODELS: list[str] = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-2.5-flash"
    ).split(",")
    if m.strip()
]
GEMINI_EMBEDDING_MODEL: str = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
).strip()

# ── OpenAI ────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o").strip()
OPENAI_EMBEDDING_MODEL: str = os.getenv(
    "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
).strip()

# ── Ollama ────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
OLLAMA_REQUEST_TIMEOUT: float = float(
    os.getenv("OLLAMA_REQUEST_TIMEOUT", "120.0").strip()
)

# ── HuggingFace Embeddings ───────────────────────────────────────
HF_EMBEDDING_MODEL: str = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()

# ── Chunking & Retrieval ─────────────────────────────────────────
CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 512)
CHUNK_OVERLAP: int = _get_int("CHUNK_OVERLAP", 50)
SIMILARITY_TOP_K: int = _get_int("SIMILARITY_TOP_K", 3)

# ── Runtime & Safety Limits ──────────────────────────────────────
MAX_MESSAGE_LENGTH: int = _get_int("MAX_MESSAGE_LENGTH", 4000)
MAX_UPLOAD_FILES: int = _get_int("MAX_UPLOAD_FILES", 5)
MAX_UPLOAD_MB: int = _get_int("MAX_UPLOAD_MB", 10)
STARTUP_TIMEOUT_SECONDS: int = _get_int("STARTUP_TIMEOUT_SECONDS", 90)
AUTO_INGEST_ON_STARTUP: bool = _get_bool("AUTO_INGEST_ON_STARTUP", True)
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper().strip()

# ── Optional Authentication (recommended for public deployments) ──
AUTH_USERNAME: str = os.getenv("AUTH_USERNAME", "").strip()
AUTH_PASSWORD: str = os.getenv("AUTH_PASSWORD", "")
CHAINLIT_AUTH_SECRET: str = os.getenv("CHAINLIT_AUTH_SECRET", "").strip()
AUTH_ENABLED: bool = bool(AUTH_USERNAME or AUTH_PASSWORD)

# ── Paths ────────────────────────────────────────────────────────
DATA_DIR: str = os.getenv("DATA_DIR", "./data").strip()
CHROMA_DB_DIR: str = os.getenv("CHROMA_DB_DIR", "./chroma_db").strip()
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "rag_documents").strip()


def validate_config(
    *,
    llm_provider: str = LLM_PROVIDER,
    embedding_provider: str = EMBEDDING_PROVIDER,
    google_api_key: str = GOOGLE_API_KEY,
    openai_api_key: str = OPENAI_API_KEY,
    ollama_base_url: str = OLLAMA_BASE_URL,
    ollama_request_timeout: float = OLLAMA_REQUEST_TIMEOUT,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    similarity_top_k: int = SIMILARITY_TOP_K,
    max_message_length: int = MAX_MESSAGE_LENGTH,
    max_upload_files: int = MAX_UPLOAD_FILES,
    max_upload_mb: int = MAX_UPLOAD_MB,
    startup_timeout_seconds: int = STARTUP_TIMEOUT_SECONDS,
    chroma_collection: str = CHROMA_COLLECTION,
    log_level: str = LOG_LEVEL,
    auth_username: str = AUTH_USERNAME,
    auth_password: str = AUTH_PASSWORD,
    chainlit_auth_secret: str = CHAINLIT_AUTH_SECRET,
) -> None:
    """Validate configuration values and fail fast on invalid settings."""
    if llm_provider not in VALID_LLM_PROVIDERS:
        raise ValueError(
            f"Invalid LLM_PROVIDER '{llm_provider}'. "
            f"Expected one of: {sorted(VALID_LLM_PROVIDERS)}."
        )

    if embedding_provider not in VALID_EMBEDDING_PROVIDERS:
        raise ValueError(
            f"Invalid EMBEDDING_PROVIDER '{embedding_provider}'. "
            f"Expected one of: {sorted(VALID_EMBEDDING_PROVIDERS)}."
        )

    if (llm_provider == "gemini" or embedding_provider == "gemini") and not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is required when LLM_PROVIDER or EMBEDDING_PROVIDER is 'gemini'. "
            "Get a free key at https://aistudio.google.com/app/apikey"
        )

    if (llm_provider == "openai" or embedding_provider == "openai") and not openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is required when LLM_PROVIDER or EMBEDDING_PROVIDER is 'openai'."
        )

    if llm_provider == "ollama":
        parsed = urlparse(ollama_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"OLLAMA_BASE_URL must be a valid http(s) URL, got '{ollama_base_url}'."
            )
        if ollama_request_timeout <= 0:
            raise ValueError("OLLAMA_REQUEST_TIMEOUT must be greater than 0.")

    if chunk_size <= 0:
        raise ValueError(f"CHUNK_SIZE must be positive, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE ({chunk_size}), "
            f"got {chunk_overlap}."
        )
    if similarity_top_k < 1 or similarity_top_k > 20:
        raise ValueError(
            f"SIMILARITY_TOP_K must be between 1 and 20, got {similarity_top_k}."
        )
    if max_message_length < 1:
        raise ValueError(
            f"MAX_MESSAGE_LENGTH must be positive, got {max_message_length}."
        )
    if max_upload_files < 1 or max_upload_files > 20:
        raise ValueError(
            f"MAX_UPLOAD_FILES must be between 1 and 20, got {max_upload_files}."
        )
    if max_upload_mb < 1 or max_upload_mb > 100:
        raise ValueError(
            f"MAX_UPLOAD_MB must be between 1 and 100, got {max_upload_mb}."
        )
    if startup_timeout_seconds < 5:
        raise ValueError(
            f"STARTUP_TIMEOUT_SECONDS must be >= 5, got {startup_timeout_seconds}."
        )

    if not COLLECTION_NAME_RE.match(chroma_collection):
        raise ValueError(
            "CHROMA_COLLECTION must be 3-63 characters using letters, numbers, "
            "dots, underscores, or hyphens, starting and ending with an alphanumeric character."
        )

    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid LOG_LEVEL '{log_level}'. "
            f"Expected one of: {sorted(VALID_LOG_LEVELS)}."
        )

    if bool(auth_username) != bool(auth_password):
        raise ValueError(
            "Both AUTH_USERNAME and AUTH_PASSWORD must be set together to enable login."
        )
    if auth_username and auth_password and not chainlit_auth_secret:
        raise ValueError(
            "CHAINLIT_AUTH_SECRET is required when AUTH_USERNAME/AUTH_PASSWORD are enabled. "
            "Generate one with: chainlit create-secret"
        )
