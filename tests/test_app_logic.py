"""Unit tests for configuration validation, security helpers, and RAG utilities."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rag_engine
from config import validate_config
from rag_engine import (
    extract_safe_source_name,
    get_gemini_model_candidates,
    is_retryable_llm_error,
    is_supported_file,
    sanitize_filename,
    validate_uploaded_file,
    verify_credentials,
)


def _valid_kwargs(**overrides):
    base = {
        "llm_provider": "ollama",
        "embedding_provider": "huggingface",
        "google_api_key": "",
        "openai_api_key": "",
        "ollama_base_url": "http://localhost:11434",
        "ollama_request_timeout": 120.0,
        "chunk_size": 512,
        "chunk_overlap": 50,
        "similarity_top_k": 3,
        "max_message_length": 4000,
        "chroma_collection": "rag_documents",
        "log_level": "INFO",
        "auth_username": "",
        "auth_password": "",
        "chainlit_auth_secret": "",
    }
    base.update(overrides)
    return base


class TestValidateConfig:
    def test_valid_local_config(self):
        validate_config(**_valid_kwargs())

    def test_valid_openai_config_with_auth(self):
        validate_config(
            **_valid_kwargs(
                llm_provider="openai",
                embedding_provider="openai",
                openai_api_key="sk-test-placeholder",
                auth_username="admin",
                auth_password="strong-password",
                chainlit_auth_secret="super-secret-value",
            )
        )

    def test_invalid_llm_provider_rejected(self):
        with pytest.raises(ValueError, match="Invalid LLM_PROVIDER"):
            validate_config(**_valid_kwargs(llm_provider="unknown"))

    def test_invalid_embedding_provider_rejected(self):
        with pytest.raises(ValueError, match="Invalid EMBEDDING_PROVIDER"):
            validate_config(**_valid_kwargs(embedding_provider="unknown"))

    def test_valid_gemini_free_tier_config(self):
        validate_config(
            **_valid_kwargs(
                llm_provider="gemini",
                embedding_provider="gemini",
                google_api_key="test-google-key",
            )
        )

    def test_gemini_requires_api_key(self):
        with pytest.raises(ValueError, match="GOOGLE_API_KEY is required"):
            validate_config(**_valid_kwargs(llm_provider="gemini", google_api_key=""))

    def test_openai_requires_api_key(self):
        with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
            validate_config(**_valid_kwargs(llm_provider="openai", openai_api_key=""))

    def test_invalid_ollama_url_rejected(self):
        with pytest.raises(ValueError, match="OLLAMA_BASE_URL"):
            validate_config(**_valid_kwargs(ollama_base_url="ftp://example.com"))

    def test_chunk_overlap_must_be_smaller_than_chunk_size(self):
        with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
            validate_config(**_valid_kwargs(chunk_size=100, chunk_overlap=100))

    def test_invalid_top_k_rejected(self):
        with pytest.raises(ValueError, match="SIMILARITY_TOP_K"):
            validate_config(**_valid_kwargs(similarity_top_k=0))

    def test_invalid_collection_name_rejected(self):
        with pytest.raises(ValueError, match="CHROMA_COLLECTION"):
            validate_config(**_valid_kwargs(chroma_collection="../bad"))

    def test_partial_auth_credentials_rejected(self):
        with pytest.raises(ValueError, match="AUTH_USERNAME and AUTH_PASSWORD"):
            validate_config(**_valid_kwargs(auth_username="admin", auth_password=""))

    def test_auth_requires_secret(self):
        with pytest.raises(ValueError, match="CHAINLIT_AUTH_SECRET"):
            validate_config(
                **_valid_kwargs(
                    auth_username="admin",
                    auth_password="pw",
                    chainlit_auth_secret="",
                )
            )


class TestRagHelpers:
    def test_supported_file_case_insensitive(self):
        assert is_supported_file("Report.PDF") is True
        assert is_supported_file("notes.MD") is True
        assert is_supported_file("script.py") is True
        assert is_supported_file("archive.exe") is False
        assert is_supported_file("no_extension") is False

    def test_extract_safe_source_name_strips_paths(self):
        seen: set[str] = set()
        assert (
            extract_safe_source_name(
                {"file_name": "/etc/secret/dir/guide.pdf", "page_label": "4"}, 0, seen
            )
            == "guide.pdf (p. 4)"
        )
        assert (
            extract_safe_source_name(
                {"file_name": r"C:\Users\dev\docs\guide.pdf", "page_label": "4"}, 1, seen
            )
            == "guide.pdf (p. 4) [2]"
        )

    def test_extract_safe_source_name_fallback(self):
        assert extract_safe_source_name(None, 2) == "Chunk 3"

    def test_verify_credentials(self):
        assert verify_credentials("alice", "s3cr3t", "alice", "s3cr3t") is True
        assert verify_credentials("alice", "wrong", "alice", "s3cr3t") is False
        assert verify_credentials("bob", "s3cr3t", "alice", "s3cr3t") is False
        assert verify_credentials("", "", "", "") is False

    def test_sanitize_filename(self):
        assert sanitize_filename("../../etc/passwd") == "passwd"
        assert sanitize_filename(r"C:\Users\me\notes.pdf") == "notes.pdf"

    def test_validate_uploaded_file(self, tmp_path):
        good = tmp_path / "notes.txt"
        good.write_text("hello world", encoding="utf-8")
        assert validate_uploaded_file("notes.txt", str(good), max_size_mb=10) == (
            True,
            "notes.txt",
        )
        assert validate_uploaded_file(
            r"..\..\notes.txt", str(good), max_size_mb=10
        ) == (True, "notes.txt")

        ok, msg = validate_uploaded_file(".env", str(good), max_size_mb=10)
        assert ok is False and "not allowed" in msg.lower()

        ok, msg = validate_uploaded_file("malware.exe", str(good), max_size_mb=10)
        assert ok is False and "unsupported" in msg.lower()

        empty = tmp_path / "empty.txt"
        empty.write_text("", encoding="utf-8")
        ok, msg = validate_uploaded_file("empty.txt", str(empty), max_size_mb=10)
        assert ok is False and "empty" in msg.lower()

    def test_index_lock_is_reentrant_no_deadlock(self):
        acquired = rag_engine._index_lock.acquire(timeout=1)
        assert acquired is True
        try:
            # Must succeed without deadlocking when nested (get_or_load_index -> ingest_documents)
            nested = rag_engine._index_lock.acquire(timeout=1)
            assert nested is True
            rag_engine._index_lock.release()
        finally:
            rag_engine._index_lock.release()

    def test_gemini_model_candidates_deduplicated(self):
        assert get_gemini_model_candidates(
            primary="gemini-flash-latest",
            fallbacks=["gemini-flash-latest", "gemini-flash-lite-latest", ""],
        ) == ["gemini-flash-latest", "gemini-flash-lite-latest"]

    def test_is_retryable_llm_error(self):
        assert is_retryable_llm_error(Exception("503 Service Unavailable")) is True
        assert is_retryable_llm_error(Exception("429 RESOURCE_EXHAUSTED")) is True
        assert is_retryable_llm_error(Exception("404 NOT_FOUND")) is True
        assert is_retryable_llm_error(Exception("401 Invalid API key")) is False
