"""Embedding provider for pgvector RAG using Google Gemini API with local test fallback."""

import hashlib
import math
import re

from src.config import get_settings

TOKEN_RE = re.compile(r"[a-z0-9]+")


def deterministic_local_embedding(text: str, dim: int = 768) -> list[float]:
    """Produce a normalized deterministic bag-of-tokens projection for offline tests."""
    vec = [0.0] * dim
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_texts(texts: list[str], use_live_api: bool = True) -> tuple[list[list[float]], str]:
    """Generate 768-dim embeddings via Google Gemini API or deterministic fallback.

    Returns `(embeddings, provider_label)`.
    """
    if not texts:
        return [], "none"

    settings = get_settings()
    if use_live_api and settings.gemini_api_key and not settings.gemini_api_key.startswith("your_"):
        from google import genai
        from google.genai import types

        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            response = client.models.embed_content(
                model=settings.gemini_embed_model,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=settings.embedding_dim),
            )
            vectors = [list(e.values) for e in response.embeddings]
            return vectors, f"gemini:{settings.gemini_embed_model}"
        except Exception:
            pass

    vectors = [deterministic_local_embedding(t, dim=settings.embedding_dim) for t in texts]
    return vectors, "deterministic_local"
