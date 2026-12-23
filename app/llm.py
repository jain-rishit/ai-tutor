"""All model I/O lives here. The rest of the app works with NumPy and strings."""

import re
import zlib

import httpx
import numpy as np

from . import config as C


class ModelError(RuntimeError):
    pass


def _request(endpoint, model, **payload):
    try:
        response = httpx.post(
            f"{C.OLLAMA_URL}/api/{endpoint}",
            json={"model": model, **payload},
            timeout=httpx.Timeout(180, connect=5),
            trust_env=False,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise ModelError(
                f"Model missing. Run ollama pull {model} and retry."
            ) from exc
        raise ModelError(
            f"Ollama could not run {model}. Check the local server."
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelError(
            "Ollama is unavailable or timed out. Start Ollama and retry."
        ) from exc


def _fake(text):
    vector = np.zeros(512, dtype=np.float32)
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vector[zlib.crc32(word.encode()) % len(vector)] += 1
    return vector


def embed(texts: list[str], *, query=False) -> np.ndarray:
    """Nomic uses different prefixes for search queries and index entries."""
    prefix = "search_query: " if query else "search_document: "
    batches = []
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        if C.FAKE_MODELS:
            matrix = np.stack([_fake(t) for t in batch])
        else:
            result = _request("embed", C.EMBED_MODEL, input=[prefix + t for t in batch])
            try:
                matrix = np.asarray(result["embeddings"], dtype=np.float32)
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelError("Invalid embedding response from Ollama.") from exc
            if (
                matrix.ndim != 2
                or len(matrix) != len(batch)
                or not matrix.shape[1]
                or not np.isfinite(matrix).all()
            ):
                raise ModelError("Invalid embedding shape or values from Ollama.")
        lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
        batches.append(matrix / np.maximum(lengths, 1e-12))
    return np.vstack(batches)


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[Test mode] " + user.splitlines()[2][:260]
    result = _request(
        "chat",
        C.CHAT_MODEL,
        stream=False,
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 220, "seed": 42},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    try:
        answer = result["message"]["content"].strip()
    except (KeyError, TypeError, AttributeError) as exc:
        raise ModelError("Invalid chat response from Ollama.") from exc
    if not answer:
        raise ModelError("The local model returned no text. Try again.")
    return answer
