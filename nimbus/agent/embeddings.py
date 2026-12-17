import asyncio
import hashlib
import math
import os
import time
from functools import lru_cache

from fastembed import TextEmbedding

from nimbus.core.config import env_settings, get_cfg


@lru_cache(maxsize=1)
def get_local_model() -> TextEmbedding:
    model_name = get_cfg()["model"]["embedding"]["model"]
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "/root/.cache/fastembed")

    for attempt in range(1, 4):
        try:
            return TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        except Exception as exc:
            if attempt == 3:
                raise
            print(
                f"[Attempt {attempt}/3] Failed to download embedding model: {exc}. Retrying in 5s..."
            )
            time.sleep(5)


def _deterministic_mock_embedding(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = text.lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 1.0 if (h // dim) % 2 == 0 else -1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


async def get_embeddings(texts: list[str]) -> list[list[float]]:
    dim = get_cfg()["model"]["embedding"]["dim"]
    if env_settings.embedding_mode == "mock":
        return [_deterministic_mock_embedding(t, dim) for t in texts]

    model = get_local_model()
    embeddings = await asyncio.to_thread(lambda: list(model.embed(texts)))
    return [emb.tolist() for emb in embeddings]
