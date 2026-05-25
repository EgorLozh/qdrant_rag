import logging

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class RemoteEmbeddingClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self._base = settings.embedding_base_url.rstrip("/")
        self._health_url = f"{self._base}/health"
        self._embed_url = f"{self._base}/embed"
        self._embed_batch_url = f"{self._base}/embed/batch"
        self._batch_max = settings.embed_batch_max
        self._timeout = settings.embed_http_timeout_sec

    def embed_text(self, text: str) -> list[float]:
        response = self._client.post(
            self._embed_url,
            json={"text": text},
            timeout=self._timeout,
        )
        response.raise_for_status()
        return response.json()["embedding"]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self._batch_max):
            batch = texts[i : i + self._batch_max]
            logger.info(
                "embed/batch texts=%d batch_max=%d offset=%d",
                len(texts),
                self._batch_max,
                i,
            )
            response = self._client.post(
                self._embed_batch_url,
                json={"texts": batch},
                timeout=self._timeout,
            )
            response.raise_for_status()
            all_embeddings.extend(response.json()["embeddings"])
        return all_embeddings

    def ping(self) -> bool:
        try:
            response = self._client.get(self._health_url, timeout=5.0)
            if response.status_code != 200:
                return False
            return response.json().get("status") == "ok"
        except httpx.HTTPError:
            return False
