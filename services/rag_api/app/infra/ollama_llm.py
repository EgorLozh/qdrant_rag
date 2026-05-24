import httpx

from app.config import settings


class OllamaLLMClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self._base = settings.ollama_base_url.rstrip("/")
        self._model = settings.ollama_model

    def complete(self, prompt: str) -> str:
        response = self._client.post(
            f"{self._base}/api/generate",
            json={
                "model": self._model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=300.0,
        )
        response.raise_for_status()
        return response.json()["response"]

    def ping(self) -> bool:
        try:
            response = self._client.get(f"{self._base}/api/tags", timeout=5.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False
