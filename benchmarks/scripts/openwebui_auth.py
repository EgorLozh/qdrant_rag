"""Доступ к OpenWebUI: HTTP Basic Auth (шлюз) + OPENWEBUI_API_KEY (API)."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from scripts.config import env, openwebui_timeout


class OpenWebUIAuthError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenWebUISession:
    """Параметры доступа к инстансу OpenWebUI."""

    basic_auth: httpx.BasicAuth | None
    bearer_token: str

    def auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}

        api_key_header = env("OPENWEBUI_API_KEY_HEADER", "").strip()
        if self.basic_auth and api_key_header:
            headers[api_key_header] = self.bearer_token
            return headers

        # Basic Auth занимает Authorization — JWT передаём через cookie
        if self.basic_auth and self.bearer_token.startswith("eyJ"):
            headers["Cookie"] = f"token={self.bearer_token}"
            return headers

        headers["Authorization"] = f"Bearer {self.bearer_token}"
        return headers


def _basic_auth_from_env() -> httpx.BasicAuth | None:
    user = (
        env("OPENWEBUI_BASIC_AUTH_USER", "").strip()
        or env("OPENWEBUI_HTTP_USER", "").strip()
    )
    password = env("OPENWEBUI_BASIC_AUTH_PASSWORD", "") or env("OPENWEBUI_HTTP_PASSWORD", "")
    if user and password:
        return httpx.BasicAuth(user, password)
    return None


def build_openwebui_session(*, client: httpx.Client | None = None) -> OpenWebUISession:
    """
    Два уровня доступа (оба нужны для ai.feedmerdev.ru):
    1. OPENWEBUI_BASIC_AUTH_USER/PASSWORD — вход на https://host/ (шлюз nginx/Traefik)
    2. OPENWEBUI_API_KEY — Bearer/cookie для API OpenWebUI
    """
    basic = _basic_auth_from_env()
    token = env("OPENWEBUI_API_KEY", "").strip()
    if not token:
        raise OpenWebUIAuthError(
            "Задайте OPENWEBUI_API_KEY в benchmark.env (Settings → Account → API Keys)"
        )
    if not basic:
        raise OpenWebUIAuthError(
            "Задайте OPENWEBUI_BASIC_AUTH_USER + OPENWEBUI_BASIC_AUTH_PASSWORD "
            "(логин/пароль для https://ai.feedmerdev.ru/) в benchmark.env"
        )
    return OpenWebUISession(basic_auth=basic, bearer_token=token)


def create_openwebui_client(
    session: OpenWebUISession, *, timeout: float | None = None
) -> httpx.Client:
    return httpx.Client(auth=session.basic_auth, timeout=timeout or openwebui_timeout())


def validate_openwebui_session(base_url: str, session: OpenWebUISession) -> None:
    """Проверка: шлюз (Basic Auth) и API key."""
    base_url = base_url.rstrip("/")
    headers = session.auth_headers()
    with create_openwebui_client(session, timeout=30) as client:
        health = client.get(f"{base_url}/health")
        if health.status_code == 401:
            raise OpenWebUIAuthError(
                "401 на /health — проверьте OPENWEBUI_BASIC_AUTH_USER/PASSWORD (доступ к сайту)"
            )
        if health.status_code >= 400:
            raise OpenWebUIAuthError(f"OpenWebUI /health → HTTP {health.status_code}")

        for path in ("/api/models", "/api/v1/models"):
            resp = client.get(f"{base_url}{path}", headers=headers)
            if resp.status_code == 200:
                return
            if resp.status_code == 401:
                raise OpenWebUIAuthError(
                    "401 на API — проверьте OPENWEBUI_API_KEY (Settings → Account → API Keys)"
                )
        raise OpenWebUIAuthError(f"OpenWebUI API недоступен: HTTP {resp.status_code}")
