"""Self-hosted vLLM backend (e.g. Bocconi HPC) — free, powerful. Probe: server reachable."""

from __future__ import annotations

import os

import httpx

from qwen_ocr import config
from qwen_ocr.backends.base import Availability, Backend, extract_url_auth, redact_credentials


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url if base_url is not None else config.VLLM_URL
        self.model = model or config.VLLM_MODEL
        self.api_key = (
            api_key if api_key is not None else (os.environ.get("VLLM_API_KEY", "").strip() or None)
        )

    def _endpoint(self) -> tuple[str, str | None, str]:
        return self.base_url, self.api_key, self.model

    def availability(self) -> Availability:
        if not self.base_url:
            return Availability(False, "VLLM_BASE_URL not set")
        clean_base, basic_auth, url_secrets = extract_url_auth(self.base_url.rstrip("/"))
        secrets = (self.api_key or "",) + url_secrets
        kwargs: dict = {"timeout": 3.0}
        if basic_auth is not None:
            kwargs["auth"] = basic_auth
        if self.api_key:
            kwargs["headers"] = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = httpx.get(f"{clean_base}/models", **kwargs)
            resp.raise_for_status()
        except Exception as exc:
            detail = redact_credentials(str(exc), secrets)
            return Availability(False, f"vLLM not reachable at {clean_base} ({detail})")
        return Availability(True)
