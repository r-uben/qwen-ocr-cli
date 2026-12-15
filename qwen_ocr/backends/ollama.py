"""Local Ollama backend — free, private, offline. Probe: daemon up + model pulled."""

from __future__ import annotations

import httpx

from qwen_ocr import config
from qwen_ocr.backends.base import Availability, Backend, extract_url_auth, redact_credentials


class OllamaBackend(Backend):
    name = "ollama"
    retry_on_5xx = True  # local and free: a re-sent request bills nothing

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = base_url or config.OLLAMA_URL
        self.model = model or config.OLLAMA_MODEL
        self._resolved_model: str | None = None  # concrete installed tag, set by probe

    def _endpoint(self) -> tuple[str, str | None, str]:
        # Send the concrete installed tag (e.g. "qwen3-vl:30b-a3b-instruct"), not a bare name:
        # Ollama 404s on an unresolvable model. Resolve lazily if not probed yet.
        if self._resolved_model is None:
            self.availability()
        model = self._resolved_model or self.model
        # Ollama's OpenAI-compatible endpoint ignores the key but one is required.
        return self.base_url, "ollama", model

    def _thinking_payload(self, enable_thinking: bool) -> dict:
        # Ollama does not read chat_template_kwargs; it gates reasoning on its own
        # top-level `think` key (issue #4).
        return {} if enable_thinking else {"think": False}

    def availability(self) -> Availability:
        # Ollama exposes /api/tags at the host root (not under /v1).
        root = self.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        clean_root, basic_auth, secrets = extract_url_auth(root)
        kwargs: dict = {"timeout": 3.0}
        if basic_auth is not None:
            kwargs["auth"] = basic_auth
        try:
            resp = httpx.get(f"{clean_root}/api/tags", **kwargs)
            resp.raise_for_status()
            models = resp.json().get("models", [])
        except Exception as exc:  # daemon down / unreachable / malformed response
            detail = redact_credentials(str(exc), secrets)
            return Availability(False, f"Ollama not reachable at {clean_root} ({detail})")

        names = [m.get("name", "") for m in models]
        # Require an exact match when a tag is specified (e.g. qwen3-vl:30b-a3b-instruct);
        # only fall back to the first tagged variant when the model name has no tag.
        match = next((n for n in names if n == self.model), None)
        if match is None and ":" not in self.model:
            match = next((n for n in names if n.split(":")[0] == self.model), None)
        if match:
            self._resolved_model = match
            return Availability(True)
        return Availability(
            False, f"model '{self.model}' not pulled (run: ollama pull {self.model})"
        )
