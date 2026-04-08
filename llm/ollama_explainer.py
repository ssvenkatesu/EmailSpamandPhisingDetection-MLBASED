from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import requests


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "llama3.1"
    timeout_s: int = 25


class OllamaExplainerError(RuntimeError):
    pass


def explain_with_ollama(prompt: str, cfg: Optional[OllamaConfig] = None) -> str:
    base_url = cfg.base_url if cfg else os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = cfg.model if cfg else os.getenv("OLLAMA_MODEL", "llama3.1")
    timeout_s = cfg.timeout_s if cfg else int(os.getenv("OLLAMA_TIMEOUT_S", "25"))

    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 450},
    }

    try:
        r = requests.post(url, json=payload, timeout=timeout_s)
        if r.status_code >= 400:
            hint = ""
            if r.status_code == 404:
                hint = (
                    " (Model not found. Run `ollama list` to see installed models, then "
                    f"`ollama pull {model}` or set OLLAMA_MODEL to an installed model.)"
                )
            raise OllamaExplainerError(f"Ollama error {r.status_code}: {r.text[:500]}{hint}")
        data = r.json()
        text = (data.get("response") or "").strip()
        if not text:
            raise OllamaExplainerError("Empty response from Ollama")
        return text
    except requests.RequestException as e:
        raise OllamaExplainerError(f"Ollama request failed: {e}") from e

