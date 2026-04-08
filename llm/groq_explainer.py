from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import requests


@dataclass(frozen=True)
class GroqConfig:
    api_key: str
    model: str = "llama-3.1-8b-instant"
    base_url: str = "https://api.groq.com/openai/v1"
    timeout_s: int = 20


class GroqExplainerError(RuntimeError):
    pass


def explain_with_groq(prompt: str, cfg: Optional[GroqConfig] = None) -> str:
    api_key = (cfg.api_key if cfg else os.getenv("GROQ_API_KEY", "")).strip()
    if not api_key:
        raise GroqExplainerError("Missing GROQ_API_KEY")

    model = cfg.model if cfg else os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    base_url = cfg.base_url if cfg else os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    timeout_s = cfg.timeout_s if cfg else int(os.getenv("GROQ_TIMEOUT_S", "20"))

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You explain ML classifications for emails. "
                    "Do NOT change the class. Do NOT output rules for classification. "
                    "Only provide clear, user-friendly explanations and indicators."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 450,
    }

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        if r.status_code >= 400:
            raise GroqExplainerError(f"Groq error {r.status_code}: {r.text[:500]}")
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.RequestException as e:
        raise GroqExplainerError(f"Groq request failed: {e}") from e

