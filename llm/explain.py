from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from llm.groq_explainer import GroqExplainerError, explain_with_groq
from llm.ollama_explainer import OllamaExplainerError, explain_with_ollama


@dataclass(frozen=True)
class ExplanationResult:
    explanation: str
    provider: str  # "groq" | "ollama" | "none"
    error: Optional[str] = None


def build_explanation_prompt(email_text: str, predicted_class: str, confidence: float) -> str:
    conf_pct = confidence * 100.0
    return (
        f"An email has been classified as {predicted_class} with confidence {conf_pct:.1f}%.\n\n"
        "Explain why this email is likely that class.\n"
        "Highlight possible phishing or spam indicators in simple terms.\n"
        "If the class is SAFE, explain why it seems normal/benign.\n"
        "Do not propose changing the class.\n\n"
        "Email:\n"
        f"{email_text}\n"
    )


def explain_email(email_text: str, predicted_class: str, confidence: float) -> ExplanationResult:
    prompt = build_explanation_prompt(email_text, predicted_class, confidence)

    try:
        return ExplanationResult(explanation=explain_with_groq(prompt), provider="groq")
    except GroqExplainerError as e_groq:
        try:
            return ExplanationResult(explanation=explain_with_ollama(prompt), provider="ollama", error=str(e_groq))
        except OllamaExplainerError as e_ollama:
            return ExplanationResult(
                explanation="LLM explanation unavailable (Groq and Ollama failed).",
                provider="none",
                error=f"Groq: {e_groq}; Ollama: {e_ollama}",
            )

