"""Gemini API integration (google-genai SDK).

Public interface:
    - LLMError(user_message)          user-facing, never contains the API key
    - LLMService(api_key=None, model=None)
        .generate(prompt, system_instruction=None, json_mode=False, temperature=0.1) -> str

The API key is read from the environment (.env) only.
"""
from __future__ import annotations

import time

from config.settings import settings


class LLMError(Exception):
    """Carries a message that is safe to show to the user."""


class LLMService:
    MAX_RETRIES = 4          # attempts per model
    BACKOFF_SECONDS = (2, 5, 10)  # waits between attempts (overload spikes need longer than 1-2s)

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 fallback_model: str | None = None):
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model = model or settings.gemini_model
        fb = settings.gemini_fallback_model if fallback_model is None else fallback_model
        self.fallback_model = fb if fb and fb != self.model else None
        if not self.api_key:
            raise LLMError(
                "Gemini API key is missing. Copy .env.example to .env and set "
                "GEMINI_API_KEY, then restart the app."
            )
        try:
            from google import genai
            from google.genai import types

            self._types = types
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000),
            )
        except Exception as exc:
            raise LLMError("Could not initialise the Gemini client.") from exc

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        if not prompt or not prompt.strip():
            raise LLMError("Cannot send an empty prompt to the model.")

        config = self._types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )

        models = [self.model] + ([self.fallback_model] if self.fallback_model else [])
        last_user_msg = "The AI service failed. Please try again."
        for model in models:
            for attempt in range(self.MAX_RETRIES):
                try:
                    resp = self._client.models.generate_content(
                        model=model, contents=prompt, config=config
                    )
                    text = (resp.text or "").strip()
                    if not text:
                        raise LLMError(
                            "The model returned an empty response (it may have been "
                            "blocked by a safety filter). Try rephrasing."
                        )
                    return text
                except LLMError:
                    raise
                except Exception as exc:  # classify SDK/network errors
                    kind, msg = self._classify(exc)
                    last_user_msg = msg
                    if kind == "fatal":
                        # A bad key/request is fatal for every model; a missing
                        # fallback model should not hide the main model's result.
                        if model == self.model or "API key" in msg:
                            raise LLMError(msg) from None
                        break
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.BACKOFF_SECONDS[min(attempt, len(self.BACKOFF_SECONDS) - 1)])
            # this model is exhausted -> loop continues with the fallback model
        raise LLMError(last_user_msg)

    @staticmethod
    def _classify(exc: Exception) -> tuple[str, str]:
        code = getattr(exc, "code", None)
        text = str(exc).lower()
        if code in (401, 403) or "api key not valid" in text or "api_key_invalid" in text:
            return "fatal", (
                "The Gemini API key was rejected. Check GEMINI_API_KEY in your .env file."
            )
        if code == 404:
            return "fatal", (
                f"The Gemini model was not found. Check GEMINI_MODEL in your .env file."
            )
        if code == 400:
            return "fatal", "The request was rejected by the Gemini API (invalid request)."
        if code == 503 or "unavailable" in text or "high demand" in text:
            return "retry", (
                "The Gemini service is temporarily overloaded. Please try again in a minute."
            )
        if code == 429 or "resource_exhausted" in text or "quota" in text:
            return "retry", (
                "Gemini rate limit or quota reached. Please wait a moment and try again."
            )
        if "timeout" in text or "timed out" in text or "deadline" in text:
            return "retry", "The AI service timed out. Please try again."
        if isinstance(code, int) and code >= 500:
            return "retry", "The Gemini service is temporarily unavailable. Please try again."
        return "retry", "Could not reach the Gemini service. Check your internet connection."
