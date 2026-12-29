import json
import logging
import mimetypes
import os
import time
from typing import Any
from urllib import error, request

from openai import OpenAI

log = logging.getLogger("llm")

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _clean(value: str | None, default: str = "") -> str:
    raw = value if value is not None else default
    return raw.strip().strip('"').strip("'").replace("\r", "").replace("\n", "").strip()


REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "gemma": ("gemini", _clean(os.getenv("PRESET_GEMMA_MODEL"), "gemini-2.5-flash")),
    "opus": ("gemini", _clean(os.getenv("PRESET_OPUS_MODEL"), "gemini-2.5-pro")),
    "gpt": ("gemini", _clean(os.getenv("PRESET_GPT_MODEL"), "gemini-2.5-flash-lite")),
}


class LLMRouter:
    """Маршрутизатор для Gemini (Google AI Studio) и OpenAI-совместимых API."""

    def __init__(self) -> None:
        providers_raw = os.getenv("LLM_PROVIDERS_JSON", "").strip()
        if providers_raw:
            parsed: dict[str, dict[str, str]] = json.loads(providers_raw)
            self.providers: dict[str, dict[str, str]] = {
                name.strip(): {
                    "base_url": _clean(cfg.get("base_url")),
                    "api_key": _clean(cfg.get("api_key")),
                    "default_model": _clean(cfg.get("default_model")),
                }
                for name, cfg in parsed.items()
            }
        else:
            gemini_key = _clean(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            self.providers = {
                "gemini": {
                    "base_url": _clean(os.getenv("GEMINI_BASE_URL"), GEMINI_OPENAI_BASE_URL),
                    "api_key": gemini_key,
                    "default_model": _clean(os.getenv("GEMINI_MODEL"), "gemini-2.5-flash"),
                }
            }
            if _clean(os.getenv("NOTEFY_API_KEY")):
                self.providers["notefy"] = {
                    "base_url": _clean(os.getenv("NOTEFY_BASE_URL"), "https://ai.notefy.ru/v1"),
                    "api_key": _clean(os.getenv("NOTEFY_API_KEY")),
                    "default_model": _clean(os.getenv("NOTEFY_MODEL"), "gemini-3.1-flash-lite"),
                }
            if _clean(os.getenv("OPENAI_API_KEY")):
                self.providers["openai"] = {
                    "base_url": _clean(os.getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1"),
                    "api_key": _clean(os.environ["OPENAI_API_KEY"]),
                    "default_model": _clean(os.getenv("OPENAI_MODEL"), "gpt-4o-mini"),
                }
            if _clean(os.getenv("OPENROUTER_API_KEY")):
                self.providers["openrouter"] = {
                    "base_url": _clean(os.getenv("OPENROUTER_BASE_URL"), "https://openrouter.ai/api/v1"),
                    "api_key": _clean(os.environ["OPENROUTER_API_KEY"]),
                    "default_model": _clean(os.getenv("OPENROUTER_MODEL"), "openai/gpt-4o-mini"),
                }

        for name, cfg in self.providers.items():
            if not cfg["api_key"]:
                log.warning(
                    "Провайдер '%s' без API-ключа — чат через него падёт с ошибкой.", name
                )

        self._clients: dict[str, OpenAI] = {}

    def list_providers(self) -> list[str]:
        return [p for p in self.providers if self.providers[p]["api_key"]]

    def list_presets(self) -> dict[str, tuple[str, str]]:
        return dict(MODEL_PRESETS)

    def resolve_preset(self, key: str) -> tuple[str, str] | None:
        return MODEL_PRESETS.get(key.strip().lower())

    def _client(self, provider: str) -> OpenAI:
        if provider not in self.providers:
            raise ValueError(
                f"Неизвестный провайдер: '{provider}'. Доступны: {', '.join(self.list_providers())}"
            )
        cfg = self.providers[provider]
        base_url = _clean(cfg.get("base_url"))
        api_key = _clean(cfg.get("api_key"))
        if not base_url:
            raise ValueError(f"Для провайдера '{provider}' не задан base_url.")
        if not api_key:
            raise ValueError(f"Для провайдера '{provider}' не задан API-ключ.")
        if provider not in self._clients:
            self._clients[provider] = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=REQUEST_TIMEOUT,
                max_retries=1,
            )
        return self._clients[provider]

    def chat(
        self,
        provider: str,
        model: str | None,
        system_prompt: str,
        history: list[dict[str, str]],
        user_text: str,
    ) -> str:
        if provider not in self.providers:
            raise ValueError(
                f"Неизвестный провайдер: '{provider}'. Доступны: {', '.join(self.list_providers())}"
            )
        cfg = self.providers[provider]
        use_model = _clean(model) or _clean(cfg.get("default_model"), "gemini-2.5-flash")
        client = self._client(provider)

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        log.info("LLM запрос: provider=%s model=%s msgs=%s", provider, use_model, len(messages))
        resp = client.chat.completions.create(model=use_model, messages=messages)
        return (resp.choices[0].message.content or "").strip()

    def ping_provider(self, provider: str, model: str | None = None) -> tuple[bool, float, str]:
        start = time.monotonic()
        try:
            cfg = self.providers[provider]
            use_model = _clean(model) or _clean(cfg.get("default_model"), "gemini-2.5-flash")
            client = self._client(provider)
            resp = client.chat.completions.create(
                model=use_model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=16,
            )
            elapsed_ms = (time.monotonic() - start) * 1000
            content = (resp.choices[0].message.content or "").strip()
            return True, elapsed_ms, content or "ok"
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            return False, elapsed_ms, str(exc)

    def _transcribe_gemini_native(self, file_path: str, model: str) -> str:
        api_key = _clean(self.providers.get("gemini", {}).get("api_key"))
        if not api_key:
            raise RuntimeError("Для расшифровки ГС через Gemini задайте GEMINI_API_KEY.")

        mime_type = mimetypes.guess_type(file_path)[0] or "audio/ogg"
        import base64

        with open(file_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("ascii")

        url = f"{GEMINI_NATIVE_BASE_URL}/models/{model}:generateContent?key={api_key}"
        payload = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {"text": "Расшифруй аудио дословно на языке речи. Верни только текст."},
                            {"inline_data": {"mime_type": mime_type, "data": audio_b64}},
                        ]
                    }
                ]
            }
        ).encode("utf-8")

        req = request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini STT HTTP {exc.code}: {body[:200]}") from exc

        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        return " ".join(p.get("text", "") for p in parts if p.get("text")).strip()

    def transcribe_audio(self, file_path: str, provider: str | None = None) -> str:
        stt_provider = (
            _clean(provider)
            or _clean(os.getenv("STT_PROVIDER"))
            or ("gemini" if "gemini" in self.providers and self.providers["gemini"]["api_key"] else "")
        )
        if stt_provider == "gemini":
            stt_model = _clean(os.getenv("STT_MODEL"), "gemini-2.5-flash")
            return self._transcribe_gemini_native(file_path, stt_model)

        if not stt_provider or stt_provider not in self.providers:
            available = ", ".join(self.list_providers()) or "нет"
            raise RuntimeError(
                f"STT-провайдер '{stt_provider or '(не задан)'}' не настроен. Доступны: {available}"
            )
        client = self._client(stt_provider)
        stt_model = _clean(os.getenv("STT_MODEL"), "whisper-1")
        with open(file_path, "rb") as audio_file:
            res = client.audio.transcriptions.create(model=stt_model, file=audio_file)
        return (getattr(res, "text", "") or "").strip()

