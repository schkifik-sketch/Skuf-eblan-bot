import base64
import json
import logging
import mimetypes
import os
import time
from typing import Any
from urllib import error, request
from urllib.parse import quote

from openai import OpenAI

log = logging.getLogger("llm")

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
LEGACY_GEMINI_MODEL = "gemini-2.5-flash"


def _clean(value: Any, default: str = "") -> str:
    raw = default if value is None else str(value)
    cleaned = raw.strip().strip('"').strip("'").replace("\r", "").replace("\n", "").strip()
    return cleaned or default.strip()


try:
    REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
except ValueError:
    REQUEST_TIMEOUT = 120.0


MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "gemma": ("gemini", _clean(os.getenv("PRESET_GEMMA_MODEL"), DEFAULT_GEMINI_MODEL)),
    "opus": ("gemini", _clean(os.getenv("PRESET_OPUS_MODEL"), DEFAULT_GEMINI_MODEL)),
    "gpt": ("gemini", _clean(os.getenv("PRESET_GPT_MODEL"), DEFAULT_GEMINI_MODEL)),
}


class LLMRouter:
    """Route chat and STT requests to Gemini or an OpenAI-compatible API."""

    def __init__(self) -> None:
        providers_raw = os.getenv("LLM_PROVIDERS_JSON", "").strip()
        if providers_raw:
            try:
                parsed = json.loads(providers_raw)
            except json.JSONDecodeError:
                raise ValueError("LLM_PROVIDERS_JSON должен быть корректным JSON") from None
            if not isinstance(parsed, dict):
                raise ValueError("LLM_PROVIDERS_JSON должен быть объектом JSON")

            self.providers: dict[str, dict[str, Any]] = {}
            for name, cfg in parsed.items():
                if not isinstance(cfg, dict):
                    raise ValueError(f"Конфигурация провайдера '{name}' должна быть объектом")
                transport = _clean(
                    cfg.get("transport") or cfg.get("api_style"), "openai"
                ).lower()
                if transport not in {"native", "openai"}:
                    transport = "openai"
                default_base = (
                    GEMINI_NATIVE_BASE_URL if transport == "native" else GEMINI_OPENAI_BASE_URL
                )
                self.providers[str(name).strip()] = {
                    "base_url": _clean(cfg.get("base_url"), default_base),
                    "api_key": _clean(cfg.get("api_key")),
                    "default_model": _clean(cfg.get("default_model")),
                    "transport": transport,
                }
        else:
            gemini_key = _clean(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            gemini_transport = _clean(os.getenv("GEMINI_TRANSPORT"), "native").lower()
            if gemini_transport not in {"native", "openai"}:
                log.warning("Неизвестный GEMINI_TRANSPORT; используется native API")
                gemini_transport = "native"

            if gemini_transport == "native":
                gemini_base_url = _clean(
                    os.getenv("GEMINI_NATIVE_BASE_URL") or os.getenv("GEMINI_BASE_URL"),
                    GEMINI_NATIVE_BASE_URL,
                )
            else:
                gemini_base_url = _clean(
                    os.getenv("GEMINI_BASE_URL"), GEMINI_OPENAI_BASE_URL
                )
            # Старые конфигурации часто задают GEMINI_BASE_URL с /openai/.
            # Не ломаем их, но по умолчанию используем более простой native API.
            if not os.getenv("GEMINI_TRANSPORT") and "openai" in gemini_base_url.lower():
                gemini_transport = "openai"

            self.providers = {
                "gemini": {
                    "base_url": gemini_base_url,
                    "api_key": gemini_key,
                    "default_model": _clean(
                        os.getenv("GEMINI_MODEL"), DEFAULT_GEMINI_MODEL
                    ),
                    "transport": gemini_transport,
                }
            }
            if _clean(os.getenv("NOTEFY_API_KEY")):
                self.providers["notefy"] = {
                    "base_url": _clean(
                        os.getenv("NOTEFY_BASE_URL"), "https://ai.notefy.ru/v1"
                    ),
                    "api_key": _clean(os.getenv("NOTEFY_API_KEY")),
                    "default_model": _clean(
                        os.getenv("NOTEFY_MODEL"), "gemini-3.1-flash-lite"
                    ),
                    "transport": "openai",
                }
            if _clean(os.getenv("OPENAI_API_KEY")):
                self.providers["openai"] = {
                    "base_url": _clean(
                        os.getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1"
                    ),
                    "api_key": _clean(os.getenv("OPENAI_API_KEY")),
                    "default_model": _clean(os.getenv("OPENAI_MODEL"), "gpt-4o-mini"),
                    "transport": "openai",
                }
            if _clean(os.getenv("OPENROUTER_API_KEY")):
                self.providers["openrouter"] = {
                    "base_url": _clean(
                        os.getenv("OPENROUTER_BASE_URL"), "https://openrouter.ai/api/v1"
                    ),
                    "api_key": _clean(os.getenv("OPENROUTER_API_KEY")),
                    "default_model": _clean(
                        os.getenv("OPENROUTER_MODEL"), "openai/gpt-4o-mini"
                    ),
                    "transport": "openai",
                }

        for name, cfg in self.providers.items():
            if not cfg.get("api_key"):
                log.warning(
                    "Провайдер '%s' без API-ключа — чат через него падёт с ошибкой.", name
                )

        self._clients: dict[str, OpenAI] = {}

    def configured_providers(self) -> list[str]:
        return list(self.providers)

    def list_providers(self) -> list[str]:
        """Names of providers that currently have an API key."""
        return [name for name, cfg in self.providers.items() if cfg.get("api_key")]

    def provider_status(self) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "available": "yes" if cfg.get("api_key") else "no",
                "model": self.default_model(name),
            }
            for name, cfg in self.providers.items()
        ]

    def preferred_provider(self) -> str:
        if self.providers.get("gemini", {}).get("api_key"):
            return "gemini"
        available = self.list_providers()
        return available[0] if available else "gemini"

    def default_model(self, provider: str) -> str:
        cfg = self.providers.get(provider, {})
        fallback = DEFAULT_GEMINI_MODEL if provider == "gemini" else ""
        return _clean(cfg.get("default_model"), fallback)

    def list_presets(self) -> dict[str, tuple[str, str]]:
        return dict(MODEL_PRESETS)

    def resolve_preset(self, key: str) -> tuple[str, str] | None:
        return MODEL_PRESETS.get(key.strip().lower())

    def _transport(self, provider: str) -> str:
        return _clean(self.providers.get(provider, {}).get("transport"), "openai").lower()

    def _resolve_provider(self, provider: str) -> str:
        requested = str(provider or "").strip()
        if requested in self.providers and self.providers[requested].get("api_key"):
            return requested

        available = self.list_providers()
        if available:
            fallback = self.preferred_provider()
            if fallback not in available:
                fallback = available[0]
            log.warning(
                "Провайдер '%s' недоступен (нет ключа или не существует); "
                "используется '%s'.",
                requested or "(пусто)",
                fallback,
            )
            return fallback
        return requested

    def _resolve_model(self, provider: str, model: str | None) -> str:
        use_model = _clean(model) or self.default_model(provider)
        if provider == "gemini" and use_model == LEGACY_GEMINI_MODEL:
            configured = self.default_model(provider)
            replacement = (
                configured
                if configured and configured != LEGACY_GEMINI_MODEL
                else DEFAULT_GEMINI_MODEL
            )
            if replacement != use_model:
                log.warning(
                    "Модель '%s' устарела; используется '%s'.",
                    use_model,
                    replacement,
                )
                use_model = replacement
        return use_model

    def _safe_error(self, exc: object) -> str:
        text = str(exc)
        for cfg in self.providers.values():
            api_key = _clean(cfg.get("api_key"))
            if api_key:
                text = text.replace(api_key, "[redacted]")
        return text[:1200]

    def _client(self, provider: str) -> OpenAI:
        if provider not in self.providers:
            raise ValueError(
                f"Неизвестный провайдер: '{provider}'. "
                f"Настроены: {', '.join(self.configured_providers()) or 'нет'}"
            )
        cfg = self.providers[provider]
        base_url = _clean(cfg.get("base_url"))
        api_key = _clean(cfg.get("api_key"))
        if not base_url:
            raise ValueError(f"Для провайдера '{provider}' не задан base_url.")
        if not api_key:
            raise ValueError(
                f"Для провайдера '{provider}' не задан API-ключ. "
                "Задайте GEMINI_API_KEY или соответствующую переменную провайдера."
            )
        if provider not in self._clients:
            self._clients[provider] = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=REQUEST_TIMEOUT,
                max_retries=1,
            )
        return self._clients[provider]

    def _native_request(
        self, provider: str, model: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        cfg = self.providers[provider]
        api_key = _clean(cfg.get("api_key"))
        if not api_key:
            raise ValueError(f"Для провайдера '{provider}' не задан API-ключ.")
        base_url = _clean(cfg.get("base_url"), GEMINI_NATIVE_BASE_URL).rstrip("/")
        url = f"{base_url}/models/{quote(model, safe='')}:generateContent"
        req = request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=REQUEST_TIMEOUT) as response:
                body = response.read().decode("utf-8", errors="replace")
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                self._safe_error(f"Gemini HTTP {exc.code}: {body[:600]}")
            ) from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(
                self._safe_error(f"Gemini network error: {reason}")
            ) from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            raise RuntimeError("Gemini вернул некорректный JSON-ответ") from None
        if not isinstance(data, dict):
            raise RuntimeError("Gemini вернул неожиданный формат ответа")
        if data.get("error"):
            raise RuntimeError(self._safe_error(f"Gemini API error: {data['error']}"))
        return data

    @staticmethod
    def _extract_native_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise RuntimeError(f"Gemini вернул нет кандидатов: {feedback}")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(
            str(part.get("text") or "")
            for part in parts
            if isinstance(part, dict)
        )
        if not text.strip():
            finish = candidate.get("finishReason", "unknown")
            raise RuntimeError(f"Gemini вернул пустой ответ; finishReason={finish}")
        return text.strip()

    def _native_chat(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        history: list[dict[str, str]],
        user_text: str,
        max_tokens: int | None,
    ) -> str:
        system_parts = [str(system_prompt or "").strip()] if system_prompt else []
        contents: list[dict[str, Any]] = []
        for item in history:
            role = str(item.get("role", "user")).lower()
            text = str(item.get("content", "") or "")
            if role == "system":
                if text.strip():
                    system_parts.append(text.strip())
                continue
            if not text.strip():
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": text}],
                }
            )
        if str(user_text or "").strip():
            contents.append({"role": "user", "parts": [{"text": str(user_text)}]})
        if not contents:
            raise ValueError("Пустой запрос к Gemini")

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }
        if max_tokens is not None:
            payload["generationConfig"] = {"maxOutputTokens": max_tokens}
        data = self._native_request(provider, model, payload)
        return self._extract_native_text(data)

    def chat(
        self,
        provider: str,
        model: str | None,
        system_prompt: str,
        history: list[dict[str, str]],
        user_text: str,
        *,
        max_tokens: int | None = None,
    ) -> str:
        requested_provider = str(provider or "").strip()
        provider = self._resolve_provider(requested_provider)
        if provider not in self.providers:
            raise ValueError(
                f"Неизвестный провайдер: '{requested_provider}'. "
                f"Настроены: {', '.join(self.configured_providers()) or 'нет'}"
            )
        cfg = self.providers[provider]
        if not cfg.get("api_key"):
            raise ValueError(f"Для провайдера '{provider}' не задан API-ключ.")
        if requested_provider != provider:
            # A model name from the old provider must not be reused after fallback.
            model = None
        use_model = self._resolve_model(provider, model)
        if not use_model:
            raise ValueError(f"Для провайдера '{provider}' не задана модель.")

        if self._transport(provider) == "native":
            return self._native_chat(
                provider, use_model, system_prompt, history, user_text, max_tokens
            )

        client = self._client(provider)
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})
        log.info(
            "LLM запрос: provider=%s model=%s msgs=%s",
            provider,
            use_model,
            len(messages),
        )
        create_kwargs: dict[str, Any] = {
            "model": use_model,
            "messages": messages,
        }
        if max_tokens is not None:
            create_kwargs["max_tokens"] = max_tokens
        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            raise RuntimeError(self._safe_error(exc)) from exc
        return (response.choices[0].message.content or "").strip()

    def ping_provider(self, provider: str, model: str | None = None) -> tuple[bool, float, str]:
        start = time.monotonic()
        try:
            self.chat(provider, model, "", [], "ping", max_tokens=16)
            elapsed_ms = (time.monotonic() - start) * 1000
            return True, elapsed_ms, "ok"
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            return False, elapsed_ms, self._safe_error(exc)

    def _transcribe_gemini_native(
        self, file_path: str, model: str, provider: str = "gemini"
    ) -> str:
        with open(file_path, "rb") as audio_file:
            audio_b64 = base64.b64encode(audio_file.read()).decode("ascii")
        mime_type = mimetypes.guess_type(file_path)[0] or "audio/ogg"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": "Расшифруй аудио дословно на языке речи. "
                            "Верни только текст.",
                        },
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": audio_b64,
                            }
                        },
                    ],
                }
            ]
        }
        data = self._native_request(provider, model, payload)
        return self._extract_native_text(data)

    def transcribe_audio(self, file_path: str, provider: str | None = None) -> str:
        available = self.list_providers()
        requested = _clean(provider)
        if requested:
            if requested not in available:
                raise RuntimeError(
                    f"STT-провайдер '{requested}' недоступен. "
                    f"Доступны: {', '.join(available) or 'нет'}"
                )
            stt_provider = requested
        else:
            configured = _clean(os.getenv("STT_PROVIDER"))
            if configured in available:
                stt_provider = configured
            else:
                if configured:
                    log.warning(
                        "STT-провайдер '%s' недоступен; выбираем доступный провайдер.",
                        configured,
                    )
                if "gemini" in available:
                    stt_provider = "gemini"
                elif available:
                    stt_provider = available[0]
                else:
                    raise RuntimeError(
                        "STT: нет провайдера с API-ключом. "
                        "Задайте GEMINI_API_KEY или ключ другого STT-провайдера."
                    )

        if self._transport(stt_provider) == "native":
            configured_model = _clean(os.getenv("STT_MODEL")) or self.default_model(
                stt_provider
            )
            stt_model = self._resolve_model(stt_provider, configured_model)
            return self._transcribe_gemini_native(file_path, stt_model, stt_provider)

        client = self._client(stt_provider)
        stt_model = _clean(os.getenv("STT_MODEL"), "whisper-1")
        try:
            with open(file_path, "rb") as audio_file:
                response = client.audio.transcriptions.create(
                    model=stt_model, file=audio_file
                )
        except Exception as exc:
            raise RuntimeError(self._safe_error(exc)) from exc
        return (getattr(response, "text", "") or "").strip()
