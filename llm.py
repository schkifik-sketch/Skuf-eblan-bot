import json
import logging
import os
import time
from typing import Any

from openai import OpenAI

log = logging.getLogger("llm")


def _clean(value: str | None, default: str = "") -> str:
    """Убирает пробелы, переносы строк и случайные кавычки по краям."""
    raw = (value if value is not None else default)
    return raw.strip().strip('"').strip("'").replace("\r", "").replace("\n", "").strip()


REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "gemma": ("notefy", _clean(os.getenv("PRESET_GEMMA_MODEL"), "uncensored-gemma-4")),
    "opus": ("notefy", _clean(os.getenv("PRESET_OPUS_MODEL"), "claude-opus-5-5")),
    "gpt": ("notefy", _clean(os.getenv("PRESET_GPT_MODEL"), "gpt-6-3-astra")),
}


class LLMRouter:
    """Маршрутизатор для нескольких OpenAI-совместимых API и провайдеров."""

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
            self.providers = {
                "notefy": {
                    "base_url": _clean(os.getenv("NOTEFY_BASE_URL"), "https://ai.notefy.ru/v1"),
                    "api_key": _clean(os.getenv("NOTEFY_API_KEY")),
                    "default_model": _clean(os.getenv("NOTEFY_MODEL"), "uncensored-gemma-4"),
                }
            }
            if os.getenv("OPENAI_API_KEY"):
                self.providers["openai"] = {
                    "base_url": _clean(os.getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1"),
                    "api_key": _clean(os.environ["OPENAI_API_KEY"]),
                    "default_model": _clean(os.getenv("OPENAI_MODEL"), "gpt-4o-mini"),
                }
            if os.getenv("OPENROUTER_API_KEY"):
                self.providers["openrouter"] = {
                    "base_url": _clean(os.getenv("OPENROUTER_BASE_URL"), "https://openrouter.ai/api/v1"),
                    "api_key": _clean(os.environ["OPENROUTER_API_KEY"]),
                    "default_model": _clean(os.getenv("OPENROUTER_MODEL"), "openai/gpt-4o-mini"),
                }

        # Провайдеры без ключа не блокируют запуск, но явно помечаются:
        # иначе "нейронка не запускается" без единой подсказки в логах.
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
            raise ValueError(f"Для провайдера '{provider}' не задан base_url в переменных окружения.")
        if not api_key:
            raise ValueError(f"Для провайдера '{provider}' не задан API-ключ в переменных окружения.")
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
        use_model = _clean(model) or _clean(cfg.get("default_model"), "uncensored-gemma-4")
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
        """Проверяет доступность и задержку (в мс) провайдера/модели."""
        start = time.monotonic()
        try:
            cfg = self.providers[provider]
            use_model = _clean(model) or _clean(cfg.get("default_model"), "uncensored-gemma-4")
            client = self._client(provider)
            resp = client.chat.completions.create(
                model=use_model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            elapsed_ms = (time.monotonic() - start) * 1000
            content = (resp.choices[0].message.content or "").strip()
            return True, elapsed_ms, content or "ok"
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            return False, elapsed_ms, str(exc)

    def transcribe_audio(self, file_path: str, provider: str | None = None) -> str:
        """Расшифровка голосовых через Whisper-совместимый эндпоинт.
        По умолчанию — тот же провайдер, что для чата (а не 'openai',
        которого может не быть)."""
        stt_provider = (
            _clean(provider)
            or _clean(os.getenv("STT_PROVIDER"))
            or ("notefy" if "notefy" in self.providers else "")
        )
        if not stt_provider or stt_provider not in self.providers:
            available = ", ".join(self.list_providers()) or "нет"
            raise RuntimeError(
                f"STT-провайдер '{stt_provider or '(не задан)'}' не настроен. "
                f"Задайте STT_PROVIDER или ключ провайдера. Доступны: {available}"
            )
        client = self._client(stt_provider)
        stt_model = _clean(os.getenv("STT_MODEL"), "whisper-1")
        with open(file_path, "rb") as audio_file:
            res = client.audio.transcriptions.create(model=stt_model, file=audio_file)
        return (getattr(res, "text", "") or "").strip()
