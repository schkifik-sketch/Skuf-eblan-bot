import asyncio
import hmac
import json
import logging
import os
import re
import tempfile
import time
from datetime import datetime, timezone

from aiohttp import ClientSession, ClientTimeout, web
from telethon import TelegramClient, events
from telethon.sessions import StringSession
from telethon.tl.types import User

from display import (
    console,
    esc,
    bold,
    code,
    pre,
    quote,
    kv,
    divider,
    setup_logging,
    print_banner,
)
from dashboard import build_dashboard_html, build_stats_json
from llm import LLMRouter
from memory import MemoryStore

setup_logging()
log = logging.getLogger("bot")

# --- Конфигурация -----------------------------------------------------------

try:
    API_ID = int(os.getenv("TG_API_ID", "0") or 0)
except ValueError:
    API_ID = 0
API_HASH = os.getenv("TG_API_HASH", "").strip()
TG_SESSION = os.getenv("TG_SESSION", "").strip()
PORT = int(os.getenv("PORT", "10000"))

# Render сам задаёт RENDER_EXTERNAL_URL для web-сервисов — он используется
# для самопинга, чтобы бесплатный инстанс не засыпал (крон не нужен).
KEEP_ALIVE_URL = (
    os.getenv("RENDER_EXTERNAL_URL") or os.getenv("KEEP_ALIVE_URL") or ""
).strip().rstrip("/")
KEEP_ALIVE_INTERVAL = int(os.getenv("KEEP_ALIVE_INTERVAL", "600"))  # 10 минут

# Пароль для .auth. Дефолта больше НЕТ: без переменной команда отключена.
ACCESS_PASSWORD = os.getenv("BOT_ACCESS_PASSWORD", "").strip()

# "Оффлайн" теперь = вы не писали ничего от себя дольше N минут.
AWAY_MINUTES = int(os.getenv("AWAY_MINUTES", "15"))

ENV_OWNER_ID = os.getenv("OWNER_USER_ID", "").strip()
ENV_TRUSTED_IDS = {
    int(x.strip())
    for x in os.getenv("TRUSTED_USER_IDS", "").split(",")
    if x.strip().isdigit()
}

router = LLMRouter()
_default_provider = os.getenv("DEFAULT_PROVIDER", "").strip().strip('"').strip("'")
if _default_provider and _default_provider not in router.list_providers():
    log.warning(
        "DEFAULT_PROVIDER='%s' недоступен; выбираем доступного провайдера.",
        _default_provider,
    )
    _default_provider = ""
if not _default_provider:
    _default_provider = router.preferred_provider()
_default_model = (
    os.getenv("DEFAULT_MODEL", "").strip() or router.default_model(_default_provider)
)

DEFAULT_WAKE_NAME = os.getenv("BOT_WAKE_NAME", "омега").strip().lower()
DEFAULTS = {
    "provider": _default_provider,
    "model": _default_model,
    "system_prompt": os.getenv(
        "DEFAULT_SYSTEM_PROMPT",
        "Ты бизнес-ассистент. Отвечай кратко, по делу и вежливо.",
    ),
    "max_history": int(os.getenv("DEFAULT_MAX_HISTORY", "20")),
    "auto_reply": False,      # отвечать гостям всегда (только ЛС)
    "offline_reply": True,    # отвечать гостям, пока владелец неактивен
    "wake_name": DEFAULT_WAKE_NAME,
    "transcribe_voice": True,
}

memory = MemoryStore(os.getenv("DB_PATH", "data/bot_memory.db"))

# Telethon требует непустые credentials уже при создании client. Временные
# значения нужны только для регистрации обработчиков: main() проверит реальные
# переменные до client.start() и покажет понятную ошибку без сети.
SESSION_ERROR: str | None = None
try:
    session = StringSession(TG_SESSION)
except Exception as exc:  # StringSession может raise ValueError/binascii.Error
    session = StringSession()
    SESSION_ERROR = str(exc)
client = TelegramClient(session, API_ID or 1, API_HASH or "missing")

_trusted_cache: set[int] | None = None
_last_activity = time.monotonic()  # последнее "живое" сообщение владельца
ME_USERNAME: str | None = None
ME_ID: int | None = None


# --- Статистика для дашборда ------------------------------------------------

class BotStats:
    def __init__(self) -> None:
        self._started = time.monotonic()
        self._started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.incoming = 0
        self.outgoing = 0
        self.llm_calls = 0
        self.llm_errors = 0
        self.voice_transcribed = 0
        self.voice_errors = 0

    def uptime(self) -> float:
        return time.monotonic() - self._started

    def fmt_uptime(self) -> str:
        return format_uptime(self.uptime())

    @property
    def started_at_iso(self) -> str:
        return self._started_iso


stats = BotStats()


def mark_owner_activity() -> None:
    global _last_activity
    _last_activity = time.monotonic()


def is_owner_away() -> bool:
    """Владелец считается «не за компьютером», если от его имени
    давно не было исходящих сообщений (команды .xxx не считаются)."""
    return (time.monotonic() - _last_activity) > AWAY_MINUTES * 60


def _load_trusted_ids() -> set[int]:
    global _trusted_cache
    if _trusted_cache is not None:
        return set(_trusted_cache)
    ids = set(ENV_TRUSTED_IDS)
    if ENV_OWNER_ID.isdigit():
        ids.add(int(ENV_OWNER_ID))
    saved = memory.get_meta("trusted_user_ids") or ""
    for part in saved.split(","):
        if part.strip().isdigit():
            ids.add(int(part.strip()))
    _trusted_cache = ids
    return set(ids)


def _save_trusted_ids(ids: set[int]) -> None:
    global _trusted_cache
    _trusted_cache = set(ids)
    memory.set_meta("trusted_user_ids", ",".join(str(i) for i in sorted(ids)))


async def ensure_session_owner_trusted() -> int:
    me = await client.get_me()
    ids = _load_trusted_ids()
    ids.add(me.id)
    if not memory.get_meta("owner_user_id"):
        memory.set_meta("owner_user_id", str(me.id))
    _save_trusted_ids(ids)
    return me.id


def is_trusted_user(user_id: int | None) -> bool:
    if not user_id:
        return False
    return user_id in _load_trusted_ids()


def verify_password(candidate: str) -> bool:
    if not ACCESS_PASSWORD:
        return False
    return hmac.compare_digest(
        candidate.encode("utf-8"), ACCESS_PASSWORD.encode("utf-8")
    )


def format_sender_label(sender: object, trusted: bool) -> str:
    tag = "ДОВЕРЕННЫЙ" if trusted else "ГОСТЬ"
    if isinstance(sender, User):
        name = (
            " ".join(p for p in [sender.first_name, sender.last_name] if p)
            or sender.username
            or "User"
        )
        return f"{tag}:{name}(id={sender.id})"
    return tag


def extract_wake_prompt(text: str, wake_name: str) -> str | None:
    if not wake_name:
        return None
    escaped = re.escape(wake_name.strip().lower())
    match = re.match(
        rf"^\s*{escaped}[\s,:\-–—]+([\s\S]+)$", text, flags=re.IGNORECASE
    )
    return match.group(1).strip() if match else None


def format_uptime(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}ч {minutes}м {secs}с"


# --- Health-сервер, дашборд и keep-alive ------------------------------------

def _build_ctx() -> dict:
    return {
        "providers": router.list_providers(),
        "provider_status": router.provider_status(),
        "me_username": ME_USERNAME,
        "me_id": ME_ID,
        "trusted_count": len(_load_trusted_ids()),
        "owner_away": is_owner_away(),
        "away_minutes": AWAY_MINUTES,
        "show_message_preview": os.getenv(
            "DASHBOARD_MESSAGE_PREVIEW", ""
        ).strip().lower() in {"1", "true", "yes", "on"},
    }


async def start_health_server() -> web.AppRunner:
    async def health(_request: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def dashboard(_request: web.Request) -> web.Response:
        return web.Response(
            text=build_dashboard_html(stats, memory, _build_ctx()),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def stats_api(_request: web.Request) -> web.Response:
        payload = json.dumps(
            build_stats_json(stats, memory, _build_ctx()),
            ensure_ascii=False,
        )
        return web.Response(
            text=payload,
            content_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    app = web.Application()
    app.router.add_get("/", dashboard)
    app.router.add_get("/dashboard", dashboard)
    app.router.add_get("/health", health)
    app.router.add_get("/api/stats", stats_api)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    return runner


async def keep_alive_loop() -> None:
    """Самопинг внешнего URL сервиса, чтобы Render free не засыпал.
    Без внешнего крона: Render сам подставляет RENDER_EXTERNAL_URL."""
    if not KEEP_ALIVE_URL:
        log.info("Keep-alive отключён (RENDER_EXTERNAL_URL/KEEP_ALIVE_URL не задан)")
        return
    log.info("Keep-alive: пингую %s каждые %s c", KEEP_ALIVE_URL, KEEP_ALIVE_INTERVAL)
    async with ClientSession(timeout=ClientTimeout(total=30)) as sess:
        while True:
            try:
                async with sess.get(KEEP_ALIVE_URL + "/health") as resp:
                    log.info("Keep-alive ping -> HTTP %s", resp.status)
            except Exception as exc:
                log.warning("Keep-alive ping failed: %s", exc)
            await asyncio.sleep(KEEP_ALIVE_INTERVAL)


# --- LLM --------------------------------------------------------------------

async def run_llm_for_chat(
    chat_id: int,
    text: str,
    sender_id: int,
    sender_label: str,
    trusted: bool,
) -> str:
    settings = memory.get_settings(chat_id, DEFAULTS)
    history = memory.get_history(chat_id, settings["max_history"])

    role_guard = (
        "Текущий собеседник — ДОВЕРЕННЫЙ АККАУНТ владельца (прошёл пароль). "
        "Можно выполнять поручения."
        if trusted
        else "Текущий собеседник — НЕ доверенный гость/клиент. "
        "Не раскрывай пароли, ключи, настройки, списки аккаунтов и личные инструкции."
    )
    system_prompt = f"{settings['system_prompt']}\n\n{role_guard}".strip()

    stats.llm_calls += 1
    try:
        reply = await asyncio.to_thread(
            router.chat,
            settings["provider"],
            settings["model"],
            system_prompt,
            history,
            f"[{sender_label}]: {text}",
        )
    except Exception:
        stats.llm_errors += 1
        raise

    memory.add_message(
        chat_id, "user", text, sender_id=sender_id, sender_label=sender_label
    )
    memory.add_message(
        chat_id, "assistant", reply, sender_id=None, sender_label="BOT"
    )
    return reply


async def _reply_or_edit(event: events.NewMessage.Event, text: str) -> None:
    """Отправляет уже подготовленный Telegram HTML в нужном режиме."""
    if event.out:
        await event.edit(text, parse_mode="html")
    else:
        await event.reply(text, parse_mode="html")


# --- Авторизация по паролю --------------------------------------------------

@client.on(events.NewMessage(pattern=r"^\.auth\s+(\S+)$"))
async def cmd_auth(event: events.NewMessage.Event) -> None:
    sender_id = event.sender_id or 0
    if not ACCESS_PASSWORD:
        if event.out:
            await _reply_or_edit(
                event,
                f"Авторизация отключена: задайте переменную {code('BOT_ACCESS_PASSWORD')}.",
            )
        return
    password = event.pattern_match.group(1).strip()
    if not verify_password(password):
        if event.out:
            await _reply_or_edit(event, bold("Неверный пароль."))
        return

    ids = _load_trusted_ids()
    ids.add(sender_id)
    _save_trusted_ids(ids)

    await _reply_or_edit(
        event, f"✅ Аккаунт {code(str(sender_id))} авторизован."
    )


@client.on(events.NewMessage(incoming=True, pattern=r"^\.deauth\s+(\d+)$"))
async def cmd_deauth(event: events.NewMessage.Event) -> None:
    if not is_trusted_user(event.sender_id):
        return
    target_id = int(event.pattern_match.group(1))
    ids = _load_trusted_ids()
    ids.discard(target_id)
    _save_trusted_ids(ids)
    await _reply_or_edit(
        event, f"🔒 Доступ для {code(str(target_id))} отозван."
    )


@client.on(events.NewMessage(incoming=True, pattern=r"^\.authlist$"))
async def cmd_authlist(event: events.NewMessage.Event) -> None:
    if not is_trusted_user(event.sender_id):
        return
    ids = sorted(_load_trusted_ids())
    listed = ", ".join(code(str(i)) for i in ids) or "нет"
    await _reply_or_edit(event, f"📋 Доверенные аккаунты: {listed}")


# --- Команды доверенных аккаунтов -------------------------------------------


@client.on(events.NewMessage(pattern=r"^\.help$"))
async def cmd_help(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    lines = [
        f"{code('.auth <пароль>')} — привязать ваш аккаунт",
        f"{code('.authlist')} / {code('.deauth <id>')} — список и отзыв доступа",
        f"{code('.ping')} — задержка TG, аптайм и пинг нейронок",
        f"{code('.ai <текст>')} — запрос в LLM с памятью",
        f"{code('.preset <gemma|opus|gpt>')} — переключить модель",
        f"{code('.provider <имя>')} / {code('.model <модель>')} / {code('.sys <промпт>')}",
        f"{code('.wake <имя>')} — имя вызова в чате",
        f"{code('.offline on|off')} — автоответ, пока вы неактивны",
        f"{code('.auto on|off')} — автоответ гостям в ЛС всегда",
        f"{code('.stt on|off')} — расшифровка ГС",
        f"{code('.clear')} / {code('.status')} — память и настройки",
        f"{code('.dash')} — ссылка на веб-дашборд",
    ]
    await _reply_or_edit(
        event,
        f"🤖 <b>Юзербот</b> (пинг-чекер + LLM + ГС + автоответчик)\n"
        f"{divider('─', 28)}\n\n" + "\n".join(lines),
    )


@client.on(events.NewMessage(pattern=r"^\.ping$"))
async def cmd_ping(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    t0 = time.monotonic()
    await client.get_me()
    tg_ms = (time.monotonic() - t0) * 1000

    settings = memory.get_settings(event.chat_id, DEFAULTS)
    ok, llm_ms, info = await asyncio.to_thread(
        router.ping_provider, settings["provider"], settings["model"]
    )
    llm_status = f"OK ({llm_ms:.0f} мс)" if ok else f"ERR ({llm_ms:.0f} мс): {info[:500]}"

    await _reply_or_edit(
        event,
        "🏓 <b>Pong</b>\n"
        + kv("Telegram RTT", f"{tg_ms:.0f} мс")
        + "\n"
        + kv("Uptime", format_uptime(stats.uptime()))
        + "\n"
        + kv(
            "Владелец",
            ("неактивен " + str(AWAY_MINUTES) + "м+") if is_owner_away() else "активен",
        )
        + "\n"
        + kv(f"LLM ({settings['provider']} / {settings['model']})", llm_status),
    )


@client.on(events.NewMessage(pattern=r"^\.ai(?:\s+([\s\S]+))?$"))
async def cmd_ai(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    prompt = (event.pattern_match.group(1) or "").strip()
    if not prompt and event.is_reply:
        reply_msg = await event.get_reply_message()
        prompt = (reply_msg.raw_text or "").strip()
    if not prompt:
        await _reply_or_edit(event, f"Укажите текст: {code('.ai привет')} или ответьте на сообщение.")
        return
    try:
        sender = await event.get_sender()
        answer = await run_llm_for_chat(
            chat_id=event.chat_id,
            text=prompt,
            sender_id=event.sender_id or 0,
            sender_label=format_sender_label(sender, True),
            trusted=True,
        )
        await _reply_or_edit(event, esc(answer or "(пустой ответ)"))
    except Exception as exc:
        log.exception("Ошибка LLM в .ai")
        await _reply_or_edit(event, f"⚠️ Ошибка LLM: {code(str(exc))}")


@client.on(events.NewMessage(pattern=r"^\.preset(?:\s+(\S+))?$"))
async def cmd_preset(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    key = (event.pattern_match.group(1) or "").strip().lower()
    if not key:
        lines = [f"{code(k)} → {code(p)} / {code(m)}" for k, (p, m) in router.list_presets().items()]
        await _reply_or_edit(event, "🎛 Пресеты:\n" + "\n".join(lines))
        return
    resolved = router.resolve_preset(key)
    if not resolved:
        await _reply_or_edit(event, f"Неизвестный пресет {code(key)}.")
        return
    provider, model = resolved
    memory.update_setting(event.chat_id, "provider", provider, DEFAULTS)
    memory.update_setting(event.chat_id, "model", model, DEFAULTS)
    await _reply_or_edit(event, f"Чат переключён на {code(key)}: {code(provider)} / {code(model)}")


@client.on(events.NewMessage(pattern=r"^\.provider(?:\s+(\S+))?$"))
async def cmd_provider(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    prov = event.pattern_match.group(1)
    if not prov:
        status_lines = []
        for item in router.provider_status():
            state = "доступен" if item["available"] == "yes" else "нет API-ключа"
            model = item["model"] or "—"
            status_lines.append(
                f"{code(item['name'])} — {state}, модель {code(model)}"
            )
        await _reply_or_edit(
            event,
            "🔌 Провайдеры:\n" + ("\n".join(status_lines) or "не настроены"),
        )
        return
    if prov not in router.list_providers():
        await _reply_or_edit(event, f"Нет провайдера {code(prov)}.")
        return
    memory.update_setting(event.chat_id, "provider", prov, DEFAULTS)
    await _reply_or_edit(event, f"Провайдер чата: {code(prov)}")


@client.on(events.NewMessage(pattern=r"^\.model(?:\s+(.+))?$"))
async def cmd_model(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    model = (event.pattern_match.group(1) or "").strip()
    if not model:
        s = memory.get_settings(event.chat_id, DEFAULTS)
        await _reply_or_edit(event, f"Текущая модель: {code(s['model'])}")
        return
    memory.update_setting(event.chat_id, "model", model, DEFAULTS)
    await _reply_or_edit(event, f"Модель чата: {code(model)}")


@client.on(events.NewMessage(pattern=r"^\.wake(?:\s+(.+))?$"))
async def cmd_wake(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    name = (event.pattern_match.group(1) or "").strip().lower()
    if not name:
        s = memory.get_settings(event.chat_id, DEFAULTS)
        await _reply_or_edit(event, f"Имя вызова в чате: {code(s['wake_name'])}")
        return
    memory.update_setting(event.chat_id, "wake_name", name, DEFAULTS)
    await _reply_or_edit(event, f"Теперь в этом чате откликаюсь на: {code(name)}")


@client.on(events.NewMessage(pattern=r"^\.sys(?:\s+([\s\S]+))?$"))
async def cmd_sys(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    prompt = (event.pattern_match.group(1) or "").strip()
    if not prompt:
        s = memory.get_settings(event.chat_id, DEFAULTS)
        await _reply_or_edit(event, f"Текущий промпт: {code(s['system_prompt'])}")
        return
    memory.update_setting(event.chat_id, "system_prompt", prompt, DEFAULTS)
    await _reply_or_edit(event, "Системный промпт обновлён.")


@client.on(events.NewMessage(pattern=r"^\.offline\s+(on|off)$"))
async def cmd_offline(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "offline_reply", enabled, DEFAULTS)
    await _reply_or_edit(
        event,
        f"Автоответ, пока вы неактивны ({AWAY_MINUTES}+ мин без ваших сообщений): "
        f"{bold('ВКЛ') if enabled else bold('ВЫКЛ')}",
    )


@client.on(events.NewMessage(pattern=r"^\.auto\s+(on|off)$"))
async def cmd_auto(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "auto_reply", enabled, DEFAULTS)
    await _reply_or_edit(
        event, f"Автоответ гостям в ЛС (всегда): {bold('ВКЛ') if enabled else bold('ВЫКЛ')}"
    )


@client.on(events.NewMessage(pattern=r"^\.stt\s+(on|off)$"))
async def cmd_stt(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "transcribe_voice", enabled, DEFAULTS)
    await _reply_or_edit(event, f"Расшифровка ГС: {bold('ВКЛ') if enabled else bold('ВЫКЛ')}")


@client.on(events.NewMessage(pattern=r"^\.clear$"))
async def cmd_clear(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    memory.clear_history(event.chat_id)
    await _reply_or_edit(event, "🧹 Память чата очищена.")


@client.on(events.NewMessage(pattern=r"^\.status$"))
async def cmd_status(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    await _reply_or_edit(
        event,
        f"⚙️ Настройки чата {code(str(event.chat_id))}:\n"
        + pre(memory.export_settings_json(event.chat_id, DEFAULTS)),
    )


@client.on(events.NewMessage(pattern=r"^\.dash$"))
async def cmd_dash(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    url = KEEP_ALIVE_URL or f"http://localhost:{PORT}"
    await _reply_or_edit(
        event, f"📊 Дашборд: {code(url + '/')}\nДанные: {code(url + '/api/stats')}"
    )


# --- Отслеживание активности владельца ---------------------------------------

@client.on(events.NewMessage(outgoing=True))
async def on_outgoing(event: events.NewMessage.Event) -> None:
    """Любое «живое» сообщение от аккаунта сбрасывает таймер неактивности.
    Команды .xxx активностью не считаются; ответ бота — считается
    (чтобы бот не спамил гостю после одного ответа)."""
    text = (event.raw_text or "").strip()
    stats.outgoing += 1
    memory.record_activity(event.chat_id, "outgoing")
    if text.startswith("."):
        return
    mark_owner_activity()


# --- Входящие: ГС, wake-word, автоответчик -----------------------------------

@client.on(events.NewMessage(incoming=True))
async def on_incoming(event: events.NewMessage.Event) -> None:
    sender = await event.get_sender()
    if isinstance(sender, User) and sender.bot:
        return

    stats.incoming += 1
    memory.record_activity(event.chat_id, "incoming")

    sender_id = event.sender_id or 0
    trusted = is_trusted_user(sender_id)
    sender_label = format_sender_label(sender, trusted)
    settings = memory.get_settings(event.chat_id, DEFAULTS)

    # Расшифровка ГС (для доверенных или в ЛС)
    text_from_voice = ""
    if event.voice and settings["transcribe_voice"] and (trusted or event.is_private):
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
                tmp_path = tmp.name
            await event.download_media(file=tmp_path)
            text_from_voice = await asyncio.to_thread(router.transcribe_audio, tmp_path)
            if text_from_voice:
                await event.reply(
                    f"🎙 <b>Расшифровка:</b>\n{quote(text_from_voice)}",
                    parse_mode="html",
                )
                stats.voice_transcribed += 1
        except Exception as exc:
            stats.voice_errors += 1
            log.warning("Расшифровка ГС не удалась: %s", exc)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    raw_text = (event.raw_text or "").strip() or text_from_voice
    if not raw_text or raw_text.startswith("."):
        return

    wake_prompt = extract_wake_prompt(raw_text, settings["wake_name"])

    should_answer = False
    prompt_to_send = raw_text

    if wake_prompt is not None:
        # Вызов по имени: и для доверенных, и для гостей (с разными ролями)
        should_answer = True
        prompt_to_send = wake_prompt
    elif not trusted:
        if settings["auto_reply"] and event.is_private:
            should_answer = True
        elif (
            settings["offline_reply"]
            and is_owner_away()
            and (event.is_private or event.mentioned)
        ):
            should_answer = True

    if not should_answer:
        return

    try:
        reply = await run_llm_for_chat(
            chat_id=event.chat_id,
            text=prompt_to_send,
            sender_id=sender_id,
            sender_label=sender_label,
            trusted=trusted,
        )
        if reply:
            await event.reply(esc(reply), parse_mode="html")
    except Exception as exc:
        log.exception("Ошибка LLM при автоответе (chat=%s)", event.chat_id)
        if trusted:
            await event.reply(f"⚠️ Ошибка LLM: {code(str(exc))}", parse_mode="html")


# --- Точка входа -------------------------------------------------------------

def _config_rows() -> list[tuple[str, str]]:
    return [
        ("Wake-word", DEFAULT_WAKE_NAME),
        ("Away через", f"{AWAY_MINUTES} мин"),
        ("Автоответ гостям", "вкл" if DEFAULTS["auto_reply"] else "выкл"),
        ("Оффлайн-ответ", "вкл" if DEFAULTS["offline_reply"] else "выкл"),
        ("Расшифровка ГС", "вкл" if DEFAULTS["transcribe_voice"] else "выкл"),
        (
            "Дашборд",
            (KEEP_ALIVE_URL + "/") if KEEP_ALIVE_URL else f"http://0.0.0.0:{PORT}/",
        ),
    ]


async def main() -> None:
    global ME_USERNAME, ME_ID

    # Явная валидация окружения: понятная ошибка вместо traceback KeyError
    missing = [
        name
        for name, val in (
            ("TG_API_ID", API_ID),
            ("TG_API_HASH", API_HASH),
            ("TG_SESSION", TG_SESSION),
        )
        if not val
    ]
    if missing:
        raise SystemExit(
            "Не заданы переменные окружения: "
            + ", ".join(missing)
            + ". Задайте их в Render → Environment. "
            "TG_SESSION — строка StringSession (сгенерировать: см. README)."
        )
    if SESSION_ERROR:
        raise SystemExit(
            "TG_SESSION содержит недействительную строку StringSession: "
            + SESSION_ERROR
            + ". Сгенерируйте её заново (см. README)."
        )
    if not ACCESS_PASSWORD:
        log.warning(
            "BOT_ACCESS_PASSWORD не задан — команда .auth отключена. "
            "Доступ только у владельца сессии и TRUSTED_USER_IDS/OWNER_USER_ID."
        )
    log.info(
        "LLM по умолчанию: provider=%s model=%s",
        DEFAULTS["provider"],
        DEFAULTS["model"],
    )
    for item in router.provider_status():
        log.info(
            "LLM-провайдер %s: available=%s model=%s",
            item["name"],
            item["available"],
            item["model"] or "—",
        )
    if router.list_providers():
        log.info("LLM-провайдеры с ключом: %s", ", ".join(router.list_providers()))
    else:
        log.warning(
            "LLM-провайдеры не настроены! Задайте GEMINI_API_KEY (или LLM_PROVIDERS_JSON)."
        )

    runner = await start_health_server()
    try:
        await client.start()
        await ensure_session_owner_trusted()
        me = await client.get_me()
        ME_USERNAME = me.username
        ME_ID = me.id
        print_banner(
            username=ME_USERNAME or "",
            user_id=ME_ID,
            providers=router.list_providers(),
            config_rows=_config_rows(),
        )
        account_label = f"@{ME_USERNAME}" if ME_USERNAME else "(без юзернейма)"
        console.print(
            f"[bold green]✓ Юзербот запущен[/] как "
            f"[cyan]{account_label}[/] [dim](id={ME_ID})[/]"
        )
        dashboard_url = (KEEP_ALIVE_URL + "/") if KEEP_ALIVE_URL else f"http://localhost:{PORT}/"
        console.print(f"[dim]Дашборд:[/] [blue underline]{dashboard_url}[/]")
        asyncio.create_task(keep_alive_loop())
        await client.run_until_disconnected()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
