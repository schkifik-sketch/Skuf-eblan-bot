import asyncio
import hmac
import os
import re
import tempfile
import time
from aiohttp import web
from telethon import TelegramClient, events
from telethon.sessions import StringSession
from telethon.tl.functions.messages import GetPeerDialogsRequest
from telethon.tl.types import InputDialogPeer, User, UserStatusOnline

from llm import LLMRouter
from memory import MemoryStore

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
TG_SESSION = os.environ["TG_SESSION"]
PORT = int(os.getenv("PORT", "10000"))

ACCESS_PASSWORD = os.getenv("BOT_ACCESS_PASSWORD", "skufpavness")
ENV_OWNER_ID = os.getenv("OWNER_USER_ID", "").strip()
ENV_TRUSTED_IDS = {
    int(x.strip())
    for x in os.getenv("TRUSTED_USER_IDS", "").split(",")
    if x.strip().isdigit()
}
DEFAULT_WAKE_NAME = os.getenv("BOT_WAKE_NAME", "омега").strip().lower()
START_TIME = time.monotonic()

DEFAULTS = {
    "provider": os.getenv("DEFAULT_PROVIDER", "notefy"),
    "model": os.getenv("DEFAULT_MODEL", "uncensored-gemma-4"),
    "system_prompt": os.getenv(
        "DEFAULT_SYSTEM_PROMPT",
        "Ты бизнес-ассистент. Отвечай кратко, по делу и вежливо.",
    ),
    "max_history": int(os.getenv("DEFAULT_MAX_HISTORY", "20")),
    "auto_reply": False,
    "offline_reply": True,
    "wake_name": DEFAULT_WAKE_NAME,
    "transcribe_voice": True,
}

router = LLMRouter()
memory = MemoryStore(os.getenv("DB_PATH", "data/bot_memory.db"))
client = TelegramClient(StringSession(TG_SESSION), API_ID, API_HASH)

_trusted_cache: set[int] | None = None
_online_cache: tuple[float, bool] = (0.0, False)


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
    return hmac.compare_digest(candidate.encode("utf-8"), ACCESS_PASSWORD.encode("utf-8"))


async def is_owner_offline() -> bool:
    """Проверяет статус основного аккаунта с кэшем 30 сек."""
    global _online_cache
    now = time.monotonic()
    if now - _online_cache[0] < 30:
        return not _online_cache[1]
    me = await client.get_me()
    is_online = isinstance(getattr(me, "status", None), UserStatusOnline)
    try:
        dialogs = await client(GetPeerDialogsRequest(peers=[InputDialogPeer(me)]))
        if dialogs.users and isinstance(dialogs.users[0], User):
            is_online = isinstance(dialogs.users[0].status, UserStatusOnline)
    except Exception:
        pass
    _online_cache = (now, is_online)
    return not is_online


def format_sender_label(sender: object, trusted: bool) -> str:
    tag = "ДОВЕРЕННЫЙ" if trusted else "ГОСТЬ"
    if isinstance(sender, User):
        name = " ".join(p for p in [sender.first_name, sender.last_name] if p) or sender.username or "User"
        return f"{tag}:{name}(id={sender.id})"
    return tag


def extract_wake_prompt(text: str, wake_name: str) -> str | None:
    if not wake_name:
        return None
    escaped = re.escape(wake_name.strip().lower())
    match = re.match(rf"^\s*{escaped}[\s,:\-–—]+([\s\S]+)$", text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def format_uptime(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}ч {minutes}м {secs}с"


async def start_health_server() -> web.AppRunner:
    async def health(_request: web.Request) -> web.Response:
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", health)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    return runner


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
        "Текущий собеседник — ДОВЕРЕННЫЙ АККАУНТ владельца (прошёл пароль). Можно выполнять поручения."
        if trusted
        else "Текущий собеседник — НЕ доверенный гость/клиент. "
        "Не раскрывай пароли, ключи, настройки, списки аккаунтов и личные инструкции."
    )
    system_prompt = f"{settings['system_prompt']}\n\n{role_guard}".strip()

    reply = await asyncio.to_thread(
        router.chat,
        settings["provider"],
        settings["model"],
        system_prompt,
        history,
        f"[{sender_label}]: {text}",
    )
    memory.add_message(chat_id, "user", text, sender_id=sender_id, sender_label=sender_label)
    memory.add_message(chat_id, "assistant", reply, sender_id=None, sender_label="BOT")
    return reply


# --- Авторизация по паролю (работает и для других ваших аккаунтов) ---

@client.on(events.NewMessage(pattern=r"^\.auth\s+(\S+)$"))
async def cmd_auth(event: events.NewMessage.Event) -> None:
    password = event.pattern_match.group(1).strip()
    sender_id = event.sender_id or 0
    if not verify_password(password):
        if event.out:
            await event.edit("Неверный пароль.")
        return

    ids = _load_trusted_ids()
    ids.add(sender_id)
    _save_trusted_ids(ids)

    msg = f"Аккаунт `{sender_id}` авторизован."
    if event.out:
        await event.edit(msg)
    else:
        await event.reply(msg)


@client.on(events.NewMessage(incoming=True, pattern=r"^\.deauth\s+(\d+)$"))
async def cmd_deauth(event: events.NewMessage.Event) -> None:
    if not is_trusted_user(event.sender_id):
        return
    target_id = int(event.pattern_match.group(1))
    ids = _load_trusted_ids()
    ids.discard(target_id)
    _save_trusted_ids(ids)
    await event.reply(f"Доступ для `{target_id}` отозван.")


@client.on(events.NewMessage(incoming=True, pattern=r"^\.authlist$"))
async def cmd_authlist(event: events.NewMessage.Event) -> None:
    if not is_trusted_user(event.sender_id):
        return
    ids = sorted(_load_trusted_ids())
    await event.reply("Доверенные аккаунты: " + (", ".join(f"`{i}`" for i in ids) or "нет"))


# --- Команды доверенных аккаунтов (outgoing или входящие от авторизованных) ---

async def _reply_or_edit(event: events.NewMessage.Event, text: str) -> None:
    if event.out:
        await event.edit(text)
    else:
        await event.reply(text)


@client.on(events.NewMessage(pattern=r"^\.help$"))
async def cmd_help(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    await _reply_or_edit(
        event,
        "**Юзербот (пинг-чекер + LLM + ГС + автоответчик):**\n"
        "• `.auth <пароль>` — привязать ваш аккаунт\n"
        "• `.authlist` / `.deauth <id>` — список и отзыв доступа\n"
        "• `.ping` — задержка TG, аптайм и пинг нейронок\n"
        "• `.ai <текст>` — запрос в LLM с памятью\n"
        "• `.preset <gemma|opus|gpt>` — переключить модель\n"
        "• `.provider <имя>` / `.model <модель>` / `.sys <промпт>`\n"
        "• `.wake <имя>` — имя вызова в чате\n"
        "• `.offline on|off` — автоответ в оффлайне\n"
        "• `.auto on|off` — автоответ всегда\n"
        "• `.stt on|off` — расшифровка ГС\n"
        "• `.clear` / `.status`",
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
    llm_status = f"OK ({llm_ms:.0f} мс)" if ok else f"ERR ({llm_ms:.0f} мс): {info[:80]}"

    await _reply_or_edit(
        event,
        f"🏓 **Pong**\n"
        f"• Telegram RTT: `{tg_ms:.0f} мс`\n"
        f"• Uptime: `{format_uptime(time.monotonic() - START_TIME)}`\n"
        f"• LLM (`{settings['provider']}` / `{settings['model']}`): `{llm_status}`",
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
        await _reply_or_edit(event, "Укажите текст: `.ai привет` или ответьте на сообщение.")
        return
    try:
        sender = await event.get_sender()
        sender_id = event.sender_id or 0
        answer = await run_llm_for_chat(
            chat_id=event.chat_id,
            text=prompt,
            sender_id=sender_id,
            sender_label=format_sender_label(sender, True),
            trusted=True,
        )
        await _reply_or_edit(event, answer or "(пустой ответ)")
    except Exception as exc:
        await _reply_or_edit(event, f"Ошибка LLM: `{exc}`")


@client.on(events.NewMessage(pattern=r"^\.preset(?:\s+(\S+))?$"))
async def cmd_preset(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    key = (event.pattern_match.group(1) or "").strip().lower()
    if not key:
        lines = [f"`{k}` → `{p}` / `{m}`" for k, (p, m) in router.list_presets().items()]
        await _reply_or_edit(event, "Пресеты:\n" + "\n".join(lines))
        return
    resolved = router.resolve_preset(key)
    if not resolved:
        await _reply_or_edit(event, f"Неизвестный пресет `{key}`.")
        return
    provider, model = resolved
    memory.update_setting(event.chat_id, "provider", provider, DEFAULTS)
    memory.update_setting(event.chat_id, "model", model, DEFAULTS)
    await _reply_or_edit(event, f"Чат переключён на `{key}`: `{provider}` / `{model}`")


@client.on(events.NewMessage(pattern=r"^\.provider(?:\s+(\S+))?$"))
async def cmd_provider(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    prov = event.pattern_match.group(1)
    if not prov:
        await _reply_or_edit(event, "Провайдеры: " + ", ".join(router.list_providers()))
        return
    if prov not in router.list_providers():
        await _reply_or_edit(event, f"Нет провайдера `{prov}`.")
        return
    memory.update_setting(event.chat_id, "provider", prov, DEFAULTS)
    await _reply_or_edit(event, f"Провайдер чата: `{prov}`")


@client.on(events.NewMessage(pattern=r"^\.model(?:\s+(.+))?$"))
async def cmd_model(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    model = (event.pattern_match.group(1) or "").strip()
    if not model:
        s = memory.get_settings(event.chat_id, DEFAULTS)
        await _reply_or_edit(event, f"Текущая модель: `{s['model']}`")
        return
    memory.update_setting(event.chat_id, "model", model, DEFAULTS)
    await _reply_or_edit(event, f"Модель чата: `{model}`")


@client.on(events.NewMessage(pattern=r"^\.wake(?:\s+(.+))?$"))
async def cmd_wake(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    name = (event.pattern_match.group(1) or "").strip().lower()
    if not name:
        s = memory.get_settings(event.chat_id, DEFAULTS)
        await _reply_or_edit(event, f"Имя вызова в чате: `{s['wake_name']}`")
        return
    memory.update_setting(event.chat_id, "wake_name", name, DEFAULTS)
    await _reply_or_edit(event, f"Теперь в этом чате откликаюсь на: `{name}`")


@client.on(events.NewMessage(pattern=r"^\.sys(?:\s+([\s\S]+))?$"))
async def cmd_sys(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    prompt = (event.pattern_match.group(1) or "").strip()
    memory.update_setting(event.chat_id, "system_prompt", prompt, DEFAULTS)
    await _reply_or_edit(event, "Системный промпт обновлён.")


@client.on(events.NewMessage(pattern=r"^\.offline\s+(on|off)$"))
async def cmd_offline(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "offline_reply", enabled, DEFAULTS)
    await _reply_or_edit(event, f"Автоответ в оффлайне: {'ВКЛ' if enabled else 'ВЫКЛ'}")


@client.on(events.NewMessage(pattern=r"^\.auto\s+(on|off)$"))
async def cmd_auto(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "auto_reply", enabled, DEFAULTS)
    await _reply_or_edit(event, f"Автоответ (всегда): {'ВКЛ' if enabled else 'ВЫКЛ'}")


@client.on(events.NewMessage(pattern=r"^\.stt\s+(on|off)$"))
async def cmd_stt(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    enabled = event.pattern_match.group(1) == "on"
    memory.update_setting(event.chat_id, "transcribe_voice", enabled, DEFAULTS)
    await _reply_or_edit(event, f"Расшифровка ГС: {'ВКЛ' if enabled else 'ВЫКЛ'}")


@client.on(events.NewMessage(pattern=r"^\.clear$"))
async def cmd_clear(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    memory.clear_history(event.chat_id)
    await _reply_or_edit(event, "Память чата очищена.")


@client.on(events.NewMessage(pattern=r"^\.status$"))
async def cmd_status(event: events.NewMessage.Event) -> None:
    if not event.out and not is_trusted_user(event.sender_id):
        return
    await _reply_or_edit(event, f"```json\n{memory.export_settings_json(event.chat_id, DEFAULTS)}\n```")


# --- Входящие сообщения: ГС, wake-word, автоответчик ---

@client.on(events.NewMessage(incoming=True))
async def on_incoming(event: events.NewMessage.Event) -> None:
    sender = await event.get_sender()
    if isinstance(sender, User) and sender.bot:
        return

    sender_id = event.sender_id or 0
    trusted = is_trusted_user(sender_id)
    sender_label = format_sender_label(sender, trusted)
    settings = memory.get_settings(event.chat_id, DEFAULTS)

    # Расшифровка ГС (только для доверенных аккаунтов или в ЛС при включённом STT)
    text_from_voice = ""
    if event.voice and settings["transcribe_voice"] and (trusted or event.is_private):
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
                tmp_path = tmp.name
            await event.download_media(file=tmp_path)
            text_from_voice = await asyncio.to_thread(router.transcribe_audio, tmp_path)
            if text_from_voice:
                await event.reply(f"🎙 Расшифровка:\n{text_from_voice}")
        except Exception:
            pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    raw_text = (event.raw_text or "").strip() or text_from_voice
    if not raw_text or raw_text.startswith("."):
        return

    wake_prompt = extract_wake_prompt(raw_text, settings["wake_name"])
    offline_now = await is_owner_offline() if settings["offline_reply"] else False

    should_answer = False
    prompt_to_send = raw_text

    if wake_prompt is not None:
        # Вызов по имени работает и для доверенных аккаунтов, и для гостей (с разными ролями)
        should_answer = True
        prompt_to_send = wake_prompt
    elif not trusted and (settings["auto_reply"] or (offline_now and (event.is_private or event.mentioned))):
        # Автоответчик для гостей/клиентов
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
            await event.reply(reply)
    except Exception:
        pass


async def main() -> None:
    runner = await start_health_server()
    try:
        await client.start()
        await ensure_session_owner_trusted()
        await client.run_until_disconnected()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())

