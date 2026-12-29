"""Визуал юзербота: цветная консоль (rich) + HTML-хелперы для Telegram.

Отдельный модуль, чтобы основной код (main.py) оставался читаемым, а
оформление можно было менять в одном месте.
"""

import logging
from html import escape as _html_escape
from typing import Iterable, Sequence

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Единый консоль-объект rich — используем его для баннера и прочего вывода.
console = Console()

LOG_STYLES = {
    "bot": "bold cyan",
    "tg": "bold magenta",
    "llm": "bold green",
    "stt": "bold yellow",
    "warn": "bold red",
}


def setup_logging(level: int = logging.INFO) -> None:
    """Заменяет стандартный basicConfig на цветной RichHandler.

    RichHandler сам раскрашивает уровни и делает читаемые traceback'и.
    """
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=console,
                rich_tracebacks=True,
                tracebacks_show_locals=False,
                markup=False,
                show_path=False,
            )
        ],
        force=True,
    )


# --- Баннер при старте ------------------------------------------------------

BANNER_TITLE = "S K U F · E B L A N · B O T"
BANNER_SUBTITLE = (
    "Telegram userbot · LLM-автоответчик · расшифровка ГС · wake-word · live-дашборд"
)


def _config_table(rows: Sequence[tuple[str, str]]) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="right", style="bold cyan", no_wrap=True)
    table.add_column(style="white")
    for key, val in rows:
        table.add_row(key, val)
    return table


def print_banner(
    username: str,
    user_id: int | None,
    providers: Iterable[str],
    config_rows: Sequence[tuple[str, str]],
) -> None:
    provider_list = list(providers)
    providers_text = ", ".join(provider_list) if provider_list else "— нет (нейронка выключена)"
    subtitle = Text(BANNER_SUBTITLE, style="dim")
    identity = Text()
    identity.append("Аккаунт: ", style="bold cyan")
    account_label = f"@{username}" if username else "(без юзернейма)"
    identity.append(account_label, style="bold white")
    if user_id:
        identity.append(f"  (id={user_id})", style="dim")
    identity.append("\nПровайдеры: ", style="bold cyan")
    identity.append(providers_text, style="bold green")

    body = Table.grid(padding=(0, 0))
    body.add_row(identity)
    body.add_row(_config_table(config_rows))

    panel = Panel(
        body,
        title=Text(BANNER_TITLE, style="bold white on blue"),
        subtitle=subtitle,
        border_style="blue",
        padding=(1, 2),
    )
    console.print(panel)
    console.rule("[bold blue]Запуск", style="blue")


# --- HTML-хелперы для Telegram ----------------------------------------------

def esc(text: str) -> str:
    """Безопасно экранирует текст для Telegram HTML и HTML-дашборда."""
    s = "" if text is None else str(text)
    return _html_escape(s, quote=True)


def bold(text: str) -> str:
    return f"<b>{esc(text)}</b>"


def italic(text: str) -> str:
    return f"<i>{esc(text)}</i>"


def code(text: str) -> str:
    return f"<code>{esc(text)}</code>"


def pre(text: str) -> str:
    return f"<pre>{esc(text)}</pre>"


def quote(text: str) -> str:
    return f"<blockquote>{esc(text)}</blockquote>"


def user_link(user_id: int, label: str) -> str:
    return f'<a href="tg://user?id={user_id}">{esc(label)}</a>'


def kv(key: str, value: str) -> str:
    """Строка «ключ: значение» с жирным ключом."""
    return f"<b>{esc(key)}:</b> {esc(value)}"


def divider(char: str = "•", width: int = 18) -> str:
    """Невидимый-но-читаемый разделитель из буллитов для визуальных блоков."""
    return f"<i>{esc(char * width)}</i>"
