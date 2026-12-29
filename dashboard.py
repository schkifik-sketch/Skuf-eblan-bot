"""Веб-дашборд юзербота.

Полностью самодостаточная HTML-страница (встроенный CSS + SVG, без внешних
CDN), чтобы работать в любом окружении, включая Render free. Строится из
статистики `BotStats` и `MemoryStore`, плюс контекста (аккаунт, провайдеры).

Эндпоинты (регистрируются в main.py поверх health-сервера):
    GET /            -> дашборд
    GET /api/stats   -> JSON для живого обновления
    GET /health      -> ok (для healthcheck Render)
"""

from __future__ import annotations

from typing import Any

from display import esc

REFRESH_SECONDS = 12


def _bar_chart_svg(data: list[tuple[str, int]], width: int = 760, height: int = 220) -> str:
    """Простой столбчатый график активности за 24ч в виде inline-SVG."""
    if not data:
        return "<p>нет данных</p>"
    max_val = max((v for _, v in data), default=0)
    max_val = max(max_val, 1)
    pad = 28
    plot_w = width - pad * 2
    plot_h = height - pad * 2
    n = len(data)
    gap = 4
    bar_w = max(2.0, (plot_w - gap * (n - 1)) / n)

    bars = []
    for i, (label, val) in enumerate(data):
        x = pad + i * (bar_w + gap)
        h = (val / max_val) * plot_h
        y = pad + (plot_h - h)
        color = "#3b82f6" if val > 0 else "#1f2937"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(0.5, h):.1f}" '
            f'rx="2" fill="{color}"><title>{esc(label)}: {esc(str(val))}</title></rect>'
        )
    # Ось-метки: каждые 6 часов подписываем час
    labels = []
    for i, (label, _) in enumerate(data):
        if i % 6 == 0:
            x = pad + i * (bar_w + gap)
            hh = label[11:16]
            labels.append(f'<text x="{x:.1f}" y="{height - 8}" fill="#9ca3af" font-size="10">{esc(hh)}</text>')
    # Подпись максимума
    top = (
        f'<text x="{pad}" y="14" fill="#9ca3af" font-size="10">max: {esc(str(max_val))}</text>'
    )
    svg = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" preserveAspectRatio="xMidYMid meet" '
        f'role="img" aria-label="Активность по часам">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0b1220"/>'
        f'{"".join(bars)}{"".join(labels)}{top}</svg>'
    )
    return svg


def build_stats_json(stats: Any, memory: Any, ctx: dict[str, Any]) -> dict[str, Any]:
    per_hour = memory.activity_per_hour(24)
    activity_counts = memory.activity_by_direction()
    show_preview = bool(ctx.get("show_message_preview", False))
    recent = memory.recent_messages(15)
    if not show_preview:
        # Дашборд может быть публичным: по умолчанию не отдаём текст
        # сообщений и подписи отправителей. Активность остаётся видимой.
        recent = [
            {**item, "content": "", "sender_label": ""}
            for item in recent
        ]
    return {
        "started_at": stats.started_at_iso,
        "uptime_seconds": round(stats.uptime(), 2),
        "incoming": stats.incoming,
        "outgoing": stats.outgoing,
        "llm_calls": stats.llm_calls,
        "llm_errors": stats.llm_errors,
        "voice_transcribed": stats.voice_transcribed,
        "voice_errors": stats.voice_errors,
        "total_events": memory.activity_count(),
        "activity_incoming": activity_counts.get("incoming", 0),
        "activity_outgoing": activity_counts.get("outgoing", 0),
        "total_messages": memory.count_total(),
        "by_role": memory.count_by_role(),
        "top_chats": memory.activity_by_chat(8),
        "per_hour": [{"hour": h, "count": c} for h, c in per_hour],
        "providers": list(ctx.get("providers", [])),
        "provider_status": list(ctx.get("provider_status", [])),
        "me_username": ctx.get("me_username"),
        "me_id": ctx.get("me_id"),
        "trusted_count": ctx.get("trusted_count", 0),
        "owner_away": ctx.get("owner_away", False),
        "away_minutes": ctx.get("away_minutes"),
        "message_preview": show_preview,
        "recent": recent,
    }


def _card(title: str, value: str, accent: str = "#3b82f6") -> str:
    return f"""
    <div class="card" style="border-top:3px solid {accent}">
      <div class="card-title">{esc(title)}</div>
      <div class="card-value">{esc(value)}</div>
    </div>"""


def build_dashboard_html(stats: Any, memory: Any, ctx: dict[str, Any]) -> str:
    data = build_stats_json(stats, memory, ctx)

    cards = "".join(
        [
            _card("Аптайм", stats.fmt_uptime(), "#22c55e"),
            _card("Событий", str(data["total_events"]), "#3b82f6"),
            _card("LLM-сообщений", str(data["total_messages"]), "#60a5fa"),
            _card(
                "Входящих / исходящих",
                f"{data['activity_incoming']} / {data['activity_outgoing']}",
                "#a855f7",
            ),
            _card("LLM-вызовов", str(data["llm_calls"]), "#eab308"),
            _card("Ошибок LLM", str(data["llm_errors"]), "#ef4444" if data["llm_errors"] else "#64748b"),
            _card("ГС расшифровано", str(data["voice_transcribed"]), "#14b8a6"),
            _card("Доверенных", str(data["trusted_count"]), "#06b6d4"),
            _card(
                "Владелец",
                "неактивен" if data["owner_away"] else "активен",
                "#ef4444" if data["owner_away"] else "#22c55e",
            ),
        ]
    )

    chart = _bar_chart_svg(
        [(item["hour"], item["count"]) for item in data["per_hour"]]
    )

    provider_status = data.get("provider_status") or [
        {"name": name, "available": "yes", "model": ""}
        for name in data["providers"]
    ]
    provider_items = []
    for item in provider_status:
        available = item.get("available") == "yes"
        state = "доступен" if available else "нет API-ключа"
        model = item.get("model") or "—"
        provider_items.append(
            f"<li><code>{esc(str(item.get('name', '?')))}</code> — {state} "
            f"<span class='muted'>· {esc(str(model))}</span></li>"
        )
    providers_html = "".join(provider_items) or "<li class='muted'>не настроены</li>"

    top_chats = data["top_chats"]
    chats_html = (
        "".join(
            f"<tr><td><code>{esc(str(cid))}</code></td><td>{esc(str(cnt))}</td></tr>"
            for cid, cnt in top_chats
        )
        or "<tr><td colspan='2' class='muted'>пока нет сообщений</td></tr>"
    )

    recent_rows = []
    for m in data["recent"]:
        role_cls = "role-user" if m["role"] == "user" else "role-bot"
        role_label = "👤" if m["role"] == "user" else "🤖"
        if data["message_preview"] and m["content"]:
            content = m["content"]
            if len(content) > 160:
                content = content[:160] + "…"
        else:
            content = f"chat {m.get('chat_id', '?')} · превью скрыто"
        recent_rows.append(
            f"<tr><td class='{role_cls}'>{role_label}</td>"
            f"<td class='rc'>{esc(content)}</td>"
            f"<td class='muted'>{esc(m['created_at'])}</td></tr>"
        )
    recent_html = "".join(recent_rows) or "<tr><td colspan='3' class='muted'>нет данных</td></tr>"

    away_badge = (
        "<span class='badge bad'>НЕАКТИВЕН</span>"
        if data["owner_away"]
        else "<span class='badge ok'>АКТИВЕН</span>"
    )
    me_label = f"@{data['me_username']}" if data["me_username"] else (f"id={data['me_id']}" if data["me_id"] else "—")

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skuf-eblan-bot · дашборд</title>
<meta http-equiv="refresh" content="{REFRESH_SECONDS}">
<style>
  :root {{
    --bg:#070b14; --panel:#0f172a; --panel2:#0b1220; --line:#1e293b;
    --txt:#e2e8f0; --muted:#94a3b8; --accent:#3b82f6;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:radial-gradient(1200px 600px at 70% -10%, #15233f 0%, var(--bg) 60%);
    color:var(--txt); font:15px/1.5 'Segoe UI', system-ui, sans-serif; padding:24px;
  }}
  header {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:18px; }}
  h1 {{ font-size:22px; margin:0; letter-spacing:1px; }}
  h1 .accent {{ color:var(--accent); }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .badge {{ padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .badge.ok {{ background:rgba(34,197,94,.15); color:#4ade80; }}
  .badge.bad {{ background:rgba(239,68,68,.15); color:#f87171; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:linear-gradient(180deg,var(--panel),var(--panel2)); border:1px solid var(--line);
          border-radius:14px; padding:14px 16px; }}
  .card-title {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.5px; }}
  .card-value {{ font-size:26px; font-weight:800; margin-top:4px; }}
  .panel {{ background:linear-gradient(180deg,var(--panel),var(--panel2)); border:1px solid var(--line);
           border-radius:16px; padding:18px; margin-bottom:18px; }}
  .panel h2 {{ margin:0 0 12px; font-size:15px; color:var(--muted); text-transform:uppercase; letter-spacing:.5px; }}
  .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
  @media(max-width:820px) {{ .cols {{ grid-template-columns:1fr; }} }}
  table {{ width:100%; border-collapse:collapse; }}
  th,td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); font-size:13px; }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#111a2e; padding:1px 6px; border-radius:6px; color:#93c5fd; font-size:12px; }}
  .muted {{ color:var(--muted); }}
  .role-user {{ color:#fbbf24; }}
  .role-bot {{ color:#60a5fa; }}
  .rc {{ max-width:520px; }}
  ul {{ margin:0; padding-left:18px; }}
  .foot {{ color:var(--muted); font-size:12px; text-align:center; margin-top:8px; }}
</style>
</head>
<body>
  <header>
    <div>
      <h1><span class="accent">SKUF</span>·EBLAN·BOT <span class="sub">дашборд</span></h1>
      <div class="sub">Аккаунт: <b>{esc(me_label)}</b> · обновление каждые {REFRESH_SECONDS}с · владелец {away_badge}</div>
    </div>
  </header>

  <div class="grid">{cards}</div>

  <div class="panel">
    <h2>Активность по часам (24ч, UTC)</h2>
    {chart}
  </div>

  <div class="cols">
    <div class="panel">
      <h2>Провайдеры</h2>
      <ul>{providers_html}</ul>
      <h2 style="margin-top:16px">Топ чатов по событиям</h2>
      <table><tr><th>chat_id</th><th>сообщений</th></tr>{chats_html}</table>
    </div>
    <div class="panel">
      <h2>Последние LLM-сообщения</h2>
      <table>
        <tr><th></th><th>сообщение</th><th>время</th></tr>
        {recent_html}
      </table>
    </div>
  </div>

  <div class="foot">Skuf-eblan-bot · Telegram userbot dashboard</div>
</body>
</html>"""
