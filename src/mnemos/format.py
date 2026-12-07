"""The injection block. Old dates stay history; today comes only from live notes."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from mnemos.records import Memory

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_WEEKDAYS_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


_HEADER = (
    "# Memory\n"
    "Now: {now}. Long-term memories are dated by when they were learned.\n"
    "Dates and clock times inside them are history, not today's plan. "
    "If two disagree, the newer wins.\n"
    "For anything about today, use only the Today notes and what the user says now."
)


def format_now(now: datetime, timezone_name: str) -> str:
    local = now.astimezone(ZoneInfo(timezone_name))
    label = local.tzname() or timezone_name
    weekday = _WEEKDAYS[local.weekday()]
    return f"{weekday} {local.strftime('%Y-%m-%d %H:%M')} {label}"


def _until(memory: Memory, timezone_name: str) -> str:
    if memory.expires_at is None:
        return ""
    local = memory.expires_at.astimezone(ZoneInfo(timezone_name))
    weekday = _WEEKDAYS_SHORT[local.weekday()]
    return f" (until {weekday} {local.strftime('%H:%M')})"


def _learned(memory: Memory, timezone_name: str) -> str:
    local = memory.learned_at.astimezone(ZoneInfo(timezone_name))
    return local.strftime("%Y-%m-%d")


def render_block(
    *,
    now: datetime,
    timezone_name: str,
    directives: list[Memory],
    today: list[Memory],
    long_term: list[Memory],
) -> str:
    if not directives and not today and not long_term:
        return ""
    lines = [_HEADER.format(now=format_now(now, timezone_name))]
    if directives:
        lines.append("")
        lines.append("## Standing instructions")
        for memory in directives:
            lines.append(f"- {memory.text}")
    if today:
        lines.append("")
        lines.append("## Today (expires on its own)")
        for memory in today:
            lines.append(f"- {memory.text}{_until(memory, timezone_name)}")
    if long_term:
        lines.append("")
        lines.append("## Long-term")
        for memory in long_term:
            lines.append(f"- [{_learned(memory, timezone_name)}] {memory.text}")
    return "\n".join(lines) + "\n"
