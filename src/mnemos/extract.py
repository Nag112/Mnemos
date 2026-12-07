"""Turn an episode into candidate memories. The model is optional; the rules are not."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_DAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_DAY_NAMES = "|".join(_DAYS)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_ISO = re.compile(r"20\d{2}-\d{2}-\d{2}")


@dataclass
class Candidate:
    text: str
    tier: str
    subject: str
    entities: list[str]
    importance: int
    category: str
    expires_at: datetime | None = None
    pattern: str | None = None
    occurred_at: datetime | None = None


def extract_local(
    user_turns: list[tuple[datetime, str]],
    *,
    user_name: str,
    timezone_name: str,
    day_ends_at_hour: int,
    known_texts: list[str],
) -> list[Candidate]:
    zone = ZoneInfo(timezone_name)
    _ = known_texts  # duplicates fall through to consolidation, which confirms the existing memory
    by_subject: dict[str, Candidate] = {}
    for at, raw in user_turns:
        for sentence in _sentences(raw):
            rewritten = _third_person(_absolutize(sentence, at, zone), user_name)
            candidate = _classify(
                rewritten,
                at=at,
                zone=zone,
                day_ends_at_hour=day_ends_at_hour,
                user_name=user_name,
            )
            if candidate is None:
                continue
            by_subject[candidate.subject or candidate.text] = candidate
    return list(by_subject.values())


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split(text) if part.strip()]


def _shift_weekday(day, name: str, *, past: bool) -> datetime.date:
    target = _DAYS[name.lower()]
    if past:
        delta = (day.weekday() - target) % 7 or 7
        return day - timedelta(days=delta)
    delta = (target - day.weekday()) % 7 or 7
    return day + timedelta(days=delta)


def _absolutize(text: str, at: datetime, zone: ZoneInfo) -> str:
    day = at.astimezone(zone).date()

    def dated(match: re.Match, *, past: bool) -> str:
        return _shift_weekday(day, match.group(1), past=past).isoformat()

    text = re.sub(r"\b[Ll]ast week\b", f"the week of {(day - timedelta(days=7)).isoformat()}", text)
    text = re.sub(r"\b[Nn]ext week\b", f"the week of {(day + timedelta(days=7)).isoformat()}", text)
    text = re.sub(r"\b[Tt]his week\b", f"the week of {day.isoformat()}", text)
    text = re.sub(rf"\b[Ll]ast ({_DAY_NAMES})\b", lambda match: dated(match, past=True), text, flags=re.I)
    text = re.sub(rf"\b[Nn]ext ({_DAY_NAMES})\b", lambda match: dated(match, past=False), text, flags=re.I)
    text = re.sub(r"\b[Tt]omorrow\b", f"On {(day + timedelta(days=1)).isoformat()}", text)
    text = re.sub(r"\b[Yy]esterday\b", f"On {(day - timedelta(days=1)).isoformat()}", text)
    text = re.sub(r"\b[Tt]oday\b", f"On {day.isoformat()}", text)
    text = re.sub(r"\b[Tt]onight\b", f"On {day.isoformat()}", text)
    text = re.sub(
        rf"\b({_DAY_NAMES})\b",
        lambda match: _shift_weekday(day, match.group(1), past=False).isoformat(),
        text,
        flags=re.I,
    )
    text = re.sub(r"\bOn On\b", "On", text)
    return text


def _third_person(text: str, name: str) -> str:
    rules = (
        (r"\b[Ii] am\b", f"{name} is"),
        (r"\b[Ii]'m\b", f"{name} is"),
        (r"\b[Ii] want\b", f"{name} wants"),
        (r"\b[Ii] prefer\b", f"{name} prefers"),
        (r"\b[Ii] need\b", f"{name} needs"),
        (r"\b[Ww]e need\b", f"{name} needs"),
        (r"\b[Ww]e want\b", f"{name} wants"),
        (r"\b[Mm]y\b", f"{name}'s"),
        (r"\b[Ii]\b", name),
    )
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text)
    return text


def _subject(text: str) -> str:
    match = re.search(r"(?i)^for ([a-z0-9][a-z0-9 \-]{1,40}?)(?=,|:)", text)
    if match:
        return _singular(match.group(1).strip())
    match = re.search(r"(?i)^the ([a-z0-9-]+)\b", text)
    if match:
        return match.group(1).lower()
    match = re.search(r"(?i)travel(?:ing|ling)? to ([A-Za-z]+)", text)
    if match:
        return match.group(1).lower()
    if re.search(r"(?i)\boffice\b", text) and re.search(r"(?i)\bswipe", text):
        return "office swipe"
    return ""


def _singular(phrase: str) -> str:
    words = phrase.split()
    if words and words[-1].endswith("s") and not words[-1].endswith("ss") and len(words[-1]) > 3:
        words[-1] = words[-1][:-1]
    return " ".join(words).lower()


def _entities(text: str, user_name: str) -> list[str]:
    skip = {
        user_name.lower(),
        "on",
        "for",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }
    found = []
    for match in re.finditer(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b", text):
        token = match.group(0)
        if token.lower() in skip or token.lower() == user_name.lower():
            continue
        if token not in found:
            found.append(token)
    return found


def _expiry(at: datetime, zone: ZoneInfo, hour: int) -> datetime:
    local = at.astimezone(zone)
    end = local.replace(hour=hour, minute=0, second=0, microsecond=0)
    if local >= end:
        end = end + timedelta(days=1)
    return end


def _occurred(text: str, zone: ZoneInfo) -> datetime | None:
    match = _ISO.search(text)
    if not match:
        return None
    year, month, day = (int(part) for part in match.group(0).split("-"))
    return datetime(year, month, day, tzinfo=zone)


def _classify(text: str, *, at: datetime, zone: ZoneInfo, day_ends_at_hour: int, user_name: str) -> Candidate | None:
    lowered = text.lower()
    subject = _subject(text)
    entities = _entities(text, user_name)
    if re.search(r"\bswipe[sd]?\b", lowered) and "office" in lowered:
        when = _occurred(text, zone) or at.astimezone(zone)
        dated = text if _ISO.search(text) else f"{text.rstrip('.')} on {when.date().isoformat()}."
        return Candidate(
            text=dated,
            tier="note",
            subject=subject or "office swipe",
            entities=entities,
            importance=2,
            category="status",
            expires_at=_expiry(at, zone, day_ends_at_hour),
            pattern="office_swipe_in_time",
            occurred_at=when,
        )
    if re.search(r"\b(never|do not|don't) recommend\b", lowered):
        return Candidate(
            text=text,
            tier="directive",
            subject=subject or "standing instruction",
            entities=entities,
            importance=5,
            category="rule",
        )
    travel = re.search(r"\b(travel(?:ing|ling)?|asked for|wedding)\b", lowered)
    if travel:
        return Candidate(
            text=text,
            tier="event",
            subject=subject or "plan",
            entities=entities,
            importance=3,
            category="plan",
            occurred_at=_occurred(text, zone),
        )
    if re.search(r"\b(wants|want|prefers|prefer|needs|need)\b", lowered) or lowered.startswith("for "):
        if subject and subject not in lowered:
            text = f"For {subject}, {text}"
        return Candidate(
            text=text,
            tier="fact",
            subject=subject or "preference",
            entities=entities,
            importance=4,
            category="preference",
        )
    if _ISO.search(text):
        return Candidate(
            text=text,
            tier="event",
            subject=subject or "event",
            entities=entities,
            importance=3,
            category="event",
            occurred_at=_occurred(text, zone),
        )
    if len(text.split()) >= 6:
        return Candidate(
            text=text,
            tier="fact",
            subject=subject or "fact",
            entities=entities,
            importance=3,
            category="world",
        )
    return None
