from datetime import datetime, timedelta, timezone

from mnemos.rank import final_score, select_memories
from mnemos.records import Memory


def _memory(**kwargs) -> Memory:
    defaults = dict(
        id="m",
        bank="hermes",
        text="A memory about cotton balaclavas for cold rides.",
        tier="fact",
        subject="balaclava",
        importance=3,
        learned_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    defaults.update(kwargs)
    return Memory(**defaults)


def test_newer_subject_wins_and_events_decay():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    older = _memory(id="old", learned_at=now - timedelta(days=40), text="Charan wanted wool balaclavas last season only.")
    newer = _memory(id="new", learned_at=now, text="Charan wants cotton balaclavas with no spandex at all.")
    noise = _memory(id="noise", subject="fans", text="The fan curve on jarvis stays quiet overnight always.", tier="fact")
    event = _memory(
        id="event",
        tier="event",
        subject="login",
        text="On 2026-06-13 Charan logged in at 12:00 PM.",
        learned_at=datetime(2026, 6, 13, tzinfo=timezone.utc),
        occurred_at=datetime(2026, 6, 13, tzinfo=timezone.utc),
    )
    fact = _memory(id="fact", subject="wool", text="Charan prefers merino wool for winter balaclavas.")
    assert final_score(fact, 0.8, now, event_half_life_days=90, note_half_life_days=1) == final_score(
        fact, 0.8, now - timedelta(days=400), event_half_life_days=90, note_half_life_days=1
    )
    old_event_score = final_score(event, 0.8, now, event_half_life_days=90, note_half_life_days=1)
    fresh = event.model_copy(update={"occurred_at": now, "learned_at": now})
    fresh_score = final_score(fresh, 0.8, now, event_half_life_days=90, note_half_life_days=1)
    assert fresh_score > old_event_score

    selected = select_memories(
        [
            (older, 0.9, 0.9),
            (newer, 0.4, 0.5),
            (noise, 0.1, 0.2),
        ],
        now=now,
        threshold=0.25,
        max_items=12,
        max_tokens=600,
    )
    ids = [memory.id for memory, _score in selected]
    assert ids == ["new"]
