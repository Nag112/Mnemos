from datetime import datetime
from zoneinfo import ZoneInfo

from mnemos.records import Memory
from mnemos.format import render_block


IST = ZoneInfo("Asia/Kolkata")


def _memory(**kwargs) -> Memory:
    defaults = dict(
        id="1",
        bank="hermes",
        learned_at=datetime(2026, 10, 29, 9, 0, tzinfo=IST),
        importance=3,
    )
    defaults.update(kwargs)
    return Memory(**defaults)


def test_old_clock_time_is_not_presented_as_today_and_small_talk_is_empty():
    now = datetime(2026, 12, 7, 22, 59, tzinfo=IST)
    event = _memory(
        id="event",
        text="On 2026-06-13 Charan logged in at 12:00 PM.",
        tier="event",
        subject="login",
        learned_at=datetime(2026, 6, 13, 12, 0, tzinfo=IST),
        occurred_at=datetime(2026, 6, 13, 12, 0, tzinfo=IST),
    )
    note = _memory(
        id="note",
        text="Charan swiped into the office at 11:30 AM on 2026-12-07.",
        tier="note",
        subject="office swipe",
        learned_at=now,
        expires_at=datetime(2026, 12, 8, 4, 0, tzinfo=IST),
    )
    fact = _memory(
        id="fact",
        text="For balaclavas, Charan wants plastic-free fabric: pure cotton or merino wool, no spandex or lycra.",
        tier="fact",
        subject="balaclava",
    )
    directive = _memory(
        id="rule",
        text="Never recommend products containing spandex.",
        tier="directive",
        subject="spandex",
    )
    block = render_block(
        now=now,
        timezone_name="Asia/Kolkata",
        directives=[directive],
        today=[note],
        long_term=[fact, event],
    )
    assert "Now: Monday 2026-12-07 22:59 IST." in block
    assert "not today's plan" in block
    assert "## Today (expires on its own)" in block
    assert "11:30 AM on 2026-12-07. (until Tue 04:00)" in block
    assert "[2026-06-13] On 2026-06-13 Charan logged in at 12:00 PM." in block
    today_section, long_term = block.split("## Long-term")
    assert "12:00 PM" not in today_section
    assert render_block(now=now, timezone_name="Asia/Kolkata", directives=[], today=[], long_term=[]) == ""
