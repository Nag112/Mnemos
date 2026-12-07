from datetime import datetime, timedelta, timezone

from mnemos.scrub import scrub
from mnemos.validate import rejection

NOW = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)
JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"


def test_secrets_are_scrubbed_and_relative_time_is_rejected():
    dirty = f"The token is {JWT} and the card is 4242 4242 4242 4242."
    cleaned = scrub(dirty)
    assert JWT not in cleaned
    assert "4242" not in cleaned
    assert rejection(dirty, tier="fact", expires_at=None, now=NOW) == "secret"
    assert rejection("Charan will do it tomorrow.", tier="fact", expires_at=None, now=NOW) == "relative time"
    assert rejection("He likes it.", tier="fact", expires_at=None, now=NOW) == "pronoun fragment"
    past = NOW - timedelta(hours=1)
    assert rejection(
        "Charan swiped into the office at 11:30 AM on 2026-12-07.",
        tier="note",
        expires_at=past,
        now=NOW,
    ) == "note already expired"
    assert rejection(
        "For balaclavas, Charan wants pure cotton or merino wool.",
        tier="fact",
        expires_at=None,
        now=NOW,
    ) is None
