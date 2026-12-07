import threading
from pathlib import Path

from mnemos.buffer import Buffer


def test_claim_is_atomic_and_db_survives_reopen(tmp_path: Path):
    path = tmp_path / "buffer.db"
    buffer = Buffer(path)
    first = buffer.append_turn(
        bank="hermes",
        session_id="s",
        agent="hermes",
        at="2026-12-07T22:59:39+05:30",
        user_text="one",
        assistant_text="ack",
    )
    second = buffer.append_turn(
        bank="hermes",
        session_id="s",
        agent="hermes",
        at="2026-12-07T23:00:00+05:30",
        user_text="two",
        assistant_text="ack",
    )
    ids = [first.id, second.id]
    results: list[list[int]] = []
    barrier = threading.Barrier(2)

    def claim(episode: str) -> None:
        barrier.wait()
        got = buffer.claim_turns(ids, episode)
        results.append([turn.id for turn in got])

    threads = [threading.Thread(target=claim, args=(f"ep-{n}",)) for n in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [got for got in results if got]
    assert len(winners) == 1
    assert winners[0] == ids
    assert buffer.open_turns("hermes") == []
    buffer.close()

    reopened = Buffer(path)
    try:
        assert reopened.get_turn(first.id).status == "claimed"
        assert reopened.get_turn(first.id).user_text == "one"
    finally:
        reopened.close()
