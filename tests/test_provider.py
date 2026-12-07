import importlib.util
from pathlib import Path


def _provider_class():
    path = Path(__file__).resolve().parents[1] / "examples" / "hermes_provider.py"
    spec = importlib.util.spec_from_file_location("hermes_provider", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MnemosProvider


def test_prefetch_is_empty_when_mnemos_is_down(tmp_path: Path):
    provider = _provider_class()(
        "http://127.0.0.1:9",
        "hermes-dev-key",
        timeout=0.2,
        queue_path=tmp_path / "queue.json",
    )
    assert provider.prefetch("what balaclava?") == ""
    provider.sync_turn("session", "2026-12-07T23:00:00+05:30", "remember cotton", "ok")
    queued = (tmp_path / "queue.json").read_text()
    assert "remember cotton" in queued
    provider.close()
