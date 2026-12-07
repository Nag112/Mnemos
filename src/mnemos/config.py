"""Load /data/mnemos/config.yaml. Defaults match the service spec."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8890


class KeyConfig(BaseModel):
    name: str
    token: str
    banks: list[str] = Field(default_factory=lambda: ["*"])
    scope: Literal["agent", "admin"] = "agent"


class BankConfig(BaseModel):
    user_name: str = "Charan"
    timezone: str = "Asia/Kolkata"
    day_ends_at_hour: int = 4
    missions: list[str] = Field(default_factory=list)


class QdrantConfig(BaseModel):
    url: str | None = None
    path: str = "./data/qdrant"
    api_key: str | None = None


class EmbedConfig(BaseModel):
    url: str = "http://127.0.0.1:9099/v1"
    model: str = "google/embeddinggemma-2"
    local_fallback: bool = True
    local_dim: int = 384
    timeout_s: float = 2.0


class RerankConfig(BaseModel):
    url: str = "http://127.0.0.1:9098"
    model: str = "BAAI/bge-reranker-large"
    local_fallback: bool = True
    timeout_s: float = 2.0


class WriterConfig(BaseModel):
    url: str = "http://127.0.0.1:4000/v1"
    model: str = "qwen4-35b-a3b"
    key_env: str = "LITELLM_MASTER_KEY"
    fallback: str = "qwen4exp"
    local_fallback: bool = True
    extra_body: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = 60.0


class EpisodeConfig(BaseModel):
    idle_minutes: int = 20
    max_turns: int = 16
    context_turns: int = 4
    max_attempts: int = 8
    raw_turn_keep_days: int = 3


class RecallConfig(BaseModel):
    dense_k: int = 40
    sparse_k: int = 40
    rerank_threshold: float = 0.25
    max_items: int = 12
    max_tokens: int = 600
    event_half_life_days: float = 90
    note_half_life_days: float = 1
    query_rewrite: bool = False


class ConsolidateConfig(BaseModel):
    similar_cosine: float = 0.85
    neighbours: int = 8
    duplicate_cosine: float = 0.92


class HabitConfig(BaseModel):
    min_days: int = 5
    refresh_days: int = 7
    keep_days: int = 30


class MaintenanceConfig(BaseModel):
    hour: int = 3
    minute: int = 0
    stale_days: int = 180
    stale_importance_max: int = 2


class Settings(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    data_dir: str = "./data"
    keys: list[KeyConfig] = Field(default_factory=list)
    banks: dict[str, BankConfig] = Field(
        default_factory=lambda: {"hermes": BankConfig()}
    )
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    models: dict[str, Any] = Field(default_factory=dict)
    embed: EmbedConfig = Field(default_factory=EmbedConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    writer: WriterConfig = Field(default_factory=WriterConfig)
    episodes: EpisodeConfig = Field(default_factory=EpisodeConfig)
    recall: RecallConfig = Field(default_factory=RecallConfig)
    consolidate: ConsolidateConfig = Field(default_factory=ConsolidateConfig)
    habits: HabitConfig = Field(default_factory=HabitConfig)
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)

    def bank(self, name: str) -> BankConfig:
        if name in self.banks:
            return self.banks[name]
        return BankConfig()

    def resolved_data_dir(self, base: Path | None = None) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            path = (base or Path.cwd()) / path
        return path


def load_settings(path: str | Path) -> Settings:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    models = raw.get("models") or {}
    if "embed" in models and "embed" not in raw:
        raw["embed"] = models["embed"]
    if "rerank" in models and "rerank" not in raw:
        raw["rerank"] = models["rerank"]
    if "writer" in models and "writer" not in raw:
        raw["writer"] = models["writer"]
    return Settings.model_validate(raw)
