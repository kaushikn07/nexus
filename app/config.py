"""Nexus configuration. Every external service is optional at boot so the app can
degrade gracefully (and so unit tests run with no credentials)."""
import os
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    app_name: str = "Nexus"
    app_version: str = "2.0.0"
    debug: bool = False

    # --- Postgres + pgvector (relational facts + dense vectors) ---
    database_url: str = ""

    # --- Neo4j (entity/relationship graph) ---
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # --- Redis (3-level query cache) ---
    redis_url: str = ""

    # --- LLM + embeddings (Gemini free tier) ---
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    llm_model: str = "gemini-3-flash-preview"
    llm_model_fast: str = "gemini-3.1-flash-lite"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 384
    embed_fallback: bool = False   # deterministic hashing vectors, dev/tests only
    embed_dir: str = Field(default_factory=lambda: os.environ.get("NEXUS_ONNX_DIR", "/models/minilm"))

    # --- Faithfulness (DeBERTa NLI) ---
    hf_token: str = ""
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    faithfulness_gate: float = 0.75

    # --- retrieval / agent ---
    top_k_dense: int = 6
    top_k_keyword: int = 6
    top_k_graph: int = 6
    top_k_sql: int = 20
    rrf_k: int = 60
    max_react_steps: int = 4
    chunk_tokens: int = 350
    parent_tokens: int = 1200
    chunk_overlap: int = 60
    semantic_cache_threshold: float = 0.95
    exact_cache_ttl: int = 3600
    semantic_cache_ttl: int = 3600
    plan_cache_ttl: int = 21600
    embed_cache_ttl: int = 604800

    @property
    def pg_enabled(self) -> bool:
        return bool(self.database_url)

    @property
    def neo_enabled(self) -> bool:
        return bool(self.neo4j_uri and self.neo4j_password)

    @property
    def redis_enabled(self) -> bool:
        return bool(self.redis_url)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
