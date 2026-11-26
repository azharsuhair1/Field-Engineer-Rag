"""The only module that reads the environment (rag/.env plus process env vars)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError

RAG_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = RAG_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Changing EMBED_MODEL or EMBED_DIMENSIONS requires a full index rebuild.
    embed_model: str = "nvidia/nemotron-3.5-embed-1b:free"
    embed_dimensions: int | None = 1024
    embed_batch_size: int = 16
    embed_query_prefix: str = ""
    embed_doc_prefix: str = ""
    figure_index_mode: Literal["caption", "image"] = "caption"

    # Failure-mode experiment switches. Change one at a time; each is recorded in index_report.json
    # (index-time) or the eval report config snapshot (query-time).
    # Index-time (a rebuild is required; the retriever refuses a mismatched index):
    figure_search_text: Literal["caption", "title", "caption+title"] = "caption"  # "title" = no-caption ablation
    figure_linked_table_terms: bool = False  # append the linked parts list's part numbers/names to figure search text
    # Query-time (no rebuild):
    hybrid_bm25: bool = False  # fuse dense search with BM25 keyword search (weighted reciprocal rank fusion)
    bm25_weight: float = 0.5  # 0 = dense only, 1 = BM25 only
    hybrid_candidates: int = 50  # dense candidates fetched before fusion

    vision_model: str = "nvidia/nemotron-3.5-super-vl:free"
    text_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    figure_model: str = "nvidia/nemotron-3.5-super-vl:free"
    vision_fallback_models: str = ""
    judge_model: str = ""  # Layer B answer judge; blank = TEXT_MODEL (note: then the generator grades itself)
    reasoning_off: str = '{"enabled": false}'

    requests_per_minute: int = 18
    max_retries: int = 4
    request_timeout_s: float = 90.0

    vector_backend: Literal["qdrant", "memory"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "manual_units"

    top_k: int = 5
    min_score: float | None = None
    figure_max_side_px: int = 1600

    data_dir: Path = Path("./data")
    cors_origins: str = "http://localhost:3000"

    # OCR gate for scanned pages
    tesseract_cmd: str = ""  # blank = find it on PATH or in the standard Windows install folder
    ocr_dpi: int = 200
    ocr_min_conf: float = 60.0
    ocr_max_garbled: float = 0.35

    @property
    def resolved_tesseract_cmd(self) -> str | None:
        import shutil

        if self.tesseract_cmd.strip():
            return self.tesseract_cmd.strip().strip("\"'")
        found = shutil.which("tesseract")
        if found:
            return found
        for candidate in (Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                          Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")):
            if candidate.exists():
                return str(candidate)
        return None

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _clean_key(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().strip("\"'").strip()
        return v

    @field_validator("embed_dimensions", "min_score", mode="before")
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        if isinstance(v, str) and v.strip() == "":
            return None
        return v

    @field_validator("bm25_weight", mode="after")
    @classmethod
    def _weight_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("BM25_WEIGHT must be between 0 and 1")
        return v

    def index_variant(self) -> dict:
        """Index-time settings that change what gets embedded. Stored in the index report and checked at query time."""
        return {"figure_index_mode": self.figure_index_mode, "figure_search_text": self.figure_search_text,
                "figure_linked_table_terms": self.figure_linked_table_terms}

    def retrieval_variant(self) -> dict:
        return {"hybrid_bm25": self.hybrid_bm25, "bm25_weight": self.bm25_weight if self.hybrid_bm25 else None,
                "hybrid_candidates": self.hybrid_candidates if self.hybrid_bm25 else None}

    @field_validator("data_dir", mode="after")
    @classmethod
    def _resolve_data_dir(cls, v: Path) -> Path:
        return v if v.is_absolute() else (RAG_DIR / v).resolve()

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.vision_fallback_models.split(",") if m.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def reasoning_off_param(self) -> dict:
        try:
            value = json.loads(self.reasoning_off)
        except json.JSONDecodeError as e:
            raise ConfigError(f"REASONING_OFF is not valid JSON: {e}", fix="e.g. REASONING_OFF={\"enabled\": false}")
        if not isinstance(value, dict):
            raise ConfigError("REASONING_OFF must be a JSON object", fix="e.g. REASONING_OFF={\"enabled\": false}")
        return value

    def model_for_role(self, role: str) -> str:
        return {
            "embed": self.embed_model,
            "vision": self.vision_model,
            "text": self.text_model,
            "figure": self.figure_model,
            "judge": self.judge_model.strip() or self.text_model,
        }[role]

    def require_api_key(self) -> str:
        if not self.openrouter_api_key:
            raise ConfigError(
                "OPENROUTER_API_KEY is missing or blank.",
                fix=f"Copy rag/.env.example to {ENV_FILE} and set OPENROUTER_API_KEY "
                "(create a key at https://openrouter.ai/keys).",
            )
        return self.openrouter_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
