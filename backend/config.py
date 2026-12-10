"""Application configuration and Level 2 constants."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR: Path = Path(__file__).resolve().parents[1]

INDEX_NEWS_WEIGHT: float = 0.65
INDEX_MACRO_WEIGHT: float = 0.35
INDEX_LAMBDA: float = 2.0
INDEX_WINDOW_DAYS: int = 30
TAIL_RISK_THRESHOLD: float = -4.0
TAIL_RISK_WINDOW_HOURS: float = 72.0

MACRO_WEIGHTS: dict[str, float] = {
    "xau_usd": 0.45,
    "energy_diesel": 0.25,
    "weather_seismic": 0.15,
    "usd_kgs": 0.15,
}

JERUY_COORDS: tuple[float, float] = (42.54, 72.71)
OTMOK_COORDS: tuple[float, float] = (42.33, 73.12)
USGS_RADIUS_KM: float = 250.0
USGS_MIN_MAGNITUDE: float = 3.0
HTTP_TIMEOUT_SEC: float = 10.0
MODEL_VERSION: str = "contour1-v1"


def _resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT_DIR / path).resolve()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        env_prefix="ALTYN_",
        extra="ignore",
    )

    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "ALTYN_GEMINI_API_KEY"),
    )
    offline_mode: bool = False
    use_llm: bool = False
    db_path: Path = Path("data/altyn.db")
    snapshot_path: Path = Path("data/snapshot/altyn_snapshot.db")
    artifacts_dir: Path = Path("data/artifacts")
    processed_dir: Path = Path("data/processed")
    manual_dir: Path = Path("data/manual")

    @property
    def resolved_db_path(self) -> Path:
        return _resolve_from_root(self.db_path)

    @property
    def resolved_snapshot_path(self) -> Path:
        return _resolve_from_root(self.snapshot_path)

    @property
    def resolved_artifacts_dir(self) -> Path:
        return _resolve_from_root(self.artifacts_dir)

    @property
    def resolved_processed_dir(self) -> Path:
        return _resolve_from_root(self.processed_dir)

    @property
    def resolved_manual_dir(self) -> Path:
        return _resolve_from_root(self.manual_dir)


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
