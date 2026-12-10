"""Pydantic v2 data contracts for internal scoring, database records, and REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RawNewsIn(BaseModel):
    url: str = ""
    title: str
    text: str
    source: str
    lang: str = "ru"
    published_at: str


class CategoryScores(BaseModel):
    economic: float = Field(0.0, ge=0.0, le=5.0)
    political: float = Field(0.0, ge=0.0, le=5.0)
    social: float = Field(0.0, ge=0.0, le=5.0)
    technological: float = Field(0.0, ge=0.0, le=5.0)
    natural: float = Field(0.0, ge=0.0, le=5.0)


class EventScoreOut(BaseModel):
    cluster_id: str
    title: str
    text_excerpt: str = ""
    source: str
    sources_count: int = 1
    c_src: float = 1.0
    published_at: str
    is_relevant: int = Field(..., ge=0, le=1)
    relevance_prob: float = Field(..., ge=0.0, le=1.0)
    tone: Literal["positive", "neutral", "negative"]
    categories: CategoryScores
    impact: float = Field(..., ge=-5.0, le=5.0)
    departments: list[str] = Field(default_factory=list)
    explanation: str
    explanation_llm: str | None = None
    model_version: str = "contour1-v1"
    source_urls: list[str] = Field(default_factory=list)


class MacroPoint(BaseModel):
    indicator: str
    date: str
    raw_value: float | None = None
    meta: dict[str, object] = Field(default_factory=dict)
    normalized_score: float = Field(..., ge=-5.0, le=5.0)
    explanation: str


class FactorContribution(BaseModel):
    id: str
    kind: Literal["event", "macro", "guard"]
    label: str
    raw_score: float
    contribution: float
    departments: list[str] = Field(default_factory=list)
    published_at: str | None = None


class CategorySummaryItem(BaseModel):
    id: str
    name: str
    weight: float
    half_life_days: float
    score: float
    events_count: int
    top_departments: list[str] = Field(default_factory=list)


class MacroIndicatorSummary(BaseModel):
    id: str
    name: str
    weight: float
    date: str
    raw_value: float | None = None
    unit: str = ""
    normalized_score: float
    contribution: float
    explanation: str
    meta: dict[str, object] = Field(default_factory=dict)


class HistoryPoint(BaseModel):
    date: str
    index_value: float
    news_component: float
    macro_component: float
    tail_risk_triggered: bool = False


class IndexResponse(BaseModel):
    as_of_date: str
    current_index: float
    delta_24h: float
    news_component: float
    macro_component: float
    status_badge: Literal["norma", "pending", "avariya"]
    status_label: str
    tail_risk_guard: bool
    tail_risk_delta: float
    clip_delta: float = 0.0
    top_factors: list[FactorContribution] = Field(default_factory=list)
    other_factors_sum: float = 0.0
    history: list[HistoryPoint] = Field(default_factory=list)
    categories: list[CategorySummaryItem] = Field(default_factory=list)
    macro_indicators: list[MacroIndicatorSummary] = Field(default_factory=list)


class EventsResponse(BaseModel):
    total: int
    critical_count: int
    items: list[EventScoreOut] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    source: str = "manual"
    published_at: str | None = None
    use_llm: bool = False
    simulate_index: bool = True


class EvaluateResponse(BaseModel):
    event: EventScoreOut
    index_before: float | None = None
    index_after: float | None = None
    index_delta: float | None = None
    latency_ms: float = 0.0


class BatchEvaluateSummary(BaseModel):
    total: int
    relevant_count: int
    noise_count: int
    critical_count: int
    avg_impact: float
    department_counts: dict[str, int] = Field(default_factory=dict)


class BatchEvaluateResponse(BaseModel):
    summary: BatchEvaluateSummary
    items: list[EventScoreOut] = Field(default_factory=list)


class RefreshResponse(BaseModel):
    new_news: int = 0
    new_clusters: int = 0
    macro_updated: int = 0
    errors: list[str] = Field(default_factory=list)
    current_index: float | None = None


class HealthResponse(BaseModel):
    status: str
    offline_mode: bool
    llm_enabled: bool
    model_version: str
    events_count: int
    macro_count: int
    last_sync_at: str | None = None


class MetaResponse(BaseModel):
    departments: list[dict[str, object]]
    risk_categories: list[dict[str, object]]
    level2_weights: dict[str, object]
    metrics_report: dict[str, object]
