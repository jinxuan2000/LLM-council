from typing import Any

from pydantic import BaseModel, Field, field_validator


DEFAULT_MODELS = [
    "deepseek/deepseek-v4-flash",
    "xiaomi/mimo-v2.5",
]

MODEL_FALLBACKS = {}

TOPIC_KEYS = [
    "main_answer",
    "benefit",
    "risk",
    "tradeoff",
    "historical_evidence",
    "recommendation",
]


class Citation(BaseModel):
    url: str = Field(min_length=1)
    title: str = ""

    @field_validator("url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("citation url must be absolute http(s)")
        return value


class Claim(BaseModel):
    topic_key: str = Field(min_length=2, max_length=40)
    topic: str = Field(min_length=2, max_length=120)
    stance: str = Field(min_length=2, max_length=40)
    claim: str = Field(min_length=8, max_length=800)
    confidence: float = Field(ge=0, le=1)
    citations: list[Citation] = Field(min_length=1)

    @field_validator("topic", "stance", "claim")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return " ".join(value.strip().split())

    @field_validator("stance")
    @classmethod
    def normalize_stance(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("topic_key")
    @classmethod
    def validate_topic_key(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in TOPIC_KEYS:
            raise ValueError(f"topic_key must be one of {', '.join(TOPIC_KEYS)}")
        return normalized


class ModelOutput(BaseModel):
    model: str
    claims: list[Claim]
    annotations: list[dict[str, Any]] = Field(default_factory=list)


class RejectedOutput(BaseModel):
    model: str
    reason: str


class ConsensusItem(BaseModel):
    topic_key: str = ""
    topic: str
    stance: str
    claim: str
    confidence: float
    consensus_score: float
    supporting_models: list[str]
    citations: list[Citation]
    conflicting_stances: dict[str, list[str]] = Field(default_factory=dict)


class DisagreementViewpoint(BaseModel):
    stance: str
    claim: str
    confidence: float
    models: list[str]
    citations: list[Citation]


class DisagreementItem(BaseModel):
    topic_key: str = ""
    topic: str
    stances: dict[str, list[str]]
    viewpoints: list[DisagreementViewpoint] = Field(default_factory=list)
    claims: list[Claim]


class CouncilReport(BaseModel):
    models: list[str]
    strong_consensus: list[ConsensusItem] = Field(default_factory=list)
    partial_consensus: list[ConsensusItem] = Field(default_factory=list)
    disagreements: list[DisagreementItem] = Field(default_factory=list)
    insufficient_support: list[ConsensusItem] = Field(default_factory=list)
    rejected_outputs: list[RejectedOutput] = Field(default_factory=list)


class CouncilRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=4000)
    models: list[str] | None = None


class DeepenRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=4000)
    topic: str = Field(min_length=2, max_length=120)
    stances: dict[str, list[str]]
    models: list[str] | None = None
    existing_claims: list[ConsensusItem] = Field(default_factory=list)


class DeepenResponse(BaseModel):
    topic: str
    round_cap: int
    consensus_changed: bool
    summary: str
    report: CouncilReport
