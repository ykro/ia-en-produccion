from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=3, max_length=1200)
    top_k: int = Field(default=3, ge=1, le=5)
    prompt_version: str | None = Field(default=None, max_length=16)

    @field_validator("question")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La pregunta no puede estar vacía.")
        return cleaned


class CitationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=2, max_length=64)
    title: str = Field(..., min_length=2, max_length=200)
    rrf_score: float = Field(..., ge=0.0)


class GeminiRawOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    reasoning: str = Field(..., min_length=5, max_length=800)
    answer: str = Field(..., min_length=5, max_length=1500)
    cited_doc_ids: list[str]
    abstained: bool
    confidence: float = Field(..., ge=0.0, le=1.0)


class AnswerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(..., min_length=5, max_length=800)
    answer: str = Field(..., min_length=5, max_length=1500)
    citations: list[CitationItem] = Field(default_factory=list)
    abstained: bool
    abstention_reason: Literal[
        "none", "no_evidence", "injection_blocked", "provider_failure"
    ] = "none"
    confidence: float = Field(..., ge=0.0, le=1.0)
    prompt_version: str
    provider: str
    model_name: str = "local-sim"
    attempts: int = Field(default=1, ge=1)
    pii_redacted: list[str] = Field(default_factory=list)
    injection_blocked: bool = False

    @model_validator(mode="after")
    def validate_grounding_contract(self) -> "AnswerPayload":
        if self.abstained and len(self.citations) > 0:
            raise ValueError("Una respuesta abstinente no debe incluir citas.")
        if self.abstained and self.abstention_reason == "none":
            raise ValueError("Una abstención debe especificar abstention_reason.")
        if not self.abstained and len(self.citations) == 0:
            raise ValueError("Toda respuesta no abstinente requiere al menos una cita verificable.")
        if not self.abstained and self.abstention_reason != "none":
            raise ValueError("Una respuesta con evidencia debe usar abstention_reason='none'.")
        return self


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(..., min_length=3, max_length=600)
    max_steps: int = Field(default=3, ge=1, le=5)
    requested_tool: str | None = Field(default=None, max_length=64)

    @field_validator("goal")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El objetivo no puede estar vacío.")
        return cleaned


class AgentStep(BaseModel):
    step: int
    tool: str
    permission: Literal["read", "write", "guard"]
    status: Literal["executed", "blocked_approval", "rejected"]
    summary: str


class AgentResponse(BaseModel):
    tenant_id: str
    steps: list[AgentStep]
    max_steps: int
    stopped_reason: Literal["completed", "approval_required", "max_steps_reached", "rejected"]
    pending_approval: dict[str, str] | None = None
    final_answer: str
