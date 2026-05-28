import operator
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import Annotated, TypedDict


# ──────────────────────────────────────────────
# Sub-type TypedDicts
# ──────────────────────────────────────────────

class PlanStep(TypedDict):
    step_id: str
    agent: Literal["search", "extraction", "synthesis", "orchestrator"]
    instruction: str
    depends_on: list[str]
    status: Literal["pending", "running", "done", "failed", "skipped"]
    retries: int


class CompletedStep(TypedDict):
    step_id: str
    agent: str
    output_summary: str
    tokens_used: int
    duration_seconds: float


class Source(TypedDict):
    url: str
    title: str
    snippet: str
    relevance_score: float
    extracted: bool


class Fact(TypedDict):
    fact_id: str
    claim: str
    source_url: str
    confidence: float
    confirmed_by: list[str]


class Contradiction(TypedDict):
    claim_a: str
    source_a: str
    claim_b: str
    source_b: str
    resolved: bool
    resolution_note: str


class FailureEvent(TypedDict):
    step_id: str
    agent: str
    error_type: str
    error_message: str
    timestamp: str
    action_taken: Literal["retry", "skip", "replan", "abort"]


# ──────────────────────────────────────────────
# Reducer helpers
# ──────────────────────────────────────────────

def merge_plan(existing: list, update: list | None) -> list:
    """Full replacement of the plan list when an update is provided."""
    return update if update is not None else existing


def replace_str(existing: str, update: str | None) -> str:
    """Replace a string field; keeps existing when update is None."""
    return update if update is not None else existing


def replace_int(existing: int, update: int | None) -> int:
    return update if update is not None else existing


def replace_status(existing: str, update: str | None) -> str:
    return update if update is not None else existing


# ──────────────────────────────────────────────
# Main state schema
# ──────────────────────────────────────────────

class ResearchState(TypedDict):
    session_id: str
    research_question: str
    plan: Annotated[list, merge_plan]
    current_step_index: Annotated[int, replace_int]
    completed_steps: Annotated[list, operator.add]
    sources: Annotated[list, operator.add]
    extracted_facts: Annotated[list, operator.add]
    contradictions: Annotated[list, operator.add]
    draft_brief: Annotated[str, replace_str]
    final_brief: Annotated[str, replace_str]
    failure_log: Annotated[list, operator.add]
    compression_log: Annotated[list, operator.add]
    context_summary: Annotated[str, replace_str]
    step_count: Annotated[int, replace_int]
    status: Annotated[str, replace_status]


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────

def make_initial_state(session_id: str, research_question: str) -> ResearchState:
    return ResearchState(
        session_id=session_id,
        research_question=research_question,
        plan=[],
        current_step_index=0,
        completed_steps=[],
        sources=[],
        extracted_facts=[],
        contradictions=[],
        draft_brief="",
        final_brief="",
        failure_log=[],
        compression_log=[],
        context_summary="",
        step_count=0,
        status="running",
    )


# ──────────────────────────────────────────────
# Pydantic models for structured LLM output
# ──────────────────────────────────────────────

class PlanStepModel(BaseModel):
    step_id: str = Field(description="Unique step identifier, e.g. 'search-1'")
    agent: Literal["search", "extraction", "synthesis", "orchestrator"] = Field(
        description="Which agent executes this step"
    )
    instruction: str = Field(description="Clear instruction for the agent")
    depends_on: list[str] = Field(
        default_factory=list,
        description="List of step_ids that must complete before this step",
    )


class PlanResponse(BaseModel):
    steps: list[PlanStepModel] = Field(description="Ordered list of plan steps")


class SearchQueriesResponse(BaseModel):
    queries: list[str] = Field(
        description="List of search query variants (up to 5)",
        max_length=5,
    )


class RelevanceScore(BaseModel):
    url: str
    score: float = Field(ge=0.0, le=1.0, description="Relevance score 0-1")


class RelevanceScores(BaseModel):
    scores: list[RelevanceScore]


class ExtractedClaim(BaseModel):
    claim: str = Field(description="The factual claim extracted")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence 0-1")
    supporting_quote: str = Field(description="Direct quote from source that supports this claim")


class FactExtractionResponse(BaseModel):
    claims: list[ExtractedClaim] = Field(description="All factual claims extracted from the source")


class RevisedPlanResponse(BaseModel):
    steps: list[PlanStepModel] = Field(description="Revised plan steps")
    revision_reason: str = Field(description="Brief explanation of why the plan was revised")
