"""Shapes of the JSON the API accepts. Pydantic rejects anything that does not fit."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    classes: list[str] = Field(min_length=1)

    @field_validator("classes")
    @classmethod
    def clean_classes(cls, classes: list[str]) -> list[str]:
        cleaned = [c.strip() for c in classes]
        if any(not c for c in cleaned):
            raise ValueError("class names must not be empty")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("class names must be unique")
        return cleaned


class AnnotationIn(BaseModel):
    class_name: str
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    w: float = Field(gt=0)
    h: float = Field(gt=0)
    polygon: list[list[float]] | None = None
    origin: Literal["manual", "model"] = "manual"
    proposal_id: int | None = None


class AnnotationsSave(BaseModel):
    annotations: list[AnnotationIn]
    status: Literal["in_progress", "done"] = "done"
    # Proposals the user explicitly rejected. Needed while an image is in progress:
    # then untouched proposals stay pending, and only these become "rejected".
    rejected_proposal_ids: list[int] = Field(default_factory=list)


class ProposalRequest(BaseModel):
    threshold: float = Field(default=0.2, gt=0, lt=1)
    # Optional custom prompts: prompt text -> class name, or None for a distractor.
    # Left out, the server uses the default prompts for the project's classes.
    prompts: dict[str, str | None] | None = None


class AutoLabelRequest(BaseModel):
    # Low on purpose: the browser hides weak proposals with per-class thresholds,
    # and the reviewer can still show them by lowering the confidence slider.
    threshold: float = Field(default=0.05, gt=0, lt=1)


class EventIn(BaseModel):
    image_id: int | None = None
    mode: Literal["manual", "assisted"]
    event_type: str = Field(min_length=1, max_length=50)
    payload: dict = Field(default_factory=dict)
