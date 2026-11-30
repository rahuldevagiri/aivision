"""Shapes of the JSON the API accepts. Pydantic rejects anything that does not fit."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def clean_texts(texts: list[str]) -> list[str]:
    """Strip spaces, drop empty entries and repeats, keep the order."""
    cleaned = []
    for text in texts:
        text = text.strip()
        if text and text.lower() not in {c.lower() for c in cleaned}:
            cleaned.append(text)
    return cleaned


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    # The first labels. Optional: labels can be added, renamed and removed later.
    classes: list[str] = Field(default_factory=list)

    @field_validator("classes")
    @classmethod
    def clean_classes(cls, classes: list[str]) -> list[str]:
        cleaned = [c.strip() for c in classes]
        if any(not c for c in cleaned):
            raise ValueError("label names must not be empty")
        if len({c.lower() for c in cleaned}) != len(cleaned):
            raise ValueError("label names must be unique")
        return cleaned


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    ignore_prompts: list[str] | None = None
    model: str | None = None   # "owlv2-base" or the name of a trained model; left out = unchanged

    @field_validator("ignore_prompts")
    @classmethod
    def clean(cls, texts: list[str] | None) -> list[str] | None:
        return None if texts is None else clean_texts(texts)


HEX_COLOR = r"^#[0-9a-fA-F]{6}$"


class LabelIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    color: str | None = Field(default=None, pattern=HEX_COLOR)
    prompts: list[str] = Field(default_factory=list)   # empty: the model is asked for "a <name>"
    threshold: float = Field(default=0.2, gt=0, lt=1)

    @field_validator("name")
    @classmethod
    def strip_name(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("label name must not be empty")
        return name.strip()

    @field_validator("prompts")
    @classmethod
    def clean_prompts(cls, prompts: list[str]) -> list[str]:
        return clean_texts(prompts)


class LabelUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    color: str | None = Field(default=None, pattern=HEX_COLOR)
    prompts: list[str] | None = None
    threshold: float | None = Field(default=None, gt=0, lt=1)

    @field_validator("name")
    @classmethod
    def strip_name(cls, name: str | None) -> str | None:
        if name is not None and not name.strip():
            raise ValueError("label name must not be empty")
        return None if name is None else name.strip()

    @field_validator("prompts")
    @classmethod
    def clean_prompts(cls, prompts: list[str] | None) -> list[str] | None:
        return None if prompts is None else clean_texts(prompts)


class LabelOrder(BaseModel):
    label_ids: list[int]


class LabelSet(BaseModel):
    """A whole label set as a file: exported from one project, imported into another."""
    labels: list[LabelIn]
    ignore_prompts: list[str] = Field(default_factory=list)

    @field_validator("ignore_prompts")
    @classmethod
    def clean(cls, texts: list[str]) -> list[str]:
        return clean_texts(texts)


class AnnotationIn(BaseModel):
    class_name: str
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    w: float = Field(gt=0)
    h: float = Field(gt=0)
    polygon: list[list[float]] | None = None
    origin: Literal["manual", "model", "sam"] = "manual"   # drawn by hand, suggested by a detector, outlined by SAM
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


class SegmentRequest(BaseModel):
    """A SAM prompt: clicks ([x, y, 1] on the object, [x, y, 0] on what is not the object)
    and/or a box [x, y, w, h], all in image pixels."""
    points: list[tuple[float, float, int]] = Field(default_factory=list, max_length=50)
    box: tuple[float, float, float, float] | None = None

    @field_validator("points")
    @classmethod
    def labels_are_0_or_1(cls, points):
        if any(label not in (0, 1) for _, _, label in points):
            raise ValueError("a point's label must be 1 (object) or 0 (not the object)")
        return points


class AutoLabelRequest(BaseModel):
    # Low on purpose: the browser hides weak proposals with per-class thresholds,
    # and the reviewer can still show them by lowering the confidence slider.
    threshold: float = Field(default=0.01, gt=0, lt=1)
    # "new": only untouched images. "unfinished": every image not marked done that has no
    # suggestions waiting yet, including images with some boxes drawn by hand.
    scope: Literal["new", "unfinished"] = "new"


class EventIn(BaseModel):
    image_id: int | None = None
    mode: Literal["manual", "assisted"]
    event_type: str = Field(min_length=1, max_length=50)
    payload: dict = Field(default_factory=dict)
