"""Data contracts for Member 1's files, and the inputs Member 1 reads.

This is a proposal for backend/app/contracts.py: Member 2 moves these models there
once the team repo exists, and this module then re-exports them.

Conventions shared by every file:
- Times are seconds (float) on the cleaned-up video's clock.
- Image coordinates are normalised to the full video frame: x to the right, y down, 0..1.
- "left" and "right" are the person's own hands.
- Every result carries `source`: "detected" (a model or rule) or "inferred" (combined or LLM).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

Side = Literal["left", "right"]


# ---------------------------------------------------------------- landmarks.json.gz

class VideoInfo(BaseModel):
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration: float


class HandObs(BaseModel):
    side: Side
    score: Optional[float] = Field(None, description="MediaPipe handedness score; None when the model gives none (holistic)")
    source: Literal["crop", "full", "holistic"]
    pts: list[list[float]] = Field(description="21 x [x, y, z], normalised image coordinates")
    world: list[list[float]] = Field(description="21 x [x, y, z], metres, centred on the hand")


class FrameObs(BaseModel):
    t: float
    pose: Optional[list[list[float]]] = Field(None, description="33 x [x, y, z, visibility], normalised image coordinates")
    hands: list[HandObs] = Field(default_factory=list)


class LandmarksFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    video: VideoInfo
    sample_fps: float
    mirrored: bool
    strategy: Literal["crop", "full", "auto", "holistic"]
    frames: list[FrameObs]


# ---------------------------------------------------------------- gestures.json

GestureLabel = Literal[
    "point", "two", "three", "four", "open_palm", "fist",
    "thumbs_up", "thumbs_down", "pinch", "raised_hand", "emphasis",
]


class PointingGeometry(BaseModel):
    fingertip: list[float] = Field(description="[x, y] index fingertip, normalised, median over the event")
    direction: list[float] = Field(description="[dx, dy] unit vector from index knuckle to tip, in pixels")


class GestureEvent(BaseModel):
    id: str
    start: float
    end: float
    label: GestureLabel
    hand: Optional[Side] = None
    score: float
    finger_count: Optional[int] = None
    pointing: Optional[PointingGeometry] = None
    source: Literal["detected"] = "detected"


class GesturesFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    video: VideoInfo
    params: dict
    score_meaning: dict[str, str]
    stats: dict
    events: list[GestureEvent]


# ---------------------------------------------------------------- signs.json

class SignEvent(BaseModel):
    id: str
    start: float
    end: float
    label: str
    score: float
    hand: Optional[Side] = None
    source: Literal["detected"] = "detected"


class SignsFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    model: str
    vocabulary: list[str]
    threshold: float
    score_meaning: str
    events: list[SignEvent]


# ---------------------------------------------------------------- inputs from Members 2 and 3

class Word(BaseModel):
    model_config = ConfigDict(extra="allow")
    word: str
    start: float
    end: float
    confidence: Optional[float] = None


class TranscriptSegment(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    words: list[Word] = Field(default_factory=list)


class TranscriptFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    segments: list[TranscriptSegment]


class Equation(BaseModel):
    model_config = ConfigDict(extra="allow")
    latex: str
    box: Optional[list[float]] = Field(None, description="[x0, y0, x1, y1], normalised to the full frame")


class Region(BaseModel):
    """Any other boxed thing on the board or slide (text line, diagram part)."""
    model_config = ConfigDict(extra="allow")
    kind: str = "text"
    text: str = ""
    box: list[float]


class VisualFrame(BaseModel):
    model_config = ConfigDict(extra="allow")
    frame_id: str
    t: float
    content_types: list[str] = Field(default_factory=list)
    description: str = ""
    equations: list[Equation] = Field(default_factory=list)
    regions: list[Region] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class VisualsFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    frames: list[VisualFrame]


# ---------------------------------------------------------------- events.json (the fused timeline)

EventType = Literal["pointing_reference", "enumeration", "emphasis", "sign"]


class Evidence(BaseModel):
    kind: Literal["detected", "inferred"]
    source: Literal["gesture", "speech", "sign", "geometry", "visual"]
    ref: Optional[str] = None
    score: Optional[float] = None
    detail: str


class Target(BaseModel):
    kind: str
    text: str
    box: list[float]
    frame_id: str


class TeachingEvent(BaseModel):
    id: str
    start: float
    end: float
    type: EventType
    summary: str
    score: Optional[float] = None
    modalities: list[str]
    evidence: list[Evidence]
    segment_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    items: list[str] = Field(default_factory=list)
    target: Optional[Target] = None
    source: Literal["inferred"] = "inferred"


class EventsFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    params: dict
    score_meaning: str
    events: list[TeachingEvent]
