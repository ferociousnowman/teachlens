from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

Side = Literal["left", "right"]
Source = Literal["detected", "inferred"]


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


class Word(BaseModel):
    model_config = ConfigDict(extra="allow")
    word: str = Field(description="The spoken word without punctuation")
    start: float
    end: float
    confidence: Optional[float] = Field(None, description="Transcribe's confidence, 0..1")


class TranscriptSegment(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    start: float
    end: float
    text: str = Field(description="The words with punctuation, as one sentence or phrase")
    speaker: Optional[str] = None
    words: list[Word] = Field(default_factory=list)


class TranscriptFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: int = SCHEMA_VERSION
    language: Optional[str] = None
    duration: Optional[float] = None
    job_name: Optional[str] = Field(None, description="Amazon Transcribe job that produced it")
    source: Literal["detected"] = "detected"
    segments: list[TranscriptSegment]


FrameReason = Literal["first", "interval", "scene_change", "gesture"]


class KeyFrame(BaseModel):
    frame_id: str = Field(description="f + milliseconds, zero padded: f0005000 is the frame at 5.000 s")
    t: float
    s3_key: Optional[str] = Field(None, description="lectures/<id>/frames/<frame_id>.jpg; None in local-only runs")
    file: str = Field(description="Path relative to the lecture folder: frames/<frame_id>.jpg")
    reason: FrameReason
    width: int
    height: int
    hash: str = Field(description="256-bit difference hash, hex (for reference; duplicates are found by thumbnail)")


class FramesFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    params: dict
    frames: list[KeyFrame]


class Equation(BaseModel):
    model_config = ConfigDict(extra="allow")
    latex: str
    box: Optional[list[float]] = Field(None, description="[x0, y0, x1, y1], normalised to the full frame")


class Region(BaseModel):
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


EventType = Literal["pointing_reference", "enumeration", "emphasis", "sign"]


class Evidence(BaseModel):
    kind: Source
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


class Chunk(BaseModel):
    model_config = ConfigDict(extra="allow")
    chunk_id: str
    lecture_id: str
    topic: Optional[str] = None
    text: str
    start: float
    end: float
    frame_ids: list[str] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    gesture_summaries: list[str] = Field(default_factory=list)


class ChunksFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    chunks: list[Chunk]


class QuizQuestion(BaseModel):
    id: str
    type: Literal["mcq", "true_false"]
    question: str
    options: list[str]
    answer: int = Field(description="Index into options")
    explanation: str
    topic: Optional[str] = None
    source_time: float = Field(description="Where in the lecture the answer is taught, seconds")
    source: Literal["inferred"] = "inferred"


class QuizFile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    quiz_id: str
    lecture_id: str
    created_at: str
    model: str
    level: str
    questions: list[QuizQuestion]


class PublicQuestion(BaseModel):
    id: str
    type: Literal["mcq", "true_false"]
    question: str
    options: list[str]
    topic: Optional[str] = None


class PublicQuiz(BaseModel):
    quiz_id: str
    lecture_id: str
    level: str
    questions: list[PublicQuestion]


class QuizRequest(BaseModel):
    n: int = Field(5, ge=1, le=15)
    level: Literal["beginner", "standard", "advanced"] = "standard"


class QuizSubmission(BaseModel):
    user: str = "demo-student"
    answers: list[Optional[int]] = Field(description="Chosen option index per question, in order; None = skipped")


class QuestionResult(BaseModel):
    id: str
    chosen: Optional[int]
    answer: int
    correct: bool
    explanation: str
    source_time: float


class QuizResult(BaseModel):
    attempt_id: str
    quiz_id: str
    lecture_id: str
    user: str
    score: int
    total: int
    results: list[QuestionResult]


StageState = Literal["pending", "running", "done", "failed", "skipped"]
LectureStatus = Literal["uploading", "uploaded", "processing", "ready", "failed"]


class StageStatus(BaseModel):
    state: StageState = "pending"
    owner: str = ""
    message: str = ""
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    seconds: Optional[float] = None


class Lecture(BaseModel):
    model_config = ConfigDict(extra="allow")
    lecture_id: str
    title: str
    created_at: str
    updated_at: Optional[str] = None
    status: LectureStatus
    failed_stage: Optional[str] = None
    raw_key: Optional[str] = Field(None, description="The uploaded original, before clean-up")
    slides_key: Optional[str] = None
    video_key: Optional[str] = Field(None, description="The cleaned-up video.mp4")
    duration: Optional[float] = None
    terms: list[str] = Field(default_factory=list, description="Extra words for Transcribe's custom vocabulary")
    stages: dict[str, StageStatus] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list, description="Files ready under lectures/<id>/")


class UploadUrlRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    filename: str = Field("lecture.mp4", description="Original file name; only its extension is kept")
    content_type: str = "video/mp4"
    slides_filename: Optional[str] = Field(None, description="Set to also get an upload URL for a slide PDF")
    terms: list[str] = Field(default_factory=list, description="Technical words the lecture uses")


class PresignedUpload(BaseModel):
    url: str
    key: str
    method: Literal["PUT"] = "PUT"
    headers: dict[str, str]
    expires_in: int


class UploadUrlResponse(BaseModel):
    lecture_id: str
    video: PresignedUpload
    slides: Optional[PresignedUpload] = None


class ProcessRequest(BaseModel):
    fresh: bool = Field(False, description="Redo every stage instead of reusing files already made")


class UrlResponse(BaseModel):
    url: str
    expires_in: int


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ChatRequest(BaseModel):
    lecture_id: str
    question: str = Field(min_length=1, max_length=2000)
    at_time: Optional[float] = Field(None, description="Current playback time, for 'ask about this moment'")
    level: Literal["beginner", "standard", "advanced"] = "standard"
    history: list[ChatTurn] = Field(default_factory=list)


class Citation(BaseModel):
    start: float
    end: float
    excerpt: str
    frame_id: Optional[str] = None
    frame_url: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)


class CorrectionRequest(BaseModel):
    file: Literal["gestures", "signs", "events"]
    item_id: str
    field: Literal["label", "type", "summary"] = "label"
    new_value: str = Field(min_length=1, max_length=200)
    old_value: Optional[str] = None
    note: str = ""
    author: str = "demo-instructor"


class Correction(CorrectionRequest):
    lecture_id: str
    correction_id: str
    created_at: str
