from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from boto3.dynamodb.conditions import Key

from .config import TABLES, Settings


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str = "") -> str:
    return prefix + uuid.uuid4().hex[:12]


def to_dynamo(obj):
    return json.loads(json.dumps(obj), parse_float=Decimal)


def from_dynamo(obj):
    if isinstance(obj, list):
        return [from_dynamo(v) for v in obj]
    if isinstance(obj, dict):
        return {k: from_dynamo(v) for k, v in obj.items()}
    if isinstance(obj, Decimal):
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    return obj


class DB:
    def __init__(self, dynamodb, settings: Settings):
        self.t = {name: dynamodb.Table(settings.table(name)) for name in TABLES}

    def put_lecture(self, item: dict) -> None:
        self.t["lectures"].put_item(Item=to_dynamo(item))

    def get_lecture(self, lecture_id: str) -> Optional[dict]:
        item = self.t["lectures"].get_item(Key={"lecture_id": lecture_id}).get("Item")
        return from_dynamo(item) if item else None

    def list_lectures(self) -> list[dict]:
        items, kwargs = [], {}
        while True:
            page = self.t["lectures"].scan(**kwargs)
            items += page.get("Items", [])
            if "LastEvaluatedKey" not in page:
                break
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
        return sorted((from_dynamo(i) for i in items), key=lambda i: i.get("created_at", ""), reverse=True)

    def update_lecture(self, lecture_id: str, **fields) -> None:
        if not fields:
            return
        fields["updated_at"] = now_iso()
        names = {f"#f{i}": k for i, k in enumerate(fields)}
        values = {f":v{i}": v for i, v in enumerate(fields.values())}
        expr = "SET " + ", ".join(f"#f{i} = :v{i}" for i in range(len(fields)))
        self.t["lectures"].update_item(
            Key={"lecture_id": lecture_id}, UpdateExpression=expr,
            ExpressionAttributeNames=names, ExpressionAttributeValues=to_dynamo(values))

    def set_stage(self, lecture_id: str, stage: str, status: dict) -> None:
        self.t["lectures"].update_item(
            Key={"lecture_id": lecture_id},
            UpdateExpression="SET #st.#s = :v, updated_at = :u",
            ExpressionAttributeNames={"#st": "stages", "#s": stage},
            ExpressionAttributeValues=to_dynamo({":v": status, ":u": now_iso()}))

    def put_quiz(self, quiz: dict) -> None:
        self.t["quizzes"].put_item(Item=to_dynamo(quiz))

    def get_quiz(self, quiz_id: str) -> Optional[dict]:
        item = self.t["quizzes"].get_item(Key={"quiz_id": quiz_id}).get("Item")
        return from_dynamo(item) if item else None

    def put_attempt(self, attempt: dict) -> None:
        self.t["progress"].put_item(Item=to_dynamo(attempt))

    def list_attempts(self, user: str) -> list[dict]:
        res = self.t["progress"].query(KeyConditionExpression=Key("user").eq(user))
        return from_dynamo(res.get("Items", []))

    def put_correction(self, item: dict) -> None:
        self.t["corrections"].put_item(Item=to_dynamo(item))

    def list_corrections(self, lecture_id: str) -> list[dict]:
        res = self.t["corrections"].query(KeyConditionExpression=Key("lecture_id").eq(lecture_id))
        return from_dynamo(res.get("Items", []))

    def log_question(self, lecture_id: str, question: str, answerable: Optional[bool],
                     at_time: Optional[float], level: str) -> None:
        self.t["questions"].put_item(Item=to_dynamo({
            "lecture_id": lecture_id, "asked_at": f"{now_iso()}#{uuid.uuid4().hex[:6]}",
            "question": question, "answerable": answerable, "at_time": at_time, "level": level,
        }))

    def list_questions(self, lecture_id: str) -> list[dict]:
        res = self.t["questions"].query(KeyConditionExpression=Key("lecture_id").eq(lecture_id))
        return from_dynamo(res.get("Items", []))
