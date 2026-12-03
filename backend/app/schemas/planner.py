from datetime import date, datetime
from pydantic import BaseModel


class PlanRequest(BaseModel):
    plan_date: date
    instructions: str | None = None


class PlanBlock(BaseModel):
    task_id: int
    start: datetime
    end: datetime
    reason: str


class PlanOut(BaseModel):
    summary: str
    blocks: list[PlanBlock]