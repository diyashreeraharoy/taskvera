from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Recurrence = Literal["none", "monthly", "yearly"]


class BillCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    amount: float = Field(ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    due_date: date
    is_autopay: bool = False
    recurrence: Recurrence = "none"
    remind_days_before: int | None = Field(default=None, ge=0, le=60)


class BillUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    amount: float | None = Field(default=None, ge=0)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    due_date: date | None = None
    is_autopay: bool | None = None
    recurrence: Recurrence | None = None
    remind_days_before: int | None = Field(default=None, ge=0, le=60)
    is_paid: bool | None = None


class BillOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    amount: float
    currency: str
    due_date: date
    is_autopay: bool
    recurrence: Recurrence
    is_paid: bool
    paid_at: datetime | None
    remind_days_before: int | None
    source: str