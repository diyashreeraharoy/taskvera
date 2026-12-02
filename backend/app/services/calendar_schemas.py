from datetime import date, datetime, time, timedelta, timezone, tzinfo
import re
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


CalendarEventCategory = Literal[
    "work_meeting",
    "appointment",
    "interview",
    "deadline_milestone",
    "bill_or_admin",
    "personal",
    "education",
    "travel",
    "social",
    "other",
]

CalendarActionType = Literal[
    "create_event",
    "update_event",
    "reschedule_event",
    "cancel_event",
]

MAX_CALENDAR_TEXT_LENGTH = 5000
MAX_EXISTING_EVENTS = 500
MAX_PARTICIPANTS = 50

# Fallback fixed offsets when host OS lacks tzdata (e.g., minimal Windows Python).
# System ZoneInfo is always preferred first when available.
_FALLBACK_TIMEZONES: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "ASIA/KOLKATA": 330,
    "ASIA/CALCUTTA": 330,
    "ASIA/TOKYO": 540,
    "ASIA/SINGAPORE": 480,
    "ASIA/DUBAI": 240,
    "EUROPE/LONDON": 0,
    "EUROPE/PARIS": 60,
    "EUROPE/BERLIN": 60,
    "AMERICA/NEW_YORK": -300,
    "AMERICA/CHICAGO": -360,
    "AMERICA/DENVER": -420,
    "AMERICA/LOS_ANGELES": -480,
    "AUSTRALIA/SYDNEY": 600,
}

_OFFSET_PATTERN = re.compile(r"^(?:UTC)?([+-])(\d{2}):(\d{2})$", re.IGNORECASE)


def resolve_timezone(tz_name: str) -> tzinfo:
    """
    Resolve an IANA timezone name or UTC offset string into a tzinfo object.

    Prefers standard library ZoneInfo; falls back to explicit fixed offsets
    when host tzdata is unavailable. Rejects unknown timezone identifiers.
    """

    if not isinstance(tz_name, str) or not tz_name.strip():
        raise ValueError("A valid timezone string is required.")

    cleaned = tz_name.strip()

    try:
        return ZoneInfo(cleaned)
    except ZoneInfoNotFoundError:
        pass

    upper = cleaned.upper()
    if upper in _FALLBACK_TIMEZONES:
        minutes = _FALLBACK_TIMEZONES[upper]
        return timezone.utc if minutes == 0 else timezone(timedelta(minutes=minutes))

    match = _OFFSET_PATTERN.fullmatch(cleaned)
    if match:
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        mins = int(match.group(3))
        if hours > 23 or mins > 59:
            raise ValueError("Timezone offset is out of valid range.")
        offset = timedelta(hours=hours, minutes=mins) * sign
        return timezone(offset)

    raise ValueError(f"Unsupported or invalid timezone: {cleaned}")


def ensure_aware_datetime(
    dt_value: datetime | str,
    default_timezone: str = "UTC",
) -> datetime:
    """
    Parse an ISO-8601 string or datetime and ensure it is timezone-aware.
    """

    if isinstance(dt_value, str):
        raw = dt_value.strip()
        if not raw:
            raise ValueError("Datetime string cannot be blank.")
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            raise ValueError("Datetime must be a valid ISO-8601 string.") from None
    elif isinstance(dt_value, datetime):
        parsed = dt_value
    else:
        raise ValueError("Datetime must be a datetime object or ISO-8601 string.")

    if parsed.tzinfo is None:
        tz = resolve_timezone(default_timezone)
        return parsed.replace(tzinfo=tz)

    return parsed


def combine_local_date_time(
    event_date: date,
    event_time: time,
    tz_name: str,
) -> datetime:
    """Combine date and time in the specified timezone into an aware datetime."""

    tz = resolve_timezone(tz_name)
    return datetime(
        event_date.year,
        event_date.month,
        event_date.day,
        event_time.hour,
        event_time.minute,
        event_time.second,
        tzinfo=tz,
    )


def parse_hhmm(value: str) -> time:
    """Validate and parse strict 24-hour HH:MM time strings."""

    if not isinstance(value, str) or not re.fullmatch(r"\d{2}:\d{2}", value.strip()):
        raise ValueError("Time must use HH:MM format.")
    return time.fromisoformat(value.strip())


def parse_yyyy_mm_dd(value: str) -> date:
    """Validate and parse strict YYYY-MM-DD date strings."""

    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        raise ValueError("Date must use YYYY-MM-DD format.")
    return date.fromisoformat(value.strip())


class ExistingCalendarEvent(BaseModel):
    """
    Normalized existing calendar event supplied by Person 1's backend.

    AI services never call Google Calendar APIs directly.
    """

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=300)
    title: str = Field(default="Busy", max_length=300)
    start_at: datetime | str
    end_at: datetime | str
    is_all_day: bool = False
    status: Literal["confirmed", "tentative", "cancelled"] = "confirmed"
    timezone: str | None = Field(default=None, max_length=100)

    @field_validator("event_id")
    @classmethod
    def reject_blank_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("event_id cannot be blank.")
        return value


class AvailabilityWindow(BaseModel):
    """Optional explicit availability window supplied by the backend."""

    model_config = ConfigDict(extra="forbid")

    start_at: datetime | str
    end_at: datetime | str


class CalendarEventExtractionResult(BaseModel):
    """Validated structured calendar event extraction output."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["text", "email"]
    source_id: str | None = None
    has_calendar_event: bool
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    category: CalendarEventCategory = "other"
    event_date: str | None = None
    end_date: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    duration_minutes: int | None = Field(default=None, ge=1, le=10080)
    timezone: str = Field(default="UTC", max_length=100)
    explicit_timezone: str | None = Field(default=None, max_length=100)
    is_all_day: bool = False
    location: str | None = Field(default=None, max_length=500)
    participants: list[str] = Field(default_factory=list, max_length=MAX_PARTICIPANTS)
    recurrence_hint: str | None = Field(default=None, max_length=200)
    missing_fields: list[str] = Field(default_factory=list, max_length=20)
    ambiguities: list[str] = Field(default_factory=list, max_length=20)
    needs_clarification: bool
    confidence: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    requires_user_approval: Literal[True] = True
    calendar_write_allowed: Literal[False] = False


class CalendarConflictItem(BaseModel):
    """One overlapping or buffer-adjacent existing event."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    title: str
    existing_start_at: str
    existing_end_at: str
    overlap_minutes: int = Field(ge=0)
    overlap_type: Literal[
        "exact",
        "partial",
        "contained",
        "enclosing",
        "buffer_adjacent",
    ]
    existing_status: Literal["confirmed", "tentative"]


class CalendarConflictReport(BaseModel):
    """Deterministic Python conflict detection result."""

    model_config = ConfigDict(extra="forbid")

    proposed_start_at: str
    proposed_end_at: str
    timezone: str
    buffer_minutes: int = Field(ge=0)
    has_conflicts: bool
    conflict_count: int = Field(ge=0)
    conflicts: list[CalendarConflictItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AvailableTimeSlot(BaseModel):
    """One conflict-free candidate time slot computed deterministically."""

    model_config = ConfigDict(extra="forbid")

    slot_id: str
    start_at: str
    end_at: str
    timezone: str
    duration_minutes: int = Field(ge=1)
    rank_score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=300)


class CalendarEventProposal(BaseModel):
    """
    Structured calendar event proposal awaiting explicit user review and approval.

    TaskVera never creates, modifies, deletes, or RSVPs to calendar events
    without Person 1's authenticated backend verifying user approval.
    """

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    action_type: CalendarActionType
    target_event_id: str | None = None
    source_type: Literal["text", "email", "manual"] = "text"
    source_id: str | None = None
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    category: CalendarEventCategory = "other"
    start_at: str | None = None
    end_at: str | None = None
    timezone: str
    is_all_day: bool = False
    location: str | None = Field(default=None, max_length=500)
    participants: list[str] = Field(default_factory=list, max_length=MAX_PARTICIPANTS)
    conflict_report: CalendarConflictReport | None = None
    suggested_slots: list[AvailableTimeSlot] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    needs_clarification: bool
    proposal_fingerprint: str
    review_status: Literal["pending_review", "needs_clarification"]
    edited_by_user: bool = False
    fresh_approval_required: bool = False
    approved: Literal[False] = False
    calendar_write_allowed: Literal[False] = False
    rsvp_allowed: Literal[False] = False
    requires_explicit_approval: Literal[True] = True
    warnings: list[str] = Field(default_factory=list)
