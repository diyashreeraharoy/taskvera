from datetime import date, datetime, time, timedelta
import hashlib
import hmac
import json
from typing import Any
from uuid import uuid4

from app.services.calendar_conflict_service import detect_calendar_conflicts
from app.services.calendar_schemas import (
    AvailabilityWindow,
    AvailableTimeSlot,
    CalendarActionType,
    CalendarConflictReport,
    CalendarEventCategory,
    CalendarEventExtractionResult,
    CalendarEventProposal,
    ExistingCalendarEvent,
    combine_local_date_time,
    ensure_aware_datetime,
    parse_yyyy_mm_dd,
    resolve_timezone,
)
from app.services.calendar_scheduling_service import suggest_schedule_slots


def compute_calendar_proposal_fingerprint(
    *,
    action_type: CalendarActionType,
    target_event_id: str | None,
    title: str | None,
    description: str | None,
    category: CalendarEventCategory,
    start_at: str | None,
    end_at: str | None,
    timezone: str,
    is_all_day: bool,
    location: str | None,
    participants: list[str],
) -> str:
    """
    Compute a deterministic SHA-256 integrity fingerprint over every material
    detail of a calendar event proposal.

    This is an integrity check only, not an authorization credential.
    """

    canonical = {
        "action_type": action_type,
        "target_event_id": target_event_id or "",
        "title": (title or "").strip(),
        "description": (description or "").strip(),
        "category": category,
        "start_at": start_at or "",
        "end_at": end_at or "",
        "timezone": timezone.strip(),
        "is_all_day": is_all_day,
        "location": (location or "").strip(),
        "participants": sorted(p.strip() for p in participants if p.strip()),
    }
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_calendar_proposal_integrity(
    proposal: CalendarEventProposal | dict[str, Any],
    approved_fingerprint: str,
) -> bool:
    """
    Verify that a proposal's material details still match the fingerprint
    explicitly approved by the user.
    """

    if not isinstance(approved_fingerprint, str) or not approved_fingerprint.strip():
        return False

    validated = (
        proposal
        if isinstance(proposal, CalendarEventProposal)
        else CalendarEventProposal.model_validate(proposal)
    )

    current = compute_calendar_proposal_fingerprint(
        action_type=validated.action_type,
        target_event_id=validated.target_event_id,
        title=validated.title,
        description=validated.description,
        category=validated.category,
        start_at=validated.start_at,
        end_at=validated.end_at,
        timezone=validated.timezone,
        is_all_day=validated.is_all_day,
        location=validated.location,
        participants=validated.participants,
    )
    return hmac.compare_digest(current, approved_fingerprint.strip())


def _resolve_event_window(
    extracted: CalendarEventExtractionResult,
    effective_tz: str,
) -> tuple[str | None, str | None]:
    """Convert extracted date/time strings into ISO-8601 aware timestamps if complete."""

    if not extracted.event_date:
        return None, None

    start_date = parse_yyyy_mm_dd(extracted.event_date)
    end_date = (
        parse_yyyy_mm_dd(extracted.end_date)
        if extracted.end_date
        else start_date
    )

    if extracted.is_all_day:
        start_dt = combine_local_date_time(start_date, time(0, 0), effective_tz)
        end_dt = combine_local_date_time(
            end_date + timedelta(days=1),
            time(0, 0),
            effective_tz,
        )
        return start_dt.isoformat(), end_dt.isoformat()

    if not extracted.start_time:
        return None, None

    start_time_obj = time.fromisoformat(extracted.start_time)
    start_dt = combine_local_date_time(start_date, start_time_obj, effective_tz)

    if extracted.end_time:
        end_time_obj = time.fromisoformat(extracted.end_time)
        end_dt = combine_local_date_time(end_date, end_time_obj, effective_tz)
        if end_dt <= start_dt:
            raise ValueError("Resolved end_at must be after start_at.")
        return start_dt.isoformat(), end_dt.isoformat()

    if extracted.duration_minutes is not None:
        end_dt = start_dt + timedelta(minutes=extracted.duration_minutes)
        return start_dt.isoformat(), end_dt.isoformat()

    return start_dt.isoformat(), None


def prepare_calendar_event_proposal(
    extraction: CalendarEventExtractionResult | dict[str, Any],
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None = None,
    *,
    action_type: CalendarActionType = "create_event",
    target_event_id: str | None = None,
    current_datetime: datetime | None = None,
    user_timezone: str | None = None,
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None = None,
    default_duration_minutes: int = 60,
    buffer_minutes: int = 0,
    suggest_alternatives_on_conflict: bool = True,
    use_ai_ranking: bool = False,
) -> dict[str, Any]:
    """
    Prepare a non-executable calendar event proposal for explicit user review
    and approval, including deterministic conflict checks and alternative slots.
    """

    extracted = (
        extraction
        if isinstance(extraction, CalendarEventExtractionResult)
        else CalendarEventExtractionResult.model_validate(extraction)
    )

    if not extracted.has_calendar_event:
        raise ValueError(
            "Cannot prepare a calendar proposal when no calendar event was detected."
        )

    if action_type in ("update_event", "reschedule_event", "cancel_event"):
        if not target_event_id or not target_event_id.strip():
            raise ValueError(
                f"target_event_id is required for action_type='{action_type}'."
            )
        target_event_id = target_event_id.strip()
    elif target_event_id is not None:
        target_event_id = target_event_id.strip() or None

    if user_timezone is not None:
        resolve_timezone(user_timezone)

    effective_tz = (
        extracted.explicit_timezone
        or (user_timezone.strip() if user_timezone else None)
        or extracted.timezone
        or "UTC"
    ).strip()
    resolve_timezone(effective_tz)

    start_at, end_at = _resolve_event_window(extracted, effective_tz)
    events_list = list(existing_events or [])
    warnings = list(extracted.warnings)
    missing_fields = list(extracted.missing_fields)
    ambiguities = list(extracted.ambiguities)

    conflict_report: CalendarConflictReport | None = None
    suggested_slots: list[AvailableTimeSlot] = []

    if action_type != "cancel_event":
        if start_at is not None and end_at is not None:
            raw_report = detect_calendar_conflicts(
                start_at,
                end_at,
                events_list,
                user_timezone=effective_tz,
                buffer_minutes=buffer_minutes,
            )
            conflict_report = CalendarConflictReport.model_validate(raw_report)
            warnings.extend(conflict_report.warnings)

            if conflict_report.has_conflicts and suggest_alternatives_on_conflict:
                sched = suggest_schedule_slots(
                    extracted,
                    events_list,
                    current_datetime=current_datetime,
                    user_timezone=effective_tz,
                    availability_windows=availability_windows,
                    default_duration_minutes=default_duration_minutes,
                    buffer_minutes=buffer_minutes,
                    use_ai_ranking=use_ai_ranking,
                )
                suggested_slots = [
                    AvailableTimeSlot.model_validate(s)
                    for s in sched["suggested_slots"]
                ]
                warnings.extend(sched["warnings"])

        elif not extracted.is_all_day:
            if start_at is not None and end_at is None:
                warnings.append(
                    "Conflict check requires both start and end times; please confirm duration."
                )
            if suggest_alternatives_on_conflict:
                sched = suggest_schedule_slots(
                    extracted,
                    events_list,
                    current_datetime=current_datetime,
                    user_timezone=effective_tz,
                    availability_windows=availability_windows,
                    default_duration_minutes=default_duration_minutes,
                    buffer_minutes=buffer_minutes,
                    use_ai_ranking=use_ai_ranking,
                )
                suggested_slots = [
                    AvailableTimeSlot.model_validate(s)
                    for s in sched["suggested_slots"]
                ]

    needs_clarification = bool(missing_fields or ambiguities)
    if action_type != "cancel_event" and (start_at is None or end_at is None or not extracted.title):
        needs_clarification = True

    review_status = (
        "needs_clarification" if needs_clarification else "pending_review"
    )

    fingerprint = compute_calendar_proposal_fingerprint(
        action_type=action_type,
        target_event_id=target_event_id,
        title=extracted.title,
        description=extracted.description,
        category=extracted.category,
        start_at=start_at,
        end_at=end_at,
        timezone=effective_tz,
        is_all_day=extracted.is_all_day,
        location=extracted.location,
        participants=extracted.participants,
    )

    source_type = extracted.source_type

    return CalendarEventProposal(
        proposal_id=str(uuid4()),
        action_type=action_type,
        target_event_id=target_event_id,
        source_type=source_type,
        source_id=extracted.source_id,
        title=extracted.title,
        description=extracted.description,
        category=extracted.category,
        start_at=start_at,
        end_at=end_at,
        timezone=effective_tz,
        is_all_day=extracted.is_all_day,
        location=extracted.location,
        participants=list(extracted.participants),
        conflict_report=conflict_report,
        suggested_slots=suggested_slots,
        missing_fields=missing_fields,
        ambiguities=ambiguities,
        needs_clarification=needs_clarification,
        proposal_fingerprint=fingerprint,
        review_status=review_status,
        warnings=warnings,
    ).model_dump()


def edit_calendar_proposal(
    proposal: CalendarEventProposal | dict[str, Any],
    *,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None = None,
    title: str | None = None,
    description: str | None = None,
    category: CalendarEventCategory | None = None,
    start_at: datetime | str | None = None,
    end_at: datetime | str | None = None,
    timezone: str | None = None,
    is_all_day: bool | None = None,
    location: str | None = None,
    participants: list[str] | None = None,
    buffer_minutes: int = 0,
) -> dict[str, Any]:
    """
    Apply explicit user edits to a calendar proposal.

    Re-runs deterministic validation and conflict detection, issues a new
    proposal_id and proposal_fingerprint if material details changed, and
    requires fresh user approval.
    """

    validated = (
        proposal
        if isinstance(proposal, CalendarEventProposal)
        else CalendarEventProposal.model_validate(proposal)
    )

    new_tz = (timezone or validated.timezone).strip()
    tz_obj = resolve_timezone(new_tz)

    new_title = validated.title if title is None else (title.strip() or None)
    if title is not None and not new_title:
        raise ValueError("Edited event title cannot be blank.")

    new_description = (
        validated.description
        if description is None
        else (description.strip() or None)
    )
    new_category = validated.category if category is None else category
    new_is_all_day = validated.is_all_day if is_all_day is None else is_all_day
    new_location = (
        validated.location if location is None else (location.strip() or None)
    )
    new_participants = (
        list(validated.participants)
        if participants is None
        else [p.strip() for p in participants if isinstance(p, str) and p.strip()]
    )

    raw_start = validated.start_at if start_at is None else start_at
    raw_end = validated.end_at if end_at is None else end_at

    new_start_str = (
        ensure_aware_datetime(raw_start, new_tz).astimezone(tz_obj).isoformat()
        if raw_start is not None
        else None
    )
    new_end_str = (
        ensure_aware_datetime(raw_end, new_tz).astimezone(tz_obj).isoformat()
        if raw_end is not None
        else None
    )

    if new_start_str and new_end_str:
        s_dt = ensure_aware_datetime(new_start_str, new_tz)
        e_dt = ensure_aware_datetime(new_end_str, new_tz)
        if e_dt <= s_dt:
            raise ValueError("Edited end_at must be after start_at.")

    missing_fields: list[str] = []
    if not new_title:
        missing_fields.append("title")
    if new_start_str is None:
        missing_fields.append("event_date_or_start_at")
    if new_end_str is None:
        missing_fields.append("end_time_or_duration")

    conflict_report = validated.conflict_report
    warnings = list(validated.warnings)

    if (
        validated.action_type != "cancel_event"
        and new_start_str is not None
        and new_end_str is not None
    ):
        raw_report = detect_calendar_conflicts(
            new_start_str,
            new_end_str,
            list(existing_events or []),
            user_timezone=new_tz,
            buffer_minutes=buffer_minutes,
        )
        conflict_report = CalendarConflictReport.model_validate(raw_report)

    new_fingerprint = compute_calendar_proposal_fingerprint(
        action_type=validated.action_type,
        target_event_id=validated.target_event_id,
        title=new_title,
        description=new_description,
        category=new_category,
        start_at=new_start_str,
        end_at=new_end_str,
        timezone=new_tz,
        is_all_day=new_is_all_day,
        location=new_location,
        participants=new_participants,
    )

    changed = new_fingerprint != validated.proposal_fingerprint
    needs_clarification = bool(missing_fields)
    review_status = (
        "needs_clarification" if needs_clarification else "pending_review"
    )

    updated = CalendarEventProposal(
        proposal_id=str(uuid4()) if changed else validated.proposal_id,
        action_type=validated.action_type,
        target_event_id=validated.target_event_id,
        source_type=validated.source_type,
        source_id=validated.source_id,
        title=new_title,
        description=new_description,
        category=new_category,
        start_at=new_start_str,
        end_at=new_end_str,
        timezone=new_tz,
        is_all_day=new_is_all_day,
        location=new_location,
        participants=new_participants,
        conflict_report=conflict_report,
        suggested_slots=list(validated.suggested_slots),
        missing_fields=missing_fields,
        ambiguities=[],
        needs_clarification=needs_clarification,
        proposal_fingerprint=new_fingerprint,
        review_status=review_status,
        edited_by_user=validated.edited_by_user or changed,
        fresh_approval_required=True if changed else validated.fresh_approval_required,
        warnings=warnings,
    )
    return updated.model_dump()
