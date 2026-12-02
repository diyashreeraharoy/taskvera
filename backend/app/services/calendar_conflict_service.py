from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from app.services.calendar_schemas import (
    MAX_EXISTING_EVENTS,
    AvailabilityWindow,
    AvailableTimeSlot,
    CalendarConflictItem,
    CalendarConflictReport,
    ExistingCalendarEvent,
    combine_local_date_time,
    ensure_aware_datetime,
    parse_hhmm,
    parse_yyyy_mm_dd,
    resolve_timezone,
)


def _normalize_existing_events(
    existing_events: list[ExistingCalendarEvent | dict[str, Any]],
    default_timezone: str,
) -> list[tuple[ExistingCalendarEvent, datetime, datetime]]:
    """Validate and normalize existing events to UTC intervals."""

    if not isinstance(existing_events, list):
        raise ValueError("existing_events must be a list.")
    if len(existing_events) > MAX_EXISTING_EVENTS:
        raise ValueError(f"Cannot process more than {MAX_EXISTING_EVENTS} existing events.")

    normalized: list[tuple[ExistingCalendarEvent, datetime, datetime]] = []
    for raw in existing_events:
        event = (
            raw
            if isinstance(raw, ExistingCalendarEvent)
            else ExistingCalendarEvent.model_validate(raw)
        )
        event_tz = event.timezone or default_timezone
        start_aware = ensure_aware_datetime(event.start_at, event_tz)
        end_aware = ensure_aware_datetime(event.end_at, event_tz)
        if end_aware <= start_aware:
            raise ValueError(
                f"Existing event '{event.event_id}' has end_at <= start_at."
            )
        normalized.append(
            (
                event,
                start_aware.astimezone(timezone.utc),
                end_aware.astimezone(timezone.utc),
            )
        )

    return normalized


def _merge_utc_intervals(
    intervals: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    """Merge overlapping or touching UTC intervals."""

    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[datetime, datetime]] = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _intersect_interval_lists(
    first: list[tuple[datetime, datetime]],
    second: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    """Return deterministic intersection of two sorted UTC interval lists."""

    intersections: list[tuple[datetime, datetime]] = []
    for a_start, a_end in first:
        for b_start, b_end in second:
            start = max(a_start, b_start)
            end = min(a_end, b_end)
            if end > start:
                intersections.append((start, end))
    return _merge_utc_intervals(intersections)


def detect_calendar_conflicts(
    proposed_start: datetime | str,
    proposed_end: datetime | str,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]],
    *,
    user_timezone: str = "UTC",
    buffer_minutes: int = 0,
) -> dict[str, Any]:
    """
    Deterministically detect time overlaps and buffer conflicts between a
    proposed event window and existing calendar events supplied by the backend.

    Cancelled existing events are ignored. Back-to-back events with
    buffer_minutes=0 do not conflict.
    """

    target_tz = resolve_timezone(user_timezone)
    if not isinstance(buffer_minutes, int) or buffer_minutes < 0 or buffer_minutes > 240:
        raise ValueError("buffer_minutes must be an integer between 0 and 240.")

    start_aware = ensure_aware_datetime(proposed_start, user_timezone)
    end_aware = ensure_aware_datetime(proposed_end, user_timezone)

    if end_aware <= start_aware:
        raise ValueError("Proposed end time must be after proposed start time.")

    prop_start_utc = start_aware.astimezone(timezone.utc)
    prop_end_utc = end_aware.astimezone(timezone.utc)
    buffer_delta = timedelta(minutes=buffer_minutes)

    normalized_events = _normalize_existing_events(existing_events, user_timezone)
    conflicts: list[CalendarConflictItem] = []
    warnings: list[str] = []

    for event, ex_start_utc, ex_end_utc in normalized_events:
        if event.status == "cancelled":
            continue

        direct_overlap = prop_start_utc < ex_end_utc and ex_start_utc < prop_end_utc
        buffered_start = ex_start_utc - buffer_delta
        buffered_end = ex_end_utc + buffer_delta
        buffer_overlap = prop_start_utc < buffered_end and buffered_start < prop_end_utc

        if not direct_overlap and not buffer_overlap:
            continue

        if direct_overlap:
            overlap_start = max(prop_start_utc, ex_start_utc)
            overlap_end = min(prop_end_utc, ex_end_utc)
            overlap_minutes = max(
                1,
                int((overlap_end - overlap_start).total_seconds() // 60),
            )
            if prop_start_utc == ex_start_utc and prop_end_utc == ex_end_utc:
                overlap_type = "exact"
            elif prop_start_utc >= ex_start_utc and prop_end_utc <= ex_end_utc:
                overlap_type = "contained"
            elif prop_start_utc <= ex_start_utc and prop_end_utc >= ex_end_utc:
                overlap_type = "enclosing"
            else:
                overlap_type = "partial"
        else:
            overlap_minutes = 0
            overlap_type = "buffer_adjacent"
            warnings.append(
                f"Event '{event.title}' violates the {buffer_minutes}-minute buffer window."
            )

        conflicts.append(
            CalendarConflictItem(
                event_id=event.event_id,
                title=event.title,
                existing_start_at=ex_start_utc.astimezone(target_tz).isoformat(),
                existing_end_at=ex_end_utc.astimezone(target_tz).isoformat(),
                overlap_minutes=overlap_minutes,
                overlap_type=overlap_type,  # type: ignore[arg-type]
                existing_status=event.status,
            )
        )

    conflicts.sort(key=lambda item: item.existing_start_at)

    return CalendarConflictReport(
        proposed_start_at=prop_start_utc.astimezone(target_tz).isoformat(),
        proposed_end_at=prop_end_utc.astimezone(target_tz).isoformat(),
        timezone=user_timezone.strip(),
        buffer_minutes=buffer_minutes,
        has_conflicts=bool(conflicts),
        conflict_count=len(conflicts),
        conflicts=conflicts,
        warnings=warnings,
    ).model_dump()


def find_available_time_slots(
    target_date: date | str,
    duration_minutes: int,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]],
    *,
    user_timezone: str = "UTC",
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None = None,
    work_day_start: str = "09:00",
    work_day_end: str = "18:00",
    buffer_minutes: int = 0,
    preferred_start_time: str | None = None,
    slot_step_minutes: int = 30,
    max_slots: int = 5,
    earliest_start_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """
    Deterministically compute conflict-free candidate time slots on target_date.

    Uses backend-supplied existing_events and optional availability_windows.
    """

    target_tz = resolve_timezone(user_timezone)
    day = (
        target_date
        if isinstance(target_date, date) and not isinstance(target_date, datetime)
        else parse_yyyy_mm_dd(target_date)
    )

    if not isinstance(duration_minutes, int) or duration_minutes < 1 or duration_minutes > 1440:
        raise ValueError("duration_minutes must be between 1 and 1440.")
    if not isinstance(buffer_minutes, int) or buffer_minutes < 0 or buffer_minutes > 240:
        raise ValueError("buffer_minutes must be between 0 and 240.")
    if not isinstance(slot_step_minutes, int) or slot_step_minutes < 5 or slot_step_minutes > 240:
        raise ValueError("slot_step_minutes must be between 5 and 240.")
    if not isinstance(max_slots, int) or max_slots < 1 or max_slots > 20:
        raise ValueError("max_slots must be between 1 and 20.")

    day_start_time = parse_hhmm(work_day_start)
    day_end_time = parse_hhmm(work_day_end)
    if day_end_time <= day_start_time:
        raise ValueError("work_day_end must be after work_day_start.")

    preferred_dt_utc: datetime | None = None
    if preferred_start_time is not None:
        pref_time = parse_hhmm(preferred_start_time)
        preferred_dt_utc = combine_local_date_time(
            day, pref_time, user_timezone
        ).astimezone(timezone.utc)

    window_start_utc = combine_local_date_time(
        day, day_start_time, user_timezone
    ).astimezone(timezone.utc)
    window_end_utc = combine_local_date_time(
        day, day_end_time, user_timezone
    ).astimezone(timezone.utc)

    if earliest_start_dt is not None:
        earliest_utc = ensure_aware_datetime(
            earliest_start_dt, user_timezone
        ).astimezone(timezone.utc)
        if earliest_utc > window_start_utc:
            window_start_utc = earliest_utc

    if window_end_utc <= window_start_utc:
        return []

    candidate_windows: list[tuple[datetime, datetime]] = [
        (window_start_utc, window_end_utc)
    ]

    if availability_windows is not None:
        parsed_windows: list[tuple[datetime, datetime]] = []
        for raw_win in availability_windows:
            win = (
                raw_win
                if isinstance(raw_win, AvailabilityWindow)
                else AvailabilityWindow.model_validate(raw_win)
            )
            w_start = ensure_aware_datetime(
                win.start_at, user_timezone
            ).astimezone(timezone.utc)
            w_end = ensure_aware_datetime(
                win.end_at, user_timezone
            ).astimezone(timezone.utc)
            if w_end > w_start:
                parsed_windows.append((w_start, w_end))

        candidate_windows = _intersect_interval_lists(
            candidate_windows,
            _merge_utc_intervals(parsed_windows),
        )

    if not candidate_windows:
        return []

    normalized_events = _normalize_existing_events(existing_events, user_timezone)
    buffer_delta = timedelta(minutes=buffer_minutes)
    busy_intervals = _merge_utc_intervals([
        (ex_start - buffer_delta, ex_end + buffer_delta)
        for event, ex_start, ex_end in normalized_events
        if event.status != "cancelled"
    ])

    # Subtract busy intervals from candidate windows
    free_windows: list[tuple[datetime, datetime]] = []
    for win_start, win_end in candidate_windows:
        cursor = win_start
        for busy_start, busy_end in busy_intervals:
            if busy_end <= cursor:
                continue
            if busy_start >= win_end:
                break
            if busy_start > cursor:
                free_windows.append((cursor, min(busy_start, win_end)))
            cursor = max(cursor, busy_end)
            if cursor >= win_end:
                break
        if cursor < win_end:
            free_windows.append((cursor, win_end))

    duration_delta = timedelta(minutes=duration_minutes)
    step_delta = timedelta(minutes=slot_step_minutes)
    raw_candidates: list[tuple[float, datetime, datetime]] = []

    for free_start, free_end in free_windows:
        slot_start = free_start
        while slot_start + duration_delta <= free_end:
            slot_end = slot_start + duration_delta
            if preferred_dt_utc is not None:
                diff_minutes = abs((slot_start - preferred_dt_utc).total_seconds()) / 60.0
                score = round(max(0.1, 1.0 - (diff_minutes / 720.0)), 4)
            else:
                minutes_from_start = (slot_start - window_start_utc).total_seconds() / 60.0
                score = round(max(0.2, 1.0 - (minutes_from_start / 1440.0)), 4)
            raw_candidates.append((score, slot_start, slot_end))
            slot_start = slot_start + step_delta

    if preferred_dt_utc is not None:
        raw_candidates.sort(key=lambda item: (-item[0], item[1]))
    else:
        raw_candidates.sort(key=lambda item: item[1])

    slots: list[dict[str, Any]] = []
    for idx, (score, slot_start, slot_end) in enumerate(raw_candidates[:max_slots], start=1):
        local_start = slot_start.astimezone(target_tz)
        local_end = slot_end.astimezone(target_tz)
        slots.append(
            AvailableTimeSlot(
                slot_id=f"{day.isoformat()}_slot_{idx:02d}",
                start_at=local_start.isoformat(),
                end_at=local_end.isoformat(),
                timezone=user_timezone.strip(),
                duration_minutes=duration_minutes,
                rank_score=score,
                reason=(
                    "Closest conflict-free slot to requested time."
                    if preferred_dt_utc is not None
                    else "Conflict-free slot within available hours."
                ),
            ).model_dump()
        )

    return slots
