import pytest

from app.services.calendar_conflict_service import (
    detect_calendar_conflicts,
    find_available_time_slots,
)


def test_detect_overlapping_events_and_ignore_cancelled():
    existing = [
        {
            "event_id": "evt_1",
            "title": "Morning Standup",
            "start_at": "2026-12-02T10:00:00+00:00",
            "end_at": "2026-12-02T10:30:00+00:00",
            "status": "confirmed",
        },
        {
            "event_id": "evt_cancelled",
            "title": "Cancelled Sync",
            "start_at": "2026-12-02T10:15:00+00:00",
            "end_at": "2026-12-02T11:00:00+00:00",
            "status": "cancelled",
        },
    ]

    report = detect_calendar_conflicts(
        "2026-12-02T10:15:00+00:00",
        "2026-12-02T11:15:00+00:00",
        existing,
        user_timezone="UTC",
    )

    assert report["has_conflicts"] is True
    assert report["conflict_count"] == 1
    assert report["conflicts"][0]["event_id"] == "evt_1"
    assert report["conflicts"][0]["overlap_minutes"] == 15
    assert report["conflicts"][0]["overlap_type"] == "partial"


def test_back_to_back_events_do_not_conflict_without_buffer():
    existing = [
        {
            "event_id": "evt_1",
            "title": "First Meeting",
            "start_at": "2026-12-02T10:00:00+00:00",
            "end_at": "2026-12-02T11:00:00+00:00",
            "status": "confirmed",
        }
    ]

    no_buffer = detect_calendar_conflicts(
        "2026-12-02T11:00:00+00:00",
        "2026-12-02T12:00:00+00:00",
        existing,
        buffer_minutes=0,
    )
    assert no_buffer["has_conflicts"] is False

    with_buffer = detect_calendar_conflicts(
        "2026-12-02T11:00:00+00:00",
        "2026-12-02T12:00:00+00:00",
        existing,
        buffer_minutes=15,
    )
    assert with_buffer["has_conflicts"] is True
    assert with_buffer["conflicts"][0]["overlap_type"] == "buffer_adjacent"


def test_cross_timezone_conflict_detection():
    # 10:00-11:00 UTC == 15:30-16:30 Asia/Kolkata (+05:30)
    existing = [
        {
            "event_id": "evt_ist",
            "title": "IST Client Call",
            "start_at": "2026-12-02T15:30:00+05:30",
            "end_at": "2026-12-02T16:30:00+05:30",
            "timezone": "Asia/Kolkata",
            "status": "confirmed",
        }
    ]

    report = detect_calendar_conflicts(
        "2026-12-02T10:00:00Z",
        "2026-12-02T11:00:00Z",
        existing,
        user_timezone="UTC",
    )

    assert report["has_conflicts"] is True
    assert report["conflicts"][0]["overlap_type"] == "exact"
    assert report["conflicts"][0]["overlap_minutes"] == 60


def test_find_available_time_slots_respects_busy_and_availability_windows():
    existing = [
        {
            "event_id": "evt_1",
            "title": "Blocked Morning",
            "start_at": "2026-12-02T09:00:00+00:00",
            "end_at": "2026-12-02T11:00:00+00:00",
            "status": "confirmed",
        }
    ]
    windows = [
        {
            "start_at": "2026-12-02T09:00:00+00:00",
            "end_at": "2026-12-02T13:00:00+00:00",
        }
    ]

    slots = find_available_time_slots(
        target_date="2026-12-02",
        duration_minutes=60,
        existing_events=existing,
        availability_windows=windows,
        user_timezone="UTC",
        max_slots=3,
    )

    assert len(slots) >= 2
    assert slots[0]["start_at"].startswith("2026-12-02T11:00:00")
    assert slots[0]["end_at"].startswith("2026-12-02T12:00:00")


def test_reject_invalid_proposed_window_or_timezone():
    with pytest.raises(ValueError, match="after"):
        detect_calendar_conflicts(
            "2026-12-02T12:00:00Z",
            "2026-12-02T11:00:00Z",
            [],
        )

    with pytest.raises(ValueError, match="timezone"):
        detect_calendar_conflicts(
            "2026-12-02T10:00:00Z",
            "2026-12-02T11:00:00Z",
            [],
            user_timezone="Bad/TZ",
        )
