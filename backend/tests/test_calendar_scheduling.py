from datetime import datetime
import json
from unittest.mock import patch

from app.services.calendar_scheduling_service import suggest_schedule_slots


def make_extraction(**overrides):
    data = {
        "source_type": "text",
        "source_id": None,
        "has_calendar_event": True,
        "title": "Design Review",
        "description": None,
        "category": "work_meeting",
        "event_date": "2026-12-02",
        "end_date": None,
        "start_time": "10:00",
        "end_time": "11:00",
        "duration_minutes": 60,
        "timezone": "UTC",
        "is_all_day": False,
        "location": None,
        "participants": [],
        "recurrence_hint": None,
        "missing_fields": [],
        "ambiguities": [],
        "needs_clarification": False,
        "confidence": 0.95,
        "warnings": [],
    }
    data.update(overrides)
    return data


def test_suggest_schedule_slots_finds_conflict_free_alternatives():
    existing = [
        {
            "event_id": "busy_1",
            "title": "Busy Block",
            "start_at": "2026-12-02T09:00:00+00:00",
            "end_at": "2026-12-02T11:30:00+00:00",
            "status": "confirmed",
        }
    ]

    result = suggest_schedule_slots(
        make_extraction(),
        existing,
        current_datetime=datetime(2026, 12, 1, 9, 0),
        user_timezone="UTC",
        search_days=2,
        max_suggestions=3,
    )

    assert result["scheduling_status"] == "suggestions_available"
    assert len(result["suggested_slots"]) == 3
    assert result["suggested_slots"][0]["start_at"] == "2026-12-02T11:30:00+00:00"
    assert result["requires_user_approval"] is True
    assert result["calendar_write_allowed"] is False


def test_suggest_schedule_slots_reports_no_slots_when_fully_booked():
    existing = [
        {
            "event_id": "all_day_busy",
            "title": "All Day Conference",
            "start_at": "2026-12-02T08:00:00+00:00",
            "end_at": "2026-12-02T19:00:00+00:00",
            "status": "confirmed",
        }
    ]

    result = suggest_schedule_slots(
        make_extraction(),
        existing,
        current_datetime=datetime(2026, 12, 1, 9, 0),
        user_timezone="UTC",
        search_days=1,
    )

    assert result["scheduling_status"] == "no_slots_available"
    assert result["suggested_slots"] == []


def test_ai_slot_ranking_ignores_hallucinated_slot_ids():
    existing = []

    ai_response = {
        "ranked_slots": [
            {
                "slot_id": "hallucinated_slot_999",
                "rank_score": 1.0,
                "reason": "Fake AI time.",
            },
            {
                "slot_id": "2026-12-02_slot_02",
                "rank_score": 0.98,
                "reason": "Best mid-morning slot.",
            },
        ]
    }

    with patch(
        "app.services.calendar_scheduling_service.ask_groq",
        return_value=json.dumps(ai_response),
    ):
        result = suggest_schedule_slots(
            make_extraction(),
            existing,
            current_datetime=datetime(2026, 12, 1, 9, 0),
            user_timezone="UTC",
            search_days=1,
            max_suggestions=3,
            use_ai_ranking=True,
        )

    slot_ids = [slot["slot_id"] for slot in result["suggested_slots"]]
    assert "hallucinated_slot_999" not in slot_ids
    assert slot_ids[0] == "2026-12-02_slot_02"


def test_suggest_schedule_slots_prioritizes_explicit_timezone_over_profile():
    result = suggest_schedule_slots(
        make_extraction(timezone="Asia/Kolkata", explicit_timezone="Asia/Kolkata"),
        [],
        current_datetime=datetime(2026, 12, 1, 9, 0),
        user_timezone="UTC",
        search_days=1,
        max_suggestions=2,
    )

    assert result["timezone"] == "Asia/Kolkata"
    assert result["suggested_slots"][0]["timezone"] == "Asia/Kolkata"
    assert result["suggested_slots"][0]["start_at"].endswith("+05:30")
