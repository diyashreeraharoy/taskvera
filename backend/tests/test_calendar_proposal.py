from datetime import datetime
import json
from unittest.mock import patch

import pytest

from app.services.calendar_manager_service import (
    prepare_calendar_proposal_from_email,
    prepare_calendar_proposal_from_text,
)
from app.services.calendar_proposal_service import (
    edit_calendar_proposal,
    verify_calendar_proposal_integrity,
)


REF_DT = datetime(2026, 12, 1, 9, 0)


def test_manager_from_text_detects_conflict_and_suggests_alternatives():
    ai_payload = {
        "has_calendar_event": True,
        "title": "Project Kickoff",
        "description": "Initial alignment",
        "category": "work_meeting",
        "event_date": "2026-12-02",
        "end_date": None,
        "start_time": "10:00",
        "end_time": "11:00",
        "duration_minutes": 60,
        "timezone": "UTC",
        "is_all_day": False,
        "location": "Room A",
        "participants": ["alex@example.com"],
        "recurrence_hint": None,
        "ambiguities": [],
        "confidence": 0.95,
        "warnings": [],
    }

    existing_events = [
        {
            "event_id": "existing_1",
            "title": "Existing Sync",
            "start_at": "2026-12-02T10:00:00+00:00",
            "end_at": "2026-12-02T11:00:00+00:00",
            "status": "confirmed",
        }
    ]

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        result = prepare_calendar_proposal_from_text(
            "Schedule Project Kickoff tomorrow 10-11 AM UTC in Room A with alex@example.com",
            REF_DT,
            user_timezone="UTC",
            events_fetcher=lambda: existing_events,
        )

    assert result["workflow_status"] == "conflict_detected"
    assert result["requires_user_approval"] is True
    assert result["calendar_write_allowed"] is False
    assert result["rsvp_allowed"] is False

    proposal = result["proposal"]
    assert proposal["approved"] is False
    assert proposal["calendar_write_allowed"] is False
    assert proposal["rsvp_allowed"] is False
    assert proposal["conflict_report"]["has_conflicts"] is True
    assert len(proposal["suggested_slots"]) >= 1


def test_edit_proposal_invalidates_fingerprint_and_rechecks_conflicts():
    ai_payload = {
        "has_calendar_event": True,
        "title": "Client Call",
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
        "ambiguities": [],
        "confidence": 0.94,
        "warnings": [],
    }

    existing_events = [
        {
            "event_id": "existing_1",
            "title": "Existing Sync",
            "start_at": "2026-12-02T10:00:00+00:00",
            "end_at": "2026-12-02T11:00:00+00:00",
            "status": "confirmed",
        }
    ]

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        workflow = prepare_calendar_proposal_from_text(
            "Client Call tomorrow 10-11 AM",
            REF_DT,
            existing_events=existing_events,
        )

    orig = workflow["proposal"]
    orig_fp = orig["proposal_fingerprint"]
    assert verify_calendar_proposal_integrity(orig, orig_fp) is True

    edited = edit_calendar_proposal(
        orig,
        existing_events=existing_events,
        start_at="2026-12-02T12:00:00+00:00",
        end_at="2026-12-02T13:00:00+00:00",
    )

    assert edited["proposal_id"] != orig["proposal_id"]
    assert edited["proposal_fingerprint"] != orig_fp
    assert edited["fresh_approval_required"] is True
    assert edited["approved"] is False
    assert edited["calendar_write_allowed"] is False
    assert edited["conflict_report"]["has_conflicts"] is False
    assert verify_calendar_proposal_integrity(edited, orig_fp) is False
    assert verify_calendar_proposal_integrity(edited, edited["proposal_fingerprint"]) is True


def test_manager_from_email_handles_ambiguous_event_and_no_event():
    ambiguous_ai = {
        "has_calendar_event": True,
        "title": "Coffee Chat",
        "description": None,
        "category": "social",
        "event_date": None,
        "end_date": None,
        "start_time": None,
        "end_time": None,
        "duration_minutes": None,
        "timezone": None,
        "is_all_day": False,
        "location": None,
        "participants": ["sam@example.com"],
        "recurrence_hint": None,
        "ambiguities": ["Sender asked 'sometime next week' without exact date/time."],
        "confidence": 0.78,
        "warnings": [],
    }

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps(ambiguous_ai),
    ):
        res = prepare_calendar_proposal_from_email(
            {
                "message_id": "mail_01",
                "subject": "Catch up?",
                "sender": "sam@example.com",
                "body_text": "Want to grab coffee sometime next week?",
            },
            current_datetime=REF_DT,
        )

    assert res["workflow_status"] == "needs_clarification"
    assert res["proposal"]["review_status"] == "needs_clarification"
    assert res["proposal"]["needs_clarification"] is True

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps({
            "has_calendar_event": False,
            "title": None,
            "description": None,
            "category": "other",
            "event_date": None,
            "end_date": None,
            "start_time": None,
            "end_time": None,
            "duration_minutes": None,
            "timezone": None,
            "is_all_day": False,
            "location": None,
            "participants": [],
            "recurrence_hint": None,
            "ambiguities": [],
            "confidence": 0.97,
            "warnings": [],
        }),
    ):
        no_evt = prepare_calendar_proposal_from_email(
            {
                "message_id": "mail_02",
                "subject": "Invoice Receipt",
                "sender": "billing@example.com",
                "body_text": "Thank you for your payment.",
            },
            current_datetime=REF_DT,
        )

    assert no_evt["workflow_status"] == "no_event_detected"
    assert no_evt["proposal"] is None


def test_update_or_cancel_requires_target_event_id():
    ai_payload = {
        "has_calendar_event": True,
        "title": "Team Sync",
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
        "ambiguities": [],
        "confidence": 0.9,
        "warnings": [],
    }

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        with pytest.raises(ValueError, match="target_event_id"):
            prepare_calendar_proposal_from_text(
                "Cancel tomorrow's Team Sync",
                REF_DT,
                action_type="cancel_event",
            )


@pytest.mark.parametrize("workflow_mode", ["text", "email"])
@pytest.mark.parametrize(
    ("extracted_tz", "profile_tz", "expected_tz", "expected_offset", "expected_explicit"),
    [
        ("Asia/Kolkata", "UTC", "Asia/Kolkata", "+05:30", "Asia/Kolkata"),
        ("UTC", "Asia/Kolkata", "UTC", "+00:00", "UTC"),
        (None, "Asia/Kolkata", "Asia/Kolkata", "+05:30", None),
        (None, None, "UTC", "+00:00", None),
    ],
)
def test_timezone_priority_across_text_and_email_workflows(
    workflow_mode,
    extracted_tz,
    profile_tz,
    expected_tz,
    expected_offset,
    expected_explicit,
):
    ai_payload = {
        "has_calendar_event": True,
        "title": "Timezone Priority Sync",
        "description": None,
        "category": "work_meeting",
        "event_date": "2026-12-02",
        "end_date": None,
        "start_time": "14:00",
        "end_time": "15:00",
        "duration_minutes": 60,
        "timezone": extracted_tz,
        "is_all_day": False,
        "location": None,
        "participants": [],
        "recurrence_hint": None,
        "ambiguities": [],
        "confidence": 0.95,
        "warnings": [],
    }

    with patch(
        "app.services.calendar_extraction_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        if workflow_mode == "text":
            result = prepare_calendar_proposal_from_text(
                "Schedule Timezone Priority Sync tomorrow 14:00-15:00",
                REF_DT,
                user_timezone=profile_tz,
            )
        else:
            result = prepare_calendar_proposal_from_email(
                {
                    "message_id": "mail_tz_001",
                    "subject": "Timezone Priority Sync",
                    "sender": "colleague@example.com",
                    "body_text": "Let's meet tomorrow 14:00-15:00.",
                },
                current_datetime=REF_DT,
                user_timezone=profile_tz,
            )

    assert result["extraction"]["timezone"] == expected_tz
    assert result["extraction"]["explicit_timezone"] == expected_explicit
    assert result["proposal"]["timezone"] == expected_tz
    assert result["proposal"]["start_at"] == f"2026-12-02T14:00:00{expected_offset}"
    assert result["proposal"]["end_at"] == f"2026-12-02T15:00:00{expected_offset}"
