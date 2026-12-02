from datetime import datetime
import json
from unittest.mock import patch

import pytest

from app.services.mail_action_service import (
    extract_email_actions,
    prepare_email_actions_for_review,
)


REF_TIME = datetime(2026, 12, 1, 10, 0)


def make_email(**overrides):
    email = {
        "message_id": "mail_act_001",
        "thread_id": "thread_001",
        "subject": "Tuition Payment & Enrollment Form",
        "sender": "registrar@university.edu",
        "received_at": 1796064000,
        "snippet": "Pay invoice and submit form by Dec 5.",
        "body_text": "Please pay the $500 registration fee and complete the enrollment form by 2026-12-05 at 17:00.",
        "attachments": [],
    }
    email.update(overrides)
    return email


def test_extract_email_actions_and_prepare_safe_review_package():
    ai_payload = {
        "action_items": [
            {
                "title": "Pay registration fee",
                "description": "$500 registration fee due",
                "action_type": "pay_bill",
                "due_date": "2026-12-05",
                "due_time": "17:00",
                "priority": "high",
                "deadline_evidence": "by 2026-12-05 at 17:00",
            },
            {
                "title": "Complete enrollment form",
                "description": "Submit enrollment details",
                "action_type": "complete_form",
                "due_date": "2026-12-05",
                "due_time": None,
                "priority": "high",
                "deadline_evidence": "by 2026-12-05",
            },
        ],
        "warnings": [],
    }

    with patch(
        "app.services.mail_action_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        extracted = extract_email_actions(make_email(), current_datetime=REF_TIME)

    assert extracted["has_actions"] is True
    assert len(extracted["action_items"]) == 2
    assert len(extracted["deadlines"]) == 2
    assert extracted["auto_execute_allowed"] is False

    review = prepare_email_actions_for_review(make_email(), extracted)
    assert review["review_status"] == "pending_review"
    assert review["approved"] is False
    assert review["auto_execute_allowed"] is False
    assert review["payment_execution_allowed"] is False
    assert review["form_submission_allowed"] is False
    assert review["email_send_allowed"] is False
    assert len(review["action_fingerprint"]) == 64
    assert "never makes payments" in review["prepared_actions"][0]["safety_notice"].lower()
    assert "never submits forms" in review["prepared_actions"][1]["safety_notice"].lower()


def test_reject_invalid_due_date_from_ai():
    ai_payload = {
        "action_items": [
            {
                "title": "Pay invoice",
                "description": None,
                "action_type": "pay_bill",
                "due_date": "next Friday",
                "due_time": None,
                "priority": "medium",
                "deadline_evidence": None,
            }
        ],
        "warnings": [],
    }

    with patch(
        "app.services.mail_action_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        with pytest.raises(ValueError):
            extract_email_actions(make_email(), current_datetime=REF_TIME)


def test_prepare_review_rejects_mismatched_message_id():
    with pytest.raises(ValueError, match="do not match"):
        prepare_email_actions_for_review(
            make_email(message_id="mail_A"),
            {
                "message_id": "mail_B",
                "has_actions": False,
                "action_items": [],
                "deadlines": [],
                "warnings": [],
            },
        )
