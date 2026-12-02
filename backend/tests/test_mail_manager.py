from datetime import datetime
import json

import pytest

from app.services.mail_manager_service import (
    process_email_for_review,
    process_mailbox_batch,
)


REF_TIME = datetime(2026, 12, 1, 10, 0)


def make_form_email(**overrides):
    email = {
        "message_id": "mail_mgr_001",
        "thread_id": "thread_mgr_001",
        "subject": "Scholarship Application Form",
        "sender": "awards@college.edu",
        "received_at": 1796064000,
        "snippet": "Please complete the scholarship form.",
        "body_text": "Please fill out the attached scholarship application form by 2026-12-10.",
        "attachments": [
            {
                "attachment_id": "att_001",
                "filename": "scholarship.pdf",
                "mime_type": "application/pdf",
                "size": 2048,
            }
        ],
    }
    email.update(overrides)
    return email


def test_process_email_for_review_connects_triage_actions_reply_and_form_discovery(monkeypatch):
    def fake_triage_groq(prompt):
        if "Classify and categorise" in prompt:
            return json.dumps({
                "category": "forms_applications",
                "secondary_categories": [],
                "confidence": 0.95,
                "is_spam_or_irrelevant": False,
                "contains_form_indicator": True,
                "reason": "Scholarship application form attached.",
            })
        if "important or urgent" in prompt:
            return json.dumps({
                "is_important": True,
                "urgency_level": "high",
                "importance_score": 0.88,
                "importance_reasons": ["Scholarship deadline Dec 10."],
                "requires_immediate_attention": False,
                "recommended_notification": "immediate_alert",
            })
        if "Summarise" in prompt:
            return json.dumps({
                "summary": "College sent a scholarship application form due Dec 10.",
                "key_points": ["Deadline: 2026-12-10"],
                "sender_request": "Complete the scholarship form.",
                "tone": "formal",
            })
        return json.dumps({
            "primary_intent": "request_form_completion",
            "secondary_intents": [],
            "expects_reply": True,
            "requires_decision": False,
            "payment_mentioned": False,
            "form_mentioned": True,
            "scheduling_mentioned": False,
            "confidence": 0.93,
            "explanation": "Sender asks user to fill out the scholarship form.",
        })

    monkeypatch.setattr("app.services.mail_triage_service.ask_groq", fake_triage_groq)
    monkeypatch.setattr(
        "app.services.mail_action_service.ask_groq",
        lambda prompt: json.dumps({
            "action_items": [
                {
                    "title": "Complete scholarship application form",
                    "description": None,
                    "action_type": "complete_form",
                    "due_date": "2026-12-10",
                    "due_time": None,
                    "priority": "high",
                    "deadline_evidence": "by 2026-12-10",
                }
            ],
            "warnings": [],
        }),
    )
    monkeypatch.setattr(
        "app.services.mail_reply_service.ask_groq",
        lambda prompt: json.dumps({
            "subject": "Re: Scholarship Application Form",
            "body": "Thank you for sending the scholarship form. I will submit it before Dec 10.",
            "key_points_addressed": ["Acknowledge deadline"],
            "warnings": [],
        }),
    )

    result = process_email_for_review(
        make_form_email(),
        current_datetime=REF_TIME,
        include_reply_draft=True,
    )

    assert result["processing_status"] == "completed"
    assert result["classification"]["category"] == "forms_applications"
    assert result["importance"]["is_important"] is True
    assert result["action_review"]["approved"] is False
    assert result["reply_draft"]["send_allowed"] is False
    assert result["discovered_form"] is not None
    assert result["discovered_form"]["attachments"][0]["file_type"] == "pdf"
    assert result["send_allowed"] is False
    assert result["auto_execute_allowed"] is False
    assert result["payment_execution_allowed"] is False
    assert result["automatic_form_submission_allowed"] is False


def test_spam_email_skips_downstream_ai_calls(monkeypatch):
    call_count = {"triage": 0}

    def fake_triage(prompt):
        call_count["triage"] += 1
        return json.dumps({
            "category": "spam_irrelevant",
            "secondary_categories": [],
            "confidence": 0.98,
            "is_spam_or_irrelevant": True,
            "contains_form_indicator": False,
            "reason": "Unsolicited promotional spam.",
        })

    monkeypatch.setattr("app.services.mail_triage_service.ask_groq", fake_triage)
    monkeypatch.setattr(
        "app.services.mail_action_service.ask_groq",
        lambda prompt: (_ for _ in ()).throw(AssertionError("Action AI must not run for spam.")),
    )

    result = process_email_for_review(
        make_form_email(
            subject="WIN A FREE PRIZE NOW",
            body_text="Click here to claim!",
            attachments=[],
        )
    )

    assert call_count["triage"] == 1
    assert result["processing_status"] == "skipped_spam"


def test_batch_processing_isolates_per_email_failures_and_never_sends_whole_inbox(monkeypatch):
    seen_prompts = []

    def fake_triage(prompt):
        seen_prompts.append(prompt)
        if "msg_fail" in prompt:
            raise RuntimeError("SECRET_GROQ_INTERNAL_ERROR")
        if "Classify and categorise" in prompt:
            return json.dumps({
                "category": "informational",
                "secondary_categories": [],
                "confidence": 0.90,
                "is_spam_or_irrelevant": False,
                "contains_form_indicator": False,
                "reason": "General update.",
            })
        if "important or urgent" in prompt:
            return json.dumps({
                "is_important": False,
                "urgency_level": "low",
                "importance_score": 0.2,
                "importance_reasons": [],
                "requires_immediate_attention": False,
                "recommended_notification": "low_priority",
            })
        if "Summarise" in prompt:
            return json.dumps({
                "summary": "Routine update.",
                "key_points": [],
                "sender_request": None,
                "tone": "neutral",
            })
        return json.dumps({
            "primary_intent": "share_information",
            "secondary_intents": [],
            "expects_reply": False,
            "requires_decision": False,
            "payment_mentioned": False,
            "form_mentioned": False,
            "scheduling_mentioned": False,
            "confidence": 0.9,
            "explanation": "FYI update.",
        })

    def fake_action(prompt):
        if "msg_fail" in prompt:
            raise RuntimeError("SECRET_ACTION_ERROR")
        return json.dumps({"action_items": [], "warnings": []})

    monkeypatch.setattr("app.services.mail_triage_service.ask_groq", fake_triage)
    monkeypatch.setattr("app.services.mail_action_service.ask_groq", fake_action)

    emails = [
        make_form_email(message_id="msg_fail", subject="Broken mail", attachments=[]),
        make_form_email(message_id="msg_ok", subject="Weekly Update", attachments=[]),
    ]

    result = process_mailbox_batch(email_fetcher=lambda: emails)

    assert result["total_emails"] == 2
    assert result["completed_count"] == 1
    assert result["failed_count"] == 1
    assert result["batch_status"] == "partially_completed"
    assert "SECRET_GROQ_INTERNAL_ERROR" not in str(result)
    assert result["send_allowed"] is False
    assert result["auto_execute_allowed"] is False

    # Verify no single prompt ever received both emails at once.
    for p in seen_prompts:
        assert not ("msg_fail" in p and "msg_ok" in p)


def test_batch_requires_messages_or_fetcher():
    with pytest.raises(ValueError):
        process_mailbox_batch()


def test_single_step_failure_produces_partially_completed_without_leaking_error(monkeypatch):
    def fake_triage(prompt):
        if "Classify and categorise" in prompt:
            return json.dumps({
                "category": "follow_ups",
                "secondary_categories": [],
                "confidence": 0.90,
                "is_spam_or_irrelevant": False,
                "contains_form_indicator": False,
                "reason": "Follow-up message.",
            })
        if "important or urgent" in prompt:
            raise RuntimeError("SECRET_IMPORTANCE_STACK_TRACE")
        if "Summarise" in prompt:
            return json.dumps({
                "summary": "Following up on status.",
                "key_points": [],
                "sender_request": "Provide status update.",
                "tone": "neutral",
            })
        return json.dumps({
            "primary_intent": "follow_up_on_previous_thread",
            "secondary_intents": [],
            "expects_reply": True,
            "requires_decision": False,
            "payment_mentioned": False,
            "form_mentioned": False,
            "scheduling_mentioned": False,
            "confidence": 0.9,
            "explanation": "Follow up.",
        })

    monkeypatch.setattr("app.services.mail_triage_service.ask_groq", fake_triage)
    monkeypatch.setattr(
        "app.services.mail_action_service.ask_groq",
        lambda prompt: json.dumps({"action_items": [], "warnings": []}),
    )

    result = process_email_for_review(make_form_email(attachments=[]))
    assert result["processing_status"] == "partially_completed"
    assert result["importance"] is None
    assert "SECRET_IMPORTANCE_STACK_TRACE" not in str(result)
