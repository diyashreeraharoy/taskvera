import json
from unittest.mock import patch

import pytest

from app.services.mail_triage_service import (
    classify_email,
    detect_important_email,
    summarize_email,
    understand_email_intent,
)


def make_email(**overrides):
    email = {
        "message_id": "mail_001",
        "thread_id": "thread_001",
        "subject": "Electricity Bill Due Friday",
        "sender": "billing@powerutility.example",
        "received_at": 1796064000,
        "snippet": "Your monthly bill of $120 is due on Friday.",
        "body_text": "Please review your electricity invoice due this Friday.",
        "attachments": [],
    }
    email.update(overrides)
    return email


@pytest.mark.parametrize(
    "category",
    [
        "important_urgent",
        "bills_payment",
        "appointments_scheduling",
        "forms_applications",
        "follow_ups",
        "informational",
        "spam_irrelevant",
    ],
)
def test_classify_all_supported_categories(category):
    ai_payload = {
        "category": category,
        "secondary_categories": [],
        "confidence": 0.91,
        "is_spam_or_irrelevant": category == "spam_irrelevant",
        "contains_form_indicator": category == "forms_applications",
        "reason": f"Classified as {category}.",
    }

    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        result = classify_email(make_email())

    assert result["message_id"] == "mail_001"
    assert result["category"] == category
    assert result["is_spam_or_irrelevant"] is (category == "spam_irrelevant")
    assert result["contains_form_indicator"] is (category == "forms_applications")


def test_detect_important_email():
    ai_payload = {
        "is_important": True,
        "urgency_level": "high",
        "importance_score": 0.92,
        "importance_reasons": ["Bill payment deadline approaching."],
        "requires_immediate_attention": True,
        "recommended_notification": "immediate_alert",
    }

    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        result = detect_important_email(make_email())

    assert result["is_important"] is True
    assert result["urgency_level"] == "high"
    assert result["recommended_notification"] == "immediate_alert"


def test_summarize_email_handles_markdown_fence():
    ai_payload = """```json
{
    "summary": "Monthly electricity bill of $120 is due Friday.",
    "key_points": ["Amount: $120", "Due Friday"],
    "sender_request": "Review and pay the electricity bill.",
    "tone": "formal"
}
```"""

    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value=ai_payload,
    ):
        result = summarize_email(make_email())

    assert "electricity bill" in result["summary"].lower()
    assert len(result["key_points"]) == 2
    assert result["tone"] == "formal"


def test_understand_email_intent_enforces_approval_flags():
    ai_payload = {
        "primary_intent": "request_payment",
        "secondary_intents": ["request_action"],
        "expects_reply": False,
        "requires_decision": True,
        "payment_mentioned": True,
        "form_mentioned": False,
        "scheduling_mentioned": False,
        "confidence": 0.94,
        "explanation": "The sender is reminding the user of an upcoming bill payment.",
    }

    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value=json.dumps(ai_payload),
    ):
        result = understand_email_intent(make_email())

    assert result["primary_intent"] == "request_payment"
    assert result["payment_mentioned"] is True
    assert result["requires_user_approval_for_actions"] is True
    assert result["auto_execute_allowed"] is False


def test_triage_prompt_marks_email_untrusted_and_truncates_long_body():
    captured = {}

    def fake_groq(prompt):
        captured["prompt"] = prompt
        return json.dumps({
            "category": "informational",
            "secondary_categories": [],
            "confidence": 0.88,
            "is_spam_or_irrelevant": False,
            "contains_form_indicator": False,
            "reason": "Informational email.",
        })

    long_body = "A" * 20000
    with patch(
        "app.services.mail_triage_service.ask_groq",
        side_effect=fake_groq,
    ):
        classify_email(make_email(body_text=long_body))

    assert "UNTRUSTED DATA" in captured["prompt"]
    assert len(captured["prompt"]) < 10000


def test_reject_extra_fields_and_invalid_json():
    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value=json.dumps({
            "category": "informational",
            "secondary_categories": [],
            "confidence": 0.9,
            "is_spam_or_irrelevant": False,
            "contains_form_indicator": False,
            "reason": "Ok.",
            "auto_send_reply": True,
        }),
    ):
        with pytest.raises(ValueError):
            classify_email(make_email())

    with patch(
        "app.services.mail_triage_service.ask_groq",
        return_value="not valid json",
    ):
        with pytest.raises(ValueError):
            summarize_email(make_email())


def test_reject_empty_email_content():
    with pytest.raises(ValueError):
        classify_email(make_email(subject="", snippet="", body_text="   "))
