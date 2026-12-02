import json

import pytest

from app.services.gmail_form_pipeline_service import (
    process_discovered_gmail_form,
    run_gmail_form_pipeline,
)


def make_gmail_message(**overrides):
    message = {
        "message_id": "msg_001",
        "thread_id": "thread_001",
        "subject": "University Registration Form",
        "sender": "admissions@university.edu",
        "received_at": 1796064000,
        "snippet": "Please complete the registration form.",
        "body_text": "Please fill out the attached registration form.",
        "attachments": [
            {
                "attachment_id": "att_001",
                "filename": "registration.pdf",
                "mime_type": "application/pdf",
                "size": 1024,
            }
        ],
    }
    message.update(overrides)
    return message


def make_understanding_payload(title="Registration Form", source_type="gmail"):
    return {
        "form_title": title,
        "source_type": source_type,
        "language": "English",
        "sections": [
            {
                "section_title": "Personal Details",
                "fields": [
                    {
                        "field_label": "Full Name",
                        "field_type": "text",
                        "required": True,
                        "required_evidence": "Marked with *",
                        "options": [],
                        "validation": {},
                        "description": None,
                        "confidence": 0.96,
                    }
                ],
            }
        ],
        "warnings": [],
    }


def test_pipeline_end_to_end_with_injected_fetchers(monkeypatch):
    monkeypatch.setattr(
        "app.services.gmail_form_classification_service.ask_groq",
        lambda prompt: json.dumps({
            "is_form": True,
            "form_category": "registration",
            "confidence": 0.94,
            "reason": "Registration form attached.",
        }),
    )
    monkeypatch.setattr(
        "app.services.form_understanding_service.ask_groq",
        lambda prompt: json.dumps(make_understanding_payload()),
    )

    result = run_gmail_form_pipeline(
        message_fetcher=lambda: [make_gmail_message()],
        attachment_fetcher=lambda msg_id, att_id: b"%PDF-mock-bytes",
        document_processor=lambda file_bytes, filename: {
            "file_type": "pdf",
            "text": "Full Name *",
            "page_count": 1,
            "warnings": [],
        },
    )

    assert result["pipeline_status"] == "completed"
    assert result["discovered_count"] == 1
    assert result["completed_count"] == 1
    assert result["requires_user_review"] is True
    assert result["automatic_submission_allowed"] is False

    candidate = result["candidates"][0]
    assert candidate["workflow_status"] == "completed"
    assert len(candidate["understood_forms"]) == 1
    assert candidate["attachments"][0]["download_status"] == "downloaded"
    assert candidate["attachments"][0]["processing_status"] == "processed"
    assert candidate["attachments"][0]["understanding_status"] == "completed"


def test_one_failed_attachment_does_not_stop_other_attachment(monkeypatch):
    monkeypatch.setattr(
        "app.services.gmail_form_classification_service.ask_groq",
        lambda prompt: json.dumps({
            "is_form": True,
            "form_category": "admission",
            "confidence": 0.92,
            "reason": "Admission forms attached.",
        }),
    )
    monkeypatch.setattr(
        "app.services.form_understanding_service.ask_groq",
        lambda prompt: json.dumps(make_understanding_payload("Admission Form")),
    )

    msg = make_gmail_message(
        attachments=[
            {
                "attachment_id": "att_bad",
                "filename": "corrupt.pdf",
                "mime_type": "application/pdf",
                "size": 500,
            },
            {
                "attachment_id": "att_good",
                "filename": "valid_form.pdf",
                "mime_type": "application/pdf",
                "size": 1500,
            },
        ]
    )

    def mixed_processor(file_bytes, filename):
        if filename == "corrupt.pdf":
            raise RuntimeError("SECRET_INTERNAL_TRACEBACK_TOKEN")
        return {
            "file_type": "pdf",
            "text": "Full Name *",
            "page_count": 1,
            "warnings": [],
        }

    result = run_gmail_form_pipeline(
        messages=[msg],
        attachment_fetcher=lambda msg_id, att_id: b"%PDF-mock-bytes",
        document_processor=mixed_processor,
    )

    assert result["pipeline_status"] == "partially_completed"
    candidate = result["candidates"][0]
    assert candidate["workflow_status"] == "partially_completed"
    assert len(candidate["understood_forms"]) == 1
    assert candidate["understood_forms"][0]["attachment_id"] == "att_good"

    statuses = {a["attachment_id"]: a for a in candidate["attachments"]}
    assert statuses["att_bad"]["processing_status"] == "failed"
    assert statuses["att_good"]["understanding_status"] == "completed"
    assert "SECRET_INTERNAL_TRACEBACK_TOKEN" not in str(result)


def test_attachment_download_failure_is_isolated(monkeypatch):
    monkeypatch.setattr(
        "app.services.gmail_form_classification_service.ask_groq",
        lambda prompt: json.dumps({
            "is_form": True,
            "form_category": "application",
            "confidence": 0.91,
            "reason": "Application forms attached.",
        }),
    )
    monkeypatch.setattr(
        "app.services.form_understanding_service.ask_groq",
        lambda prompt: json.dumps(make_understanding_payload()),
    )

    msg = make_gmail_message(
        attachments=[
            {
                "attachment_id": "att_dl_fail",
                "filename": "broken.pdf",
                "mime_type": "application/pdf",
                "size": 500,
            },
            {
                "attachment_id": "att_dl_ok",
                "filename": "good.pdf",
                "mime_type": "application/pdf",
                "size": 1000,
            },
        ]
    )

    def flaky_fetcher(msg_id, att_id):
        if att_id == "att_dl_fail":
            raise ConnectionError("oauth_token_secret_leak")
        return b"%PDF-valid"

    result = run_gmail_form_pipeline(
        messages=[msg],
        attachment_fetcher=flaky_fetcher,
        document_processor=lambda b, f: {"file_type": "pdf", "text": "Name:", "warnings": []},
    )

    candidate = result["candidates"][0]
    assert candidate["workflow_status"] == "partially_completed"
    assert len(candidate["understood_forms"]) == 1
    statuses = {a["attachment_id"]: a for a in candidate["attachments"]}
    assert statuses["att_dl_fail"]["download_status"] == "failed"
    assert statuses["att_dl_ok"]["understanding_status"] == "completed"
    assert "oauth_token_secret_leak" not in str(result)


def test_multiple_discovered_forms_isolated_on_failure(monkeypatch):
    def fake_classifier(discovery):
        if discovery["message_id"] == "msg_bad":
            raise RuntimeError("Internal classifier crash")
        return {
            "discovery_id": discovery["discovery_id"],
            "classification_status": "likely_form",
            "form_category": "registration",
            "confidence": 0.95,
            "reason": "Registration form.",
            "requires_user_review": True,
            "automatic_submission_allowed": False,
        }

    monkeypatch.setattr(
        "app.services.form_understanding_service.ask_groq",
        lambda prompt: json.dumps(make_understanding_payload()),
    )

    messages = [
        make_gmail_message(message_id="msg_bad"),
        make_gmail_message(message_id="msg_good"),
    ]

    result = run_gmail_form_pipeline(
        messages=messages,
        classifier=fake_classifier,
        attachment_fetcher=lambda m, a: b"%PDF-valid",
        document_processor=lambda b, f: {"file_type": "pdf", "text": "Name:", "warnings": []},
    )

    assert result["discovered_count"] == 2
    assert result["failed_count"] == 1
    assert result["completed_count"] == 1
    assert result["pipeline_status"] == "partially_completed"


def test_not_form_and_needs_review_never_download_attachments():
    def should_not_fetch(msg_id, att_id):
        raise AssertionError("Attachments must not be fetched for non-forms or unreviewed candidates.")

    discovery = {
        "discovery_id": "disc_001",
        "message_id": "msg_001",
        "subject": "Report",
        "attachments": [
            {
                "attachment_id": "att_001",
                "filename": "report.pdf",
                "mime_type": "application/pdf",
                "file_type": "pdf",
            }
        ],
        "form_links": [],
    }

    not_form_res = process_discovered_gmail_form(
        discovery,
        attachment_fetcher=should_not_fetch,
        classifier=lambda d: {
            "discovery_id": d["discovery_id"],
            "classification_status": "not_form",
            "form_category": "unknown",
            "confidence": 0.95,
            "reason": "Not a form.",
        },
    )
    assert not_form_res["workflow_status"] == "not_a_form"

    review_res = process_discovered_gmail_form(
        discovery,
        attachment_fetcher=should_not_fetch,
        classifier=lambda d: {
            "discovery_id": d["discovery_id"],
            "classification_status": "needs_review",
            "form_category": "unknown",
            "confidence": 0.45,
            "reason": "Uncertain.",
        },
    )
    assert review_res["workflow_status"] == "awaiting_user_review"


def test_link_only_form_never_fetches_external_url(monkeypatch):
    monkeypatch.setattr(
        "app.services.gmail_form_classification_service.ask_groq",
        lambda prompt: json.dumps({
            "is_form": True,
            "form_category": "survey",
            "confidence": 0.93,
            "reason": "Google Form link.",
        }),
    )

    msg = make_gmail_message(
        body_text="Complete survey: https://forms.gle/abc123",
        attachments=[],
    )

    result = run_gmail_form_pipeline(messages=[msg])
    assert result["pipeline_status"] == "awaiting_user_review"
    assert result["candidates"][0]["workflow_status"] == "awaiting_user_review"
    assert result["candidates"][0]["form_links"] == ["https://forms.gle/abc123"]


def test_empty_discovery_batch_returns_no_forms_found():
    msg = make_gmail_message(
        subject="Lunch tomorrow",
        snippet="Want to grab lunch?",
        body_text="Let's meet at noon.",
        attachments=[],
    )
    result = run_gmail_form_pipeline(messages=[msg])
    assert result["pipeline_status"] == "no_forms_found"
    assert result["discovered_count"] == 0


def test_requires_messages_or_message_fetcher():
    with pytest.raises(ValueError):
        run_gmail_form_pipeline()
