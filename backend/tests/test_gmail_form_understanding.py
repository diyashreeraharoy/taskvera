
import pytest

from app.services.gmail_form_understanding_service import (
    understand_gmail_forms,
)


def make_processing_result(**overrides):
    result = {
        "discovery_id": "discovery_001",
        "workflow_status": "ready_for_form_understanding",
        "processed_attachments": [
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "processing_status": "processed",
                "extracted_document": {
                    "file_type": "pdf",
                    "text": (
                        "Student Registration Form\n"
                        "Name:\nEmail:\nDate of Birth:"
                    ),
                    "page_count": 1,
                    "warnings": [],
                },
            }
        ],
    }

    result.update(overrides)
    return result


def mock_understand_form(monkeypatch, response=None, error=None):
    def fake_understand_form(form_text, source_type):
        if error:
            raise error

        return response or {
            "form_title": "Student Registration Form",
            "source_type": source_type,
            "language": "English",
            "sections": [
                {
                    "section_title": "Personal Details",
                    "fields": [
                        {
                            "field_label": "Name",
                            "field_type": "text",
                            "required": True,
                            "required_evidence": None,
                            "options": [],
                            "validation": {},
                            "description": None,
                            "confidence": 0.98,
                        }
                    ],
                }
            ],
            "warnings": [],
        }

    monkeypatch.setattr(
        "app.services.gmail_form_understanding_service.understand_form",
        fake_understand_form,
    )


def test_understand_gmail_attachment(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(make_processing_result())

    assert result["understanding_status"] == "completed"
    assert len(result["understood_forms"]) == 1
    assert result["understood_forms"][0]["understanding_status"] == "completed"


def test_gmail_source_type_is_preserved(monkeypatch):
    captured = {}

    def fake_understand_form(form_text, source_type):
        captured["source_type"] = source_type

        return {
            "form_title": "Registration Form",
            "source_type": source_type,
            "language": "English",
            "sections": [],
            "warnings": [],
        }

    monkeypatch.setattr(
        "app.services.gmail_form_understanding_service.understand_form",
        fake_understand_form,
    )

    understand_gmail_forms(make_processing_result())

    assert captured["source_type"] == "gmail"


def test_extracted_text_is_passed_to_existing_service(monkeypatch):
    captured = {}

    def fake_understand_form(form_text, source_type):
        captured["text"] = form_text

        return {
            "form_title": "Registration Form",
            "source_type": source_type,
            "language": "English",
            "sections": [],
            "warnings": [],
        }

    monkeypatch.setattr(
        "app.services.gmail_form_understanding_service.understand_form",
        fake_understand_form,
    )

    understand_gmail_forms(make_processing_result())

    assert "Student Registration Form" in captured["text"]
    assert "Date of Birth" in captured["text"]


def test_non_ready_candidate_is_not_processed(monkeypatch):
    def should_not_run(form_text, source_type):
        raise AssertionError("Form understanding should not run.")

    monkeypatch.setattr(
        "app.services.gmail_form_understanding_service.understand_form",
        should_not_run,
    )

    result = understand_gmail_forms(
        make_processing_result(workflow_status="awaiting_user_review")
    )

    assert result["understanding_status"] == "not_processed"
    assert result["understood_forms"] == []


def test_failed_document_processing_is_skipped(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "failed",
                    "extracted_document": None,
                }
            ]
        )
    )

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"] == []
    assert len(result["warnings"]) > 0


def test_empty_extracted_text_is_skipped(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "processed",
                    "extracted_document": {
                        "text": "   ",
                    },
                }
            ]
        )
    )

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"] == []


def test_missing_extracted_document_is_skipped(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "processed",
                    "extracted_document": None,
                }
            ]
        )
    )

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"] == []


def test_form_understanding_failure_is_handled_safely(monkeypatch):
    mock_understand_form(
        monkeypatch,
        error=RuntimeError("Sensitive internal error"),
    )

    result = understand_gmail_forms(make_processing_result())

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"][0]["understanding_status"] == "failed"
    assert "Sensitive internal error" not in str(result)


def test_multiple_attachments_are_understood(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "processed",
                    "extracted_document": {
                        "text": "Student Registration Form",
                    },
                },
                {
                    "attachment_id": "attachment_002",
                    "filename": "details.docx",
                    "processing_status": "processed",
                    "extracted_document": {
                        "text": "Additional Student Details Form",
                    },
                },
            ]
        )
    )

    assert result["understanding_status"] == "completed"
    assert len(result["understood_forms"]) == 2


def test_partial_success_is_reported(monkeypatch):
    call_count = {"value": 0}

    def fake_understand_form(form_text, source_type):
        call_count["value"] += 1

        if call_count["value"] == 2:
            raise RuntimeError("Simulated failure")

        return {
            "form_title": "Registration Form",
            "source_type": source_type,
            "language": "English",
            "sections": [],
            "warnings": [],
        }

    monkeypatch.setattr(
        "app.services.gmail_form_understanding_service.understand_form",
        fake_understand_form,
    )

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "processed",
                    "extracted_document": {"text": "Registration Form"},
                },
                {
                    "attachment_id": "attachment_002",
                    "filename": "details.docx",
                    "processing_status": "processed",
                    "extracted_document": {"text": "Details Form"},
                },
            ]
        )
    )

    assert result["understanding_status"] == "partially_completed"
    assert len(result["understood_forms"]) == 2


def test_discovery_id_is_preserved(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(discovery_id="unique_discovery_123")
    )

    assert result["discovery_id"] == "unique_discovery_123"


def test_automatic_submission_is_never_allowed(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(make_processing_result())

    assert result["automatic_submission_allowed"] is False
    assert result["requires_user_review"] is True


def test_invalid_discovery_id_is_rejected():
    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(discovery_id="   ")
        )


def test_invalid_attachment_information_is_rejected():
    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(
                processed_attachments=["invalid attachment"]
            )
        )


def test_empty_attachment_list_requires_review():
    result = understand_gmail_forms(
        make_processing_result(processed_attachments=[])
    )

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"] == []


def test_unknown_workflow_status_is_rejected():
    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(workflow_status="unknown_status")
        )


def test_duplicate_attachment_ids_are_rejected():
    attachment = {
        "attachment_id": "attachment_001",
        "filename": "registration.pdf",
        "processing_status": "processed",
        "extracted_document": {"text": "Registration Form"},
    }

    with pytest.raises(ValueError, match="Duplicate processed attachment IDs"):
        understand_gmail_forms(
            make_processing_result(
                processed_attachments=[attachment, attachment]
            )
        )


def test_too_many_attachments_are_rejected():
    attachments = [
        {
            "attachment_id": f"attachment_{index}",
            "filename": f"form_{index}.pdf",
            "processing_status": "failed",
            "extracted_document": None,
        }
        for index in range(51)
    ]

    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(processed_attachments=attachments)
        )


def test_invalid_processing_status_is_rejected():
    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(
                processed_attachments=[
                    {
                        "attachment_id": "attachment_001",
                        "filename": "registration.pdf",
                        "processing_status": "approved",
                        "extracted_document": None,
                    }
                ]
            )
        )


def test_invalid_understanding_result_is_handled_safely(monkeypatch):
    mock_understand_form(
        monkeypatch,
        response="not a dictionary",
    )

    result = understand_gmail_forms(make_processing_result())

    assert result["understanding_status"] == "needs_review"
    assert result["understood_forms"][0]["understanding_status"] == "failed"
    assert "not a dictionary" not in str(result)


def test_success_with_skipped_attachment_is_partial(monkeypatch):
    mock_understand_form(monkeypatch)

    result = understand_gmail_forms(
        make_processing_result(
            processed_attachments=[
                {
                    "attachment_id": "attachment_001",
                    "filename": "registration.pdf",
                    "processing_status": "processed",
                    "extracted_document": {
                        "text": "Registration Form",
                    },
                },
                {
                    "attachment_id": "attachment_002",
                    "filename": "unreadable.pdf",
                    "processing_status": "processed",
                    "extracted_document": {
                        "text": "   ",
                    },
                },
            ]
        )
    )

    assert result["understanding_status"] == "partially_completed"
    assert len(result["understood_forms"]) == 1
    assert len(result["warnings"]) > 0


def test_oversized_discovery_id_is_rejected():
    with pytest.raises(ValueError):
        understand_gmail_forms(
            make_processing_result(discovery_id="x" * 101)
        )
