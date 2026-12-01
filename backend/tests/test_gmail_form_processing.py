
import pytest

from app.services.gmail_form_processing_service import (
    process_gmail_form_candidate,
)


def make_discovery(**overrides):
    discovery = {
        "discovery_id": "discovery_001",
        "attachments": [
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "file_type": "pdf",
            }
        ],
        "form_links": [],
    }

    discovery.update(overrides)
    return discovery


def make_classification(**overrides):
    classification = {
        "discovery_id": "discovery_001",
        "classification_status": "likely_form",
        "form_category": "registration",
    }

    classification.update(overrides)
    return classification


def make_downloaded_attachment(**overrides):
    attachment = {
        "attachment_id": "attachment_001",
        "filename": "registration.pdf",
        "file_bytes": b"mock-pdf-content",
    }

    attachment.update(overrides)
    return attachment


def mock_document_processor(file_bytes, filename):
    return {
        "file_type": "pdf",
        "text": "Student registration form",
        "page_count": 1,
        "warnings": [],
    }


def test_process_likely_form_attachment():
    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=mock_document_processor,
    )

    assert result["workflow_status"] == "ready_for_form_understanding"
    assert len(result["processed_attachments"]) == 1
    assert result["processed_attachments"][0]["processing_status"] == "processed"


def test_not_form_stops_processing():
    def processor_should_not_run(file_bytes, filename):
        raise AssertionError("Document processor should not run.")

    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(
            classification_status="not_form",
            form_category="unknown",
        ),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=processor_should_not_run,
    )

    assert result["workflow_status"] == "not_a_form"
    assert result["processed_attachments"] == []


def test_uncertain_candidate_waits_for_user_review():
    def processor_should_not_run(file_bytes, filename):
        raise AssertionError("Document processor should not run.")

    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(
            classification_status="needs_review",
            form_category="unknown",
        ),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=processor_should_not_run,
    )

    assert result["workflow_status"] == "awaiting_user_review"
    assert result["processed_attachments"] == []


def test_missing_downloaded_attachment_waits_for_review():
    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[],
        document_processor=mock_document_processor,
    )

    assert result["workflow_status"] == "awaiting_user_review"
    assert result["processed_attachments"] == []
    assert any(
        "has not been downloaded" in warning
        for warning in result["warnings"]
    )


def test_missing_document_processor_skips_processing():
    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
    )

    assert result["workflow_status"] == "awaiting_user_review"
    assert result["processed_attachments"] == []
    assert any(
        "Document processor was not provided" in warning
        for warning in result["warnings"]
    )


def test_document_processing_failure_is_handled_safely():
    def failing_processor(file_bytes, filename):
        raise RuntimeError("Sensitive internal error")

    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=failing_processor,
    )

    assert result["workflow_status"] == "attachment_processing_failed"
    assert result["processed_attachments"][0]["processing_status"] == "failed"
    assert "Sensitive internal error" not in str(result)


def test_discovery_and_classification_ids_must_match():
    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(
                discovery_id="different_discovery"
            ),
        )


def test_duplicate_downloaded_attachment_ids_are_rejected():
    duplicate_attachments = [
        make_downloaded_attachment(),
        make_downloaded_attachment(),
    ]

    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(),
            downloaded_attachments=duplicate_attachments,
        )


def test_duplicate_discovered_attachment_ids_are_rejected():
    discovery = make_discovery(
        attachments=[
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "file_type": "pdf",
            },
            {
                "attachment_id": "attachment_001",
                "filename": "another.pdf",
                "file_type": "pdf",
            },
        ]
    )

    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=discovery,
            classification=make_classification(),
        )


def test_filename_mismatch_prevents_processing():
    def processor_should_not_run(file_bytes, filename):
        raise AssertionError("Mismatched attachment must not be processed.")

    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[
            make_downloaded_attachment(filename="different.pdf")
        ],
        document_processor=processor_should_not_run,
    )

    assert result["processed_attachments"] == []
    assert result["workflow_status"] == "awaiting_user_review"
    assert any(
        "metadata mismatch" in warning
        for warning in result["warnings"]
    )


def test_form_link_is_preserved_but_not_marked_ready():
    result = process_gmail_form_candidate(
        discovery=make_discovery(
            attachments=[],
            form_links=["https://forms.gle/example123"],
        ),
        classification=make_classification(),
    )

    assert result["form_links"] == ["https://forms.gle/example123"]
    assert result["workflow_status"] == "awaiting_user_review"
    assert any(
        "have been identified but have not been opened" in warning
        for warning in result["warnings"]
    )


def test_unsupported_attachment_is_skipped():
    result = process_gmail_form_candidate(
        discovery=make_discovery(
            attachments=[
                {
                    "attachment_id": "attachment_002",
                    "filename": "image.gif",
                    "file_type": "gif",
                }
            ]
        ),
        classification=make_classification(),
        downloaded_attachments=[
            make_downloaded_attachment(
                attachment_id="attachment_002",
                filename="image.gif",
            )
        ],
        document_processor=mock_document_processor,
    )

    assert result["processed_attachments"] == []
    assert result["workflow_status"] == "awaiting_user_review"
    assert any(
        "Unsupported attachment type" in warning
        for warning in result["warnings"]
    )


def test_automatic_submission_is_never_allowed():
    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=mock_document_processor,
    )

    assert result["automatic_submission_allowed"] is False
    assert result["requires_user_review"] is True


def test_invalid_classification_status_is_rejected():
    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(
                classification_status="approved"
            ),
        )


def test_empty_attachment_content_is_rejected():
    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(),
            downloaded_attachments=[
                make_downloaded_attachment(file_bytes=b"")
            ],
            document_processor=mock_document_processor,
        )


def test_multiple_attachments_are_processed():
    discovery = make_discovery(
        attachments=[
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "file_type": "pdf",
            },
            {
                "attachment_id": "attachment_002",
                "filename": "instructions.docx",
                "file_type": "docx",
            },
        ]
    )

    downloaded = [
        make_downloaded_attachment(),
        make_downloaded_attachment(
            attachment_id="attachment_002",
            filename="instructions.docx",
        ),
    ]

    result = process_gmail_form_candidate(
        discovery=discovery,
        classification=make_classification(),
        downloaded_attachments=downloaded,
        document_processor=mock_document_processor,
    )

    assert len(result["processed_attachments"]) == 2
    assert all(
        item["processing_status"] == "processed"
        for item in result["processed_attachments"]
    )


def test_discovery_id_is_preserved():
    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=mock_document_processor,
    )

    assert result["discovery_id"] == "discovery_001"


def test_downloaded_attachment_not_in_discovery_is_rejected():
    with pytest.raises(ValueError, match="does not belong to this discovery"):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(),
            downloaded_attachments=[
                make_downloaded_attachment(
                    attachment_id="unknown_attachment"
                )
            ],
            document_processor=mock_document_processor,
        )


def test_oversized_attachment_is_rejected():
    with pytest.raises(ValueError):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(),
            downloaded_attachments=[
                make_downloaded_attachment(
                    file_bytes=b"x" * (10 * 1024 * 1024 + 1)
                )
            ],
            document_processor=mock_document_processor,
        )


def test_invalid_form_link_is_rejected():
    with pytest.raises(ValueError, match="Invalid discovered form link"):
        process_gmail_form_candidate(
            discovery=make_discovery(
                attachments=[],
                form_links=["javascript:alert(1)"],
            ),
            classification=make_classification(),
        )


def test_invalid_discovered_filename_is_rejected():
    with pytest.raises(ValueError, match="Invalid discovered attachment filename"):
        process_gmail_form_candidate(
            discovery=make_discovery(
                attachments=[
                    {
                        "attachment_id": "attachment_001",
                        "filename": "../private.pdf",
                        "file_type": "pdf",
                    }
                ]
            ),
            classification=make_classification(),
        )


def test_invalid_form_category_is_rejected():
    with pytest.raises(ValueError, match="Invalid form category"):
        process_gmail_form_candidate(
            discovery=make_discovery(),
            classification=make_classification(
                form_category="approved",
            ),
        )


def test_link_only_candidate_never_claims_attachment_readiness():
    result = process_gmail_form_candidate(
        discovery=make_discovery(
            attachments=[],
            form_links=["https://forms.gle/example123"],
        ),
        classification=make_classification(),
    )

    assert result["workflow_status"] == "awaiting_user_review"
    assert result["processed_attachments"] == []


def test_no_attachments_or_links_waits_for_review():
    result = process_gmail_form_candidate(
        discovery=make_discovery(
            attachments=[],
            form_links=[],
        ),
        classification=make_classification(),
    )

    assert result["workflow_status"] == "awaiting_user_review"
    assert any(
        "No attachment was processed" in warning
        for warning in result["warnings"]
    )


def test_processor_returning_invalid_result_is_handled_safely():
    def invalid_processor(file_bytes, filename):
        return "not a dictionary"

    result = process_gmail_form_candidate(
        discovery=make_discovery(),
        classification=make_classification(),
        downloaded_attachments=[make_downloaded_attachment()],
        document_processor=invalid_processor,
    )

    assert result["workflow_status"] == "attachment_processing_failed"
    assert result["processed_attachments"][0]["processing_status"] == "failed"


def test_mixed_success_and_failure_reports_failure():
    discovery = make_discovery(
        attachments=[
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "file_type": "pdf",
            },
            {
                "attachment_id": "attachment_002",
                "filename": "instructions.docx",
                "file_type": "docx",
            },
        ]
    )

    downloaded = [
        make_downloaded_attachment(),
        make_downloaded_attachment(
            attachment_id="attachment_002",
            filename="instructions.docx",
        ),
    ]

    def mixed_processor(file_bytes, filename):
        if filename == "instructions.docx":
            raise RuntimeError("Internal error")
        return {"text": "Registration form"}

    result = process_gmail_form_candidate(
        discovery=discovery,
        classification=make_classification(),
        downloaded_attachments=downloaded,
        document_processor=mixed_processor,
    )

    assert result["workflow_status"] == "attachment_processing_failed"
    assert len(result["processed_attachments"]) == 2
