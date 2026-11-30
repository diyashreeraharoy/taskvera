
from app.services.gmail_form_discovery_service import (
    discover_forms_from_message,
    discover_forms_from_messages,
)


def make_message(**overrides):
    message = {
        "message_id": "message_001",
        "thread_id": "thread_001",
        "subject": "College Registration Form",
        "sender": "admissions@example.com",
        "received_at": 1796064000,
        "snippet": "Please complete the registration form.",
        "body_text": "Please fill out the form attached to this email.",
        "attachments": [
            {
                "attachment_id": "attachment_001",
                "filename": "registration.pdf",
                "mime_type": "application/pdf",
                "size": 12000,
            }
        ],
    }

    message.update(overrides)
    return message


def test_detect_form_with_pdf_attachment():
    result = discover_forms_from_message(make_message())

    assert result is not None
    assert result["subject"] == "College Registration Form"
    assert len(result["attachments"]) == 1
    assert result["attachments"][0]["file_type"] == "pdf"


def test_detect_google_forms_link():
    result = discover_forms_from_message(
        make_message(
            subject="Please complete this",
            snippet="Please register here.",
            body_text="Registration link: https://forms.gle/example123",
            attachments=[],
        )
    )

    assert result is not None
    assert len(result["form_links"]) == 1


def test_detect_office_forms_link():
    result = discover_forms_from_message(
        make_message(
            body_text="Complete the application: https://forms.office.com/example",
            attachments=[],
        )
    )

    assert result is not None
    assert len(result["form_links"]) == 1


def test_ignore_ordinary_email_without_form_signals():
    result = discover_forms_from_message(
        make_message(
            subject="Meeting notes",
            snippet="Here are the meeting notes.",
            body_text="Please review the discussion.",
            attachments=[],
        )
    )

    assert result is None


def test_ignore_ordinary_pdf_without_form_language():
    result = discover_forms_from_message(
        make_message(
            subject="Monthly report",
            snippet="Please see the attached report.",
            body_text="The report contains monthly statistics.",
        )
    )

    assert result is None


def test_ignore_unsupported_attachment_without_form_signals():
    result = discover_forms_from_message(
        make_message(
            subject="Photo",
            snippet="Here is the image.",
            body_text="Please see the attached photo.",
            attachments=[
                {
                    "attachment_id": "attachment_002",
                    "filename": "photo.gif",
                    "mime_type": "image/gif",
                    "size": 5000,
                }
            ],
        )
    )

    assert result is None


def test_detect_docx_attachment():
    result = discover_forms_from_message(
        make_message(
            attachments=[
                {
                    "attachment_id": "attachment_003",
                    "filename": "application.docx",
                    "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    "size": 15000,
                }
            ]
        )
    )

    assert result is not None
    assert result["attachments"][0]["file_type"] == "docx"


def test_discovery_id_is_stable_for_same_message():
    first = discover_forms_from_message(make_message())
    second = discover_forms_from_message(make_message())

    assert first["discovery_id"] == second["discovery_id"]


def test_batch_discovery_removes_duplicate_messages():
    messages = [
        make_message(),
        make_message(),
        make_message(message_id="message_002"),
    ]

    results = discover_forms_from_messages(messages)

    assert len(results) == 2


def test_batch_discovery_ignores_non_form_messages():
    messages = [
        make_message(),
        make_message(
            message_id="message_002",
            subject="Normal conversation",
            snippet="Hello, how are you?",
            body_text="Let's meet tomorrow.",
            attachments=[],
        ),
    ]

    results = discover_forms_from_messages(messages)

    assert len(results) == 1


def test_unknown_form_domain_is_not_treated_as_known_form_link():
    result = discover_forms_from_message(
        make_message(
            subject="Please register",
            snippet="Registration link",
            body_text="https://example.com/register",
            attachments=[],
        )
    )

    assert result is None


def test_discovery_requires_user_review():
    result = discover_forms_from_message(make_message())

    assert result["requires_user_review"] is True
    assert result["classification_status"] == "pending_classification"
