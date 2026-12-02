import json
import re
from typing import Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)


MAX_MAIL_BODY_FOR_AI = 4000
MAX_MAIL_SUBJECT_LENGTH = 1000
MAX_MAIL_ATTACHMENTS = 50
MAX_USER_INSTRUCTIONS_LENGTH = 1000

EmailCategory = Literal[
    "important_urgent",
    "bills_payment",
    "appointments_scheduling",
    "forms_applications",
    "follow_ups",
    "informational",
    "spam_irrelevant",
]

ModelT = TypeVar("ModelT", bound=BaseModel)


class MailAttachmentMeta(BaseModel):
    """Normalized attachment metadata supplied by an authorized Gmail integration."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=500)
    filename: str = Field(min_length=1, max_length=500)
    mime_type: str = Field(default="", max_length=200)
    size: int = Field(default=0, ge=0)

    @field_validator("attachment_id", "filename")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Attachment metadata cannot be blank.")
        return value


class MailMessageInput(BaseModel):
    """
    Normalized, authorized email data consumed by Mail Manager services.

    Compatible with GmailMessageInput from gmail_form_discovery_service.
    """

    model_config = ConfigDict(extra="forbid")

    message_id: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, max_length=500)
    subject: str = Field(default="", max_length=MAX_MAIL_SUBJECT_LENGTH)
    sender: str = Field(default="", max_length=500)
    to: list[str] = Field(default_factory=list, max_length=50)
    cc: list[str] = Field(default_factory=list, max_length=50)
    received_at: int = Field(default=0, ge=0)
    snippet: str = Field(default="", max_length=5000)
    body_text: str = Field(default="", max_length=30000)
    labels: list[str] = Field(default_factory=list, max_length=50)
    is_unread: bool = True
    attachments: list[MailAttachmentMeta] = Field(
        default_factory=list,
        max_length=MAX_MAIL_ATTACHMENTS,
    )

    @field_validator("message_id")
    @classmethod
    def validate_message_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message ID cannot be blank.")
        return value


def validate_mail_input(email: MailMessageInput | dict[str, Any]) -> MailMessageInput:
    """Validate normalized email input and ensure at least minimal content exists."""

    if isinstance(email, MailMessageInput):
        validated = email
    elif isinstance(email, dict):
        validated = MailMessageInput.model_validate(email)
    else:
        raise ValueError("Email input must be a MailMessageInput or dictionary.")

    if not any([
        validated.subject.strip(),
        validated.snippet.strip(),
        validated.body_text.strip(),
    ]):
        raise ValueError(
            "Email must contain a subject, snippet, or body text to analyze."
        )

    return validated


def build_untrusted_email_payload(email: MailMessageInput) -> dict[str, Any]:
    """
    Build a minimal, bounded single-email payload for Groq prompts.

    Excludes attachment binary data, full inbox context, and Vault data.
    """

    body_excerpt = email.body_text.strip()[:MAX_MAIL_BODY_FOR_AI]
    if not body_excerpt:
        body_excerpt = email.snippet.strip()[:MAX_MAIL_BODY_FOR_AI]

    return {
        "message_id": email.message_id,
        "sender_untrusted": email.sender[:250],
        "subject_untrusted": email.subject[:300],
        "snippet_untrusted": email.snippet[:500],
        "body_untrusted": body_excerpt,
        "attachment_filenames_untrusted": [
            att.filename[:100] for att in email.attachments[:10]
        ],
        "labels": email.labels[:20],
    }


def strip_markdown_json_fence(raw_text: str) -> str:
    """Remove optional surrounding Markdown JSON code fences."""

    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_ai_json_response(
    raw_response: str,
    model_cls: type[ModelT],
    error_message: str,
) -> ModelT:
    """Strictly parse and validate Groq JSON output against a Pydantic model."""

    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError(error_message)

    cleaned = strip_markdown_json_fence(raw_response)

    try:
        parsed = json.loads(cleaned)
        return model_cls.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        raise ValueError(error_message) from None
