
import hashlib
import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------
# 1. SUPPORTED FILE TYPES
# ---------------------------------------------------------

SUPPORTED_ATTACHMENTS = {
    ".pdf",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".bmp",
    ".webp",
}

SUPPORTED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
    "image/webp",
}


# ---------------------------------------------------------
# 2. FORM DETECTION KEYWORDS
# ---------------------------------------------------------

FORM_KEYWORDS = [
    "application form",
    "registration form",
    "admission form",
    "enrollment form",
    "enrolment form",
    "job application",
    "scholarship form",
    "feedback form",
    "survey form",
    "claim form",
    "request form",
    "application submission",
    "fill out the form",
    "fill in the form",
    "complete the form",
    "submit the form",
    "form attached",
    "attached form",
    "form submission",
    "online application",
]

KNOWN_FORM_DOMAINS = {
    "forms.gle",
    "docs.google.com",
    "forms.office.com",
    "form.jotform.com",
    "typeform.com",
}


# ---------------------------------------------------------
# 3. INPUT MODELS
# ---------------------------------------------------------

class GmailAttachmentInput(BaseModel):
    """
    Normalized attachment information received from
    the Gmail integration layer.
    """

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=500)
    filename: str = Field(min_length=1, max_length=500)
    mime_type: str = Field(max_length=200)
    size: int = Field(default=0, ge=0)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Attachment filename cannot be blank.")

        return value


class GmailMessageInput(BaseModel):
    """
    Minimal email information needed for form discovery.

    This model must receive data from an already authorized
    Gmail integration. It does not connect to Gmail itself.
    """

    model_config = ConfigDict(extra="forbid")

    message_id: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, max_length=500)

    subject: str = Field(default="", max_length=1000)
    sender: str = Field(default="", max_length=500)
    received_at: int = Field(ge=0)

    snippet: str = Field(default="", max_length=5000)
    body_text: str = Field(default="", max_length=30000)

    attachments: list[GmailAttachmentInput] = Field(
        default_factory=list,
        max_length=50,
    )

    @field_validator("message_id")
    @classmethod
    def validate_message_id(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Message ID cannot be blank.")

        return value


# ---------------------------------------------------------
# 4. OUTPUT MODELS
# ---------------------------------------------------------

class DiscoveredAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attachment_id: str
    filename: str
    mime_type: str
    file_type: Literal[
        "pdf",
        "docx",
        "image",
    ]


class DiscoveredForm(BaseModel):
    """
    A potential form discovered in a Gmail message.

    It is a discovery candidate, not yet a confirmed form.
    """

    model_config = ConfigDict(extra="forbid")

    discovery_id: str

    message_id: str
    thread_id: str | None = None

    subject: str
    sender: str
    received_at: int

    # Preserve email context for the classification service.
    snippet: str = ""
    body_text: str = ""

    attachments: list[DiscoveredAttachment] = Field(
        default_factory=list
    )

    form_links: list[str] = Field(default_factory=list)

    detection_reasons: list[str] = Field(
        default_factory=list
    )

    classification_status: Literal[
        "pending_classification"
    ] = "pending_classification"

    requires_user_review: Literal[True] = True
   


# ---------------------------------------------------------
# 5. HELPER FUNCTIONS
# ---------------------------------------------------------

def _get_file_type(filename: str, mime_type: str) -> str | None:
    """
    Identifies supported document and image attachments.
    """

    extension = ""

    if "." in filename:
        extension = "." + filename.rsplit(".", 1)[-1].lower()

    mime_type = mime_type.lower().split(";")[0].strip()

    if extension == ".pdf" or mime_type == "application/pdf":
        return "pdf"

    if (
        extension == ".docx"
        or mime_type ==
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ):
        return "docx"

    if extension in {
        ".png", ".jpg", ".jpeg", ".tiff",
        ".bmp", ".webp",
    } or mime_type in {
        "image/png",
        "image/jpeg",
        "image/tiff",
        "image/bmp",
        "image/webp",
    }:
        return "image"

    return None


def _extract_urls(text: str) -> list[str]:
    """
    Extracts HTTP and HTTPS URLs from email text.
    """

    if not text:
        return []

    urls = re.findall(
        r"https?://[^\s<>\"']+",
        text,
        flags=re.IGNORECASE,
    )

    cleaned_urls = []

    for url in urls:
        url = url.rstrip(".,;:!?)\]}")

        if url not in cleaned_urls:
            cleaned_urls.append(url)

    return cleaned_urls[:50]


def _is_known_form_domain(url: str) -> bool:
    """
    Checks whether a URL belongs to a recognized
    online form platform.
    """

    try:
        hostname = urlparse(url).hostname

        if not hostname:
            return False

        hostname = hostname.lower()

        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in KNOWN_FORM_DOMAINS
        )

    except ValueError:
        return False


def _contains_form_keyword(text: str) -> bool:
    text = text.lower()

    return any(
        keyword in text
        for keyword in FORM_KEYWORDS
    )


def _create_discovery_id(
    message_id: str,
    attachments: list[DiscoveredAttachment],
    form_links: list[str],
) -> str:
    """
    Creates a deterministic identifier for deduplication.

    This identifier is not an authorization token.
    """

    resource_parts = [
        message_id,
        *sorted(
            attachment.attachment_id
            for attachment in attachments
        ),
        *sorted(form_links),
    ]

    raw_value = "|".join(resource_parts)

    return hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# 6. MAIN DISCOVERY FUNCTION
# ---------------------------------------------------------

def discover_forms_from_message(
    message: GmailMessageInput | dict,
) -> dict | None:
    """
    Identifies potential forms in one Gmail message.

    It checks:
    - Email subject
    - Email snippet
    - Relevant email body text
    - Supported attachments
    - Recognized online form links

    It does not:
    - Connect to Gmail
    - Retrieve attachments
    - Send email contents to Groq
    - Read Personal Information Vault data
    - Fill or submit forms
    """

    if isinstance(message, dict):
        message = GmailMessageInput.model_validate(message)

    searchable_text = " ".join([
        message.subject,
        message.snippet,
        message.body_text,
    ]).lower()

    # Detect supported attachments.
    discovered_attachments = []

    for attachment in message.attachments:

        file_type = _get_file_type(
            attachment.filename,
            attachment.mime_type,
        )

        if file_type is None:
            continue

        discovered_attachments.append(
            DiscoveredAttachment(
                attachment_id=attachment.attachment_id,
                filename=attachment.filename,
                mime_type=attachment.mime_type,
                file_type=file_type,
            )
        )

    # Extract and identify form-related links.
    all_urls = _extract_urls(
        message.body_text + " " + message.snippet
    )

    discovered_links = [
        url
        for url in all_urls
        if _is_known_form_domain(url)
    ]

    # Detect form-related language.
    has_form_keywords = _contains_form_keyword(
        searchable_text
    )

    # Build detection reasons.
    detection_reasons = []

    if discovered_attachments:
        detection_reasons.append(
            "Supported document or image attachment found."
        )

    if discovered_links:
        detection_reasons.append(
            "Recognized online form platform link found."
        )

    if has_form_keywords:
        detection_reasons.append(
            "Form-related language detected in email."
        )

    # A supported attachment alone is not sufficient.
    # We require at least one additional form-related signal.
    has_form_attachment = (
        bool(discovered_attachments)
        and has_form_keywords
    )

    has_form_link = bool(discovered_links)

    if not has_form_attachment and not has_form_link:
        return None

    # Generate stable discovery identifier.
    discovery_id = _create_discovery_id(
        message.message_id,
        discovered_attachments,
        discovered_links,
    )

    result = DiscoveredForm(
    discovery_id=discovery_id,
    message_id=message.message_id,
    thread_id=message.thread_id,
    subject=message.subject,
    sender=message.sender,
    received_at=message.received_at,
    snippet=message.snippet,
    body_text=message.body_text,
    attachments=discovered_attachments,
    form_links=discovered_links,
    detection_reasons=detection_reasons,
    )

    return result.model_dump()


# ---------------------------------------------------------
# 7. BATCH DISCOVERY AND DEDUPLICATION
# ---------------------------------------------------------

def discover_forms_from_messages(
    messages: list[GmailMessageInput | dict],
) -> list[dict]:
    """
    Processes a batch of Gmail messages.

    Duplicate discovery identifiers are returned only once.
    """

    if len(messages) > 500:
        raise ValueError(
            "A single discovery batch cannot exceed 500 messages."
        )

    discovered_forms = []
    seen_discovery_ids = set()

    for message in messages:

        result = discover_forms_from_message(message)

        if result is None:
            continue

        discovery_id = result["discovery_id"]

        if discovery_id in seen_discovery_ids:
            continue

        seen_discovery_ids.add(discovery_id)
        discovered_forms.append(result)

    return discovered_forms
