
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.form_understanding_service import understand_form


MAX_ATTACHMENTS = 50


class ProcessedGmailAttachment(BaseModel):
    """Validated attachment information from Gmail Form Processing."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=500)
    filename: str = Field(min_length=1, max_length=500)
    processing_status: Literal["processed", "failed"]
    extracted_document: dict[str, Any] | None = None
    warning: str | None = None


class GmailUnderstandingInput(BaseModel):
    """Validated input from Gmail Form Processing."""

    model_config = ConfigDict(extra="forbid")

    discovery_id: str = Field(min_length=1, max_length=100)
    workflow_status: Literal[
        "ready_for_form_understanding",
        "awaiting_user_review",
        "not_a_form",
        "attachment_processing_failed",
    ]
    processed_attachments: list[ProcessedGmailAttachment] = Field(
        default_factory=list,
        max_length=MAX_ATTACHMENTS,
    )


class GmailUnderstoodForm(BaseModel):
    """Structured understanding result for one Gmail attachment."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str
    filename: str
    understanding_status: Literal["completed", "failed"]
    form_understanding: dict[str, Any] | None = None
    warning: str | None = None


class GmailFormUnderstandingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    discovery_id: str
    source_type: Literal["gmail"] = "gmail"
    understanding_status: Literal[
        "completed",
        "partially_completed",
        "needs_review",
        "not_processed",
    ]
    understood_forms: list[GmailUnderstoodForm] = Field(
        default_factory=list
    )
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    automatic_submission_allowed: Literal[False] = False


def understand_gmail_forms(processing_result: dict) -> dict:
    """
    Send successfully extracted Gmail attachment text to the
    existing Form Understanding Service.

    This service does not:
    - Access Gmail or download attachments.
    - Access the Personal Information Vault.
    - Store user information.
    - Open form links.
    - Submit forms.

    It only processes documents already extracted by the
    authorized Gmail processing workflow.
    """

    data = GmailUnderstandingInput.model_validate(processing_result)

    if not data.discovery_id.strip():
        raise ValueError("A valid discovery ID is required.")

    # Reject duplicate attachment IDs before processing.
    attachment_ids = [
        attachment.attachment_id
        for attachment in data.processed_attachments
    ]

    if len(attachment_ids) != len(set(attachment_ids)):
        raise ValueError("Duplicate processed attachment IDs.")

    # Only fully prepared candidates may enter form understanding.
    if data.workflow_status != "ready_for_form_understanding":
        return GmailFormUnderstandingResult(
            discovery_id=data.discovery_id,
            understanding_status="not_processed",
            warnings=[
                "The Gmail candidate is not ready for form understanding."
            ],
        ).model_dump()

    understood_forms = []
    warnings = []
    skipped_count = 0

    for attachment in data.processed_attachments:

        attachment_id = attachment.attachment_id
        filename = attachment.filename

        # Failed document extraction must never reach the AI service.
        if attachment.processing_status != "processed":
            skipped_count += 1
            warnings.append(
                f"Attachment {filename} was skipped because "
                "document processing was unsuccessful."
            )
            continue

        extracted_document = attachment.extracted_document

        if not isinstance(extracted_document, dict):
            skipped_count += 1
            warnings.append(
                f"Extracted document data is unavailable for {filename}."
            )
            continue

        extracted_text = extracted_document.get("text")

        if (
            not isinstance(extracted_text, str)
            or not extracted_text.strip()
        ):
            skipped_count += 1
            warnings.append(
                f"No readable text was extracted from {filename}."
            )
            continue

        try:
            # Reuse the existing Form Understanding Service.
            # Do not create a separate Gmail-specific AI prompt.
            form_result = understand_form(
                form_text=extracted_text,
                source_type="gmail",
            )

            if not isinstance(form_result, dict):
                raise ValueError("Invalid form understanding result.")

            understood_forms.append(
                GmailUnderstoodForm(
                    attachment_id=attachment_id,
                    filename=filename,
                    understanding_status="completed",
                    form_understanding=form_result,
                )
            )

        except Exception:
            # Do not expose internal exceptions or extracted document text.
            understood_forms.append(
                GmailUnderstoodForm(
                    attachment_id=attachment_id,
                    filename=filename,
                    understanding_status="failed",
                    warning=(
                        "Form understanding could not be completed safely."
                    ),
                )
            )

            warnings.append(
                f"Form understanding failed for {filename}."
            )

    completed_count = sum(
        item.understanding_status == "completed"
        for item in understood_forms
    )

    failed_count = sum(
        item.understanding_status == "failed"
        for item in understood_forms
    )

    if completed_count and (failed_count or skipped_count):
        status = "partially_completed"

    elif completed_count:
        status = "completed"

    else:
        status = "needs_review"

    if not data.processed_attachments:
        warnings.append(
            "No successfully processed attachments were available."
        )

    return GmailFormUnderstandingResult(
        discovery_id=data.discovery_id,
        understanding_status=status,
        understood_forms=understood_forms,
        warnings=warnings,
    ).model_dump()
