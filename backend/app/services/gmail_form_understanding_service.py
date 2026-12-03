
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.form_understanding_service import understand_form


class GmailUnderstandingInput(BaseModel):
    """Validated input from Gmail Form Processing."""

    model_config = ConfigDict(extra="forbid")

    discovery_id: str = Field(min_length=1, max_length=100)
    workflow_status: str
    processed_attachments: list[dict[str, Any]] = Field(default_factory=list)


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
    understood_forms: list[GmailUnderstoodForm] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    automatic_submission_allowed: Literal[False] = False


def understand_gmail_forms(processing_result: dict) -> dict:
    """
    Send successfully extracted Gmail attachment text to the
    existing Form Understanding Service.

    This service does not access Gmail, download attachments,
    access the Personal Information Vault or submit forms.
    """

    data = GmailUnderstandingInput.model_validate(processing_result)

    if not data.discovery_id.strip():
        raise ValueError("A valid discovery ID is required.")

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

    for attachment in data.processed_attachments:

        if not isinstance(attachment, dict):
            raise ValueError("Invalid processed attachment information.")

        if attachment.get("processing_status") != "processed":
            warnings.append(
                "An attachment was skipped because document processing was not successful."
            )
            continue

        attachment_id = attachment.get("attachment_id")
        filename = attachment.get("filename")
        extracted_document = attachment.get("extracted_document")

        if not isinstance(attachment_id, str) or not attachment_id.strip():
            raise ValueError("Invalid attachment ID.")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Invalid attachment filename.")

        if not isinstance(extracted_document, dict):
            warnings.append(
                f"Extracted document data is unavailable for {filename}."
            )
            continue

        extracted_text = extracted_document.get("text")

        if not isinstance(extracted_text, str) or not extracted_text.strip():
            warnings.append(
                f"No readable text was extracted from {filename}."
            )
            continue

        try:
            # Reuse the existing Form Understanding Service.
            # Gmail is the source; no separate AI prompt is created here.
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
            # Do not expose internal exception messages or document contents.
            understood_forms.append(
                GmailUnderstoodForm(
                    attachment_id=attachment_id,
                    filename=filename,
                    understanding_status="failed",
                    warning="Form understanding could not be completed safely.",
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

    if completed_count and failed_count:
        status = "partially_completed"

    elif completed_count:
        status = "completed"

    else:
        status = "needs_review"

    if not understood_forms and not warnings:
        warnings.append(
            "No successfully processed attachments were available."
        )

    return GmailFormUnderstandingResult(
        discovery_id=data.discovery_id,
        understanding_status=status,
        understood_forms=understood_forms,
        warnings=warnings,
    ).model_dump()
