
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


MAX_ATTACHMENTS = 50
MAX_FORM_LINKS = 50
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

SUPPORTED_FILE_TYPES = {"pdf", "docx", "image"}

ALLOWED_CLASSIFICATION_STATUSES = {
    "likely_form",
    "needs_review",
    "not_form",
}

ALLOWED_FORM_CATEGORIES = {
    "application",
    "registration",
    "admission",
    "job_application",
    "scholarship",
    "survey",
    "feedback",
    "claim",
    "request",
    "other",
    "unknown",
}


class DownloadedAttachment(BaseModel):
    """An attachment downloaded by an authorized Gmail integration."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=500)
    filename: str = Field(min_length=1, max_length=500)
    file_bytes: bytes = Field(
        min_length=1,
        max_length=MAX_ATTACHMENT_BYTES,
    )


class ProcessingInput(BaseModel):
    """Validated input for the Gmail processing workflow."""

    model_config = ConfigDict(extra="forbid")

    discovery: dict[str, Any]
    classification: dict[str, Any]
    downloaded_attachments: list[DownloadedAttachment] = Field(
        default_factory=list,
        max_length=MAX_ATTACHMENTS,
    )


class ProcessedAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attachment_id: str
    filename: str
    processing_status: Literal["processed", "failed"]
    extracted_document: dict[str, Any] | None = None
    warning: str | None = None


class GmailFormProcessingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    discovery_id: str
    workflow_status: Literal[
        "ready_for_form_understanding",
        "awaiting_user_review",
        "not_a_form",
        "attachment_processing_failed",
    ]
    classification_status: str
    form_category: str
    processed_attachments: list[ProcessedAttachment] = Field(
        default_factory=list
    )
    form_links: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    automatic_submission_allowed: Literal[False] = False


def _validate_discovery(discovery: dict[str, Any]) -> tuple[str, list, list]:
    """Validate discovery identity, attachments and form links."""

    discovery_id = discovery.get("discovery_id")

    if not isinstance(discovery_id, str) or not discovery_id.strip():
        raise ValueError("A valid discovery ID is required.")

    attachments = discovery.get("attachments", [])
    form_links = discovery.get("form_links", [])

    if not isinstance(attachments, list):
        raise ValueError("Invalid discovered attachment list.")

    if not isinstance(form_links, list):
        raise ValueError("Invalid discovered form link list.")

    if len(attachments) > MAX_ATTACHMENTS:
        raise ValueError("Too many discovered attachments.")

    if len(form_links) > MAX_FORM_LINKS:
        raise ValueError("Too many discovered form links.")

    for link in form_links:
        if (
            not isinstance(link, str)
            or not link.strip()
            or len(link) > 2000
            or not link.startswith(("https://", "http://"))
        ):
            raise ValueError("Invalid discovered form link.")

    discovered_ids = set()

    for attachment in attachments:
        if not isinstance(attachment, dict):
            raise ValueError("Invalid discovered attachment.")

        attachment_id = attachment.get("attachment_id")
        filename = attachment.get("filename")
        file_type = attachment.get("file_type")

        if (
            not isinstance(attachment_id, str)
            or not attachment_id.strip()
            or len(attachment_id) > 500
        ):
            raise ValueError("Invalid discovered attachment ID.")

        if attachment_id in discovered_ids:
            raise ValueError("Duplicate discovered attachment ID.")

        discovered_ids.add(attachment_id)

        if (
            not isinstance(filename, str)
            or not filename.strip()
            or len(filename) > 500
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("Invalid discovered attachment filename.")

        if not isinstance(file_type, str):
            raise ValueError("Invalid discovered attachment type.")

    return discovery_id, attachments, form_links


def _validate_classification(
    classification: dict[str, Any],
    discovery_id: str,
) -> tuple[str, str]:
    """Validate classification and ensure it belongs to this discovery."""

    if classification.get("discovery_id") != discovery_id:
        raise ValueError("Discovery and classification IDs do not match.")

    status = classification.get("classification_status")
    category = classification.get("form_category")

    if status not in ALLOWED_CLASSIFICATION_STATUSES:
        raise ValueError("Invalid classification status.")

    if category not in ALLOWED_FORM_CATEGORIES:
        raise ValueError("Invalid form category.")

    return status, category


def process_gmail_form_candidate(
    discovery: dict,
    classification: dict,
    downloaded_attachments: list[dict] | None = None,
    document_processor: Callable[[bytes, str], dict] | None = None,
) -> dict:
    """
    Coordinate Gmail discovery, classification and document processing.

    Gmail access and attachment downloads happen outside this service.

    The caller must supply attachments obtained through an authorized
    Gmail integration.

    document_processor must accept file_bytes and filename and return
    the existing document-processing result.

    This service never opens form links or submits forms.
    """

    input_data = ProcessingInput.model_validate({
        "discovery": discovery,
        "classification": classification,
        "downloaded_attachments": downloaded_attachments or [],
    })

    discovery_data = input_data.discovery
    classification_data = input_data.classification

    discovery_id, discovered_attachments, discovered_links = (
        _validate_discovery(discovery_data)
    )

    classification_status, form_category = _validate_classification(
        classification_data,
        discovery_id,
    )

    # Index discovered attachments by their authorized discovery IDs.
    discovered_by_id = {
        attachment["attachment_id"]: attachment
        for attachment in discovered_attachments
    }

    downloaded_by_id = {}

    for attachment in input_data.downloaded_attachments:
        attachment_id = attachment.attachment_id

        if attachment_id in downloaded_by_id:
            raise ValueError("Duplicate downloaded attachment ID.")

        # Do not accept arbitrary files that were not part of this discovery.
        if attachment_id not in discovered_by_id:
            raise ValueError(
                "Downloaded attachment does not belong to this discovery."
            )

        downloaded_by_id[attachment_id] = attachment

    # Ordinary emails must never reach document processing.
    if classification_status == "not_form":
        return GmailFormProcessingResult(
            discovery_id=discovery_id,
            workflow_status="not_a_form",
            classification_status=classification_status,
            form_category=form_category,
            warnings=["The candidate was classified as not a form."],
        ).model_dump()

    # Uncertain candidates wait for the user.
    if classification_status == "needs_review":
        return GmailFormProcessingResult(
            discovery_id=discovery_id,
            workflow_status="awaiting_user_review",
            classification_status=classification_status,
            form_category=form_category,
            form_links=discovered_links,
            warnings=[
                "Classification is uncertain. Review this candidate before processing."
            ],
        ).model_dump()

    processed_attachments = []
    warnings = []

    for attachment in discovered_attachments:
        attachment_id = attachment["attachment_id"]
        filename = attachment["filename"]
        file_type = attachment["file_type"]

        if file_type not in SUPPORTED_FILE_TYPES:
            warnings.append(
                f"Unsupported attachment type for {filename}."
            )
            continue

        downloaded = downloaded_by_id.get(attachment_id)

        if downloaded is None:
            warnings.append(
                f"Attachment {filename} has not been downloaded."
            )
            continue

        if downloaded.filename != filename:
            warnings.append(
                f"Attachment metadata mismatch for {attachment_id}."
            )
            continue

        if document_processor is None:
            warnings.append(
                "Document processor was not provided; "
                "attachment processing was skipped."
            )
            continue

        try:
            document_result = document_processor(
                downloaded.file_bytes,
                downloaded.filename,
            )

            if not isinstance(document_result, dict):
                raise ValueError("Invalid document processing result.")

            processed_attachments.append(
                ProcessedAttachment(
                    attachment_id=attachment_id,
                    filename=downloaded.filename,
                    processing_status="processed",
                    extracted_document=document_result,
                )
            )

        except Exception:
            # Never expose internal exception details or stack traces.
            processed_attachments.append(
                ProcessedAttachment(
                    attachment_id=attachment_id,
                    filename=downloaded.filename,
                    processing_status="failed",
                    warning="The attachment could not be processed safely.",
                )
            )

            warnings.append(
                f"Document processing failed for {filename}."
            )

    successful_count = sum(
        item.processing_status == "processed"
        for item in processed_attachments
    )

    failed_count = sum(
        item.processing_status == "failed"
        for item in processed_attachments
    )

    if failed_count:
        workflow_status = "attachment_processing_failed"

    elif successful_count:
        workflow_status = "ready_for_form_understanding"

    else:
        # No attachment is ready. Links require a separate authorized
        # browser-processing workflow, so they are not marked as ready.
        workflow_status = "awaiting_user_review"

    if not processed_attachments and not discovered_links:
        warnings.append(
            "No attachment was processed and no form link is available."
        )

    if discovered_links:
        warnings.append(
            "Form links have been identified but have not been opened or processed."
        )

    return GmailFormProcessingResult(
        discovery_id=discovery_id,
        workflow_status=workflow_status,
        classification_status=classification_status,
        form_category=form_category,
        processed_attachments=processed_attachments,
        form_links=discovered_links,
        warnings=warnings,
    ).model_dump()
