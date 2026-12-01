
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


MAX_ATTACHMENTS = 50
MAX_FORM_LINKS = 50

SUPPORTED_FILE_TYPES = {"pdf", "docx", "image"}


class DownloadedAttachment(BaseModel):
    """An attachment already downloaded by an authorized Gmail integration."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str = Field(min_length=1, max_length=500)
    filename: str = Field(min_length=1, max_length=500)
    file_bytes: bytes = Field(min_length=1)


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

    document_processor must be the existing document processing function
    that accepts file_bytes and filename.
    """

    input_data = ProcessingInput.model_validate({
        "discovery": discovery,
        "classification": classification,
        "downloaded_attachments": downloaded_attachments or [],
    })

    discovery_data = input_data.discovery
    classification_data = input_data.classification

    discovery_id = discovery_data.get("discovery_id")
    if not isinstance(discovery_id, str) or not discovery_id.strip():
        raise ValueError("A valid discovery ID is required.")

    if classification_data.get("discovery_id") != discovery_id:
        raise ValueError("Discovery and classification IDs do not match.")

    classification_status = classification_data.get(
        "classification_status"
    )
    form_category = classification_data.get("form_category", "unknown")

    if classification_status not in {
        "likely_form",
        "needs_review",
        "not_form",
    }:
        raise ValueError("Invalid classification status.")

    if form_category not in {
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
    }:
        raise ValueError("Invalid form category.")

    # Ordinary emails do not proceed to document processing.
    if classification_status == "not_form":
        return GmailFormProcessingResult(
            discovery_id=discovery_id,
            workflow_status="not_a_form",
            classification_status=classification_status,
            form_category=form_category,
            warnings=["The candidate was classified as not a form."],
        ).model_dump()

    # Uncertain candidates remain pending user review.
    if classification_status == "needs_review":
        return GmailFormProcessingResult(
            discovery_id=discovery_id,
            workflow_status="awaiting_user_review",
            classification_status=classification_status,
            form_category=form_category,
            form_links=discovery_data.get("form_links", []),
            warnings=[
                "Classification is uncertain. Review this candidate before processing."
            ],
        ).model_dump()

    discovered_attachments = discovery_data.get("attachments", [])
    discovered_links = discovery_data.get("form_links", [])

    if not isinstance(discovered_attachments, list):
        raise ValueError("Invalid discovered attachment list.")

    if not isinstance(discovered_links, list):
        raise ValueError("Invalid discovered form link list.")

    if len(discovered_attachments) > MAX_ATTACHMENTS:
        raise ValueError("Too many discovered attachments.")

    if len(discovered_links) > MAX_FORM_LINKS:
        raise ValueError("Too many discovered form links.")

    downloaded_by_id = {}

    for attachment in input_data.downloaded_attachments:
        if attachment.attachment_id in downloaded_by_id:
            raise ValueError("Duplicate downloaded attachment ID.")

        downloaded_by_id[attachment.attachment_id] = attachment

    processed_attachments = []
    warnings = []

    discovered_ids = set()

    for attachment in discovered_attachments:
        if not isinstance(attachment, dict):
            raise ValueError("Invalid discovered attachment.")

        attachment_id = attachment.get("attachment_id")
        filename = attachment.get("filename")
        file_type = attachment.get("file_type")

        if not isinstance(attachment_id, str) or not attachment_id.strip():
            raise ValueError("Invalid discovered attachment ID.")

        if attachment_id in discovered_ids:
            raise ValueError("Duplicate discovered attachment ID.")

        discovered_ids.add(attachment_id)

        if file_type not in SUPPORTED_FILE_TYPES:
            warnings.append(
                f"Unsupported attachment type for {filename or 'attachment'}."
            )
            continue

        downloaded = downloaded_by_id.get(attachment_id)

        # A discovered attachment is not automatically downloaded.
        if downloaded is None:
            warnings.append(
                f"Attachment {filename or attachment_id} has not been downloaded."
            )
            continue

        # Confirm the downloaded filename matches the discovery metadata.
        if downloaded.filename != filename:
            warnings.append(
                f"Attachment metadata mismatch for {attachment_id}."
            )
            continue

        if document_processor is None:
            warnings.append(
                "Document processor was not provided; attachment processing was skipped."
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
            # Do not expose internal exception messages or document contents.
            processed_attachments.append(
                ProcessedAttachment(
                    attachment_id=attachment_id,
                    filename=downloaded.filename,
                    processing_status="failed",
                    warning="The attachment could not be processed safely.",
                )
            )

            warnings.append(
                f"Document processing failed for {downloaded.filename}."
            )

    failed_count = sum(
        item.processing_status == "failed"
        for item in processed_attachments
    )

    if failed_count:
        workflow_status = "attachment_processing_failed"
    else:
        workflow_status = "ready_for_form_understanding"

    if not processed_attachments and not discovered_links:
        warnings.append(
            "No attachment was processed and no form link is available."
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
