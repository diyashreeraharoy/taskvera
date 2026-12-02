from collections.abc import Callable
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.gmail_form_classification_service import (
    classify_discovered_form,
)
from app.services.gmail_form_discovery_service import (
    GmailMessageInput,
    discover_forms_from_messages,
)
from app.services.gmail_form_processing_service import (
    MAX_ATTACHMENT_BYTES,
    process_gmail_form_candidate,
)
from app.services.gmail_form_understanding_service import (
    understand_gmail_forms,
)


logger = logging.getLogger(__name__)

MAX_PIPELINE_MESSAGES = 500


CandidateWorkflowStatus = Literal[
    "completed",
    "partially_completed",
    "awaiting_user_review",
    "not_a_form",
    "failed",
]

PipelineBatchStatus = Literal[
    "no_forms_found",
    "completed",
    "partially_completed",
    "awaiting_user_review",
    "failed",
]


class PipelineAttachmentStatus(BaseModel):
    """Per-attachment status across download, processing and understanding."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: str
    filename: str
    download_status: Literal[
        "downloaded",
        "failed",
        "not_requested",
        "missing",
    ]
    processing_status: Literal[
        "processed",
        "failed",
        "skipped",
        "not_run",
    ]
    understanding_status: Literal[
        "completed",
        "failed",
        "skipped",
        "not_run",
    ]
    form_understanding: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class GmailCandidatePipelineResult(BaseModel):
    """Orchestrated pipeline result for one discovered Gmail form candidate."""

    model_config = ConfigDict(extra="forbid")

    discovery_id: str
    message_id: str
    thread_id: str | None = None
    subject: str = ""
    workflow_status: CandidateWorkflowStatus
    classification_status: str
    form_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    attachments: list[PipelineAttachmentStatus] = Field(default_factory=list)
    understood_forms: list[dict[str, Any]] = Field(default_factory=list)
    form_links: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    automatic_submission_allowed: Literal[False] = False


class GmailFormPipelineResult(BaseModel):
    """Batch orchestration result for Gmail form discovery and understanding."""

    model_config = ConfigDict(extra="forbid")

    pipeline_status: PipelineBatchStatus
    total_messages_scanned: int = Field(ge=0)
    discovered_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    partially_completed_count: int = Field(ge=0)
    awaiting_review_count: int = Field(ge=0)
    not_a_form_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    candidates: list[GmailCandidatePipelineResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    automatic_submission_allowed: Literal[False] = False


def _validate_discovery_payload(discovery: dict[str, Any]) -> dict[str, Any]:
    """Validate basic discovery structure before orchestrating downstream stages."""

    if not isinstance(discovery, dict):
        raise ValueError("Discovery payload must be a dictionary.")

    discovery_id = discovery.get("discovery_id")
    if not isinstance(discovery_id, str) or not discovery_id.strip():
        raise ValueError("A valid discovery_id is required.")

    attachments = discovery.get("attachments", [])
    if not isinstance(attachments, list):
        raise ValueError("Discovery attachments must be a list.")

    for att in attachments:
        if not isinstance(att, dict):
            raise ValueError("Invalid discovered attachment.")
        att_id = att.get("attachment_id")
        filename = att.get("filename")
        if not isinstance(att_id, str) or not att_id.strip():
            raise ValueError("Invalid discovered attachment ID.")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Invalid discovered attachment filename.")

    form_links = discovery.get("form_links", [])
    if not isinstance(form_links, list):
        raise ValueError("Discovery form_links must be a list.")

    return discovery


def _collect_downloaded_attachments(
    discovery: dict[str, Any],
    attachment_fetcher: Callable[[str, str], bytes] | None,
    downloaded_attachments: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """
    Gather attachment bytes independently per attachment.

    Returns:
        (valid_downloaded_list, download_status_by_id, download_warning_by_id)
    """

    attachments = discovery.get("attachments", [])
    message_id = discovery.get("message_id") or ""

    provided_by_id: dict[str, dict[str, Any]] = {}
    for item in downloaded_attachments or []:
        if not isinstance(item, dict):
            raise ValueError("Downloaded attachment entry must be a dictionary.")
        att_id = item.get("attachment_id")
        if not isinstance(att_id, str) or not att_id.strip():
            raise ValueError("Downloaded attachment must include attachment_id.")
        if att_id in provided_by_id:
            raise ValueError("Duplicate downloaded attachment ID.")
        provided_by_id[att_id] = item

    discovered_ids = {
        att.get("attachment_id")
        for att in attachments
        if isinstance(att, dict)
    }
    for att_id in provided_by_id:
        if att_id not in discovered_ids:
            raise ValueError(
                "Downloaded attachment does not belong to this discovery."
            )

    valid_downloaded: list[dict[str, Any]] = []
    download_status_by_id: dict[str, str] = {}
    download_warning_by_id: dict[str, str] = {}

    for att in attachments:
        att_id = att.get("attachment_id", "")
        filename = att.get("filename", "")

        if att_id in provided_by_id:
            entry = provided_by_id[att_id]
            file_bytes = entry.get("file_bytes")
            if (
                not isinstance(file_bytes, bytes)
                or not file_bytes
                or len(file_bytes) > MAX_ATTACHMENT_BYTES
            ):
                download_status_by_id[att_id] = "failed"
                download_warning_by_id[att_id] = (
                    f"Downloaded attachment {filename} is empty or exceeds size limits."
                )
                continue

            download_status_by_id[att_id] = "downloaded"
            valid_downloaded.append({
                "attachment_id": att_id,
                "filename": entry.get("filename", filename),
                "file_bytes": file_bytes,
            })
            continue

        if attachment_fetcher is None:
            download_status_by_id[att_id] = "missing"
            continue

        if not isinstance(message_id, str) or not message_id.strip():
            download_status_by_id[att_id] = "failed"
            download_warning_by_id[att_id] = (
                f"Cannot download {filename} without a valid message ID."
            )
            continue

        try:
            fetched_bytes = attachment_fetcher(message_id, att_id)
            if (
                not isinstance(fetched_bytes, bytes)
                or not fetched_bytes
                or len(fetched_bytes) > MAX_ATTACHMENT_BYTES
            ):
                raise ValueError("Invalid attachment bytes.")

            download_status_by_id[att_id] = "downloaded"
            valid_downloaded.append({
                "attachment_id": att_id,
                "filename": filename,
                "file_bytes": fetched_bytes,
            })
        except Exception as exc:
            logger.warning(
                "Attachment fetch failed for %s: %s",
                att_id,
                type(exc).__name__,
            )
            download_status_by_id[att_id] = "failed"
            download_warning_by_id[att_id] = (
                f"Attachment {filename} could not be downloaded safely."
            )

    return valid_downloaded, download_status_by_id, download_warning_by_id


def _build_initial_attachment_statuses(
    discovery: dict[str, Any],
    download_status: Literal["not_requested", "missing"] = "not_requested",
) -> list[PipelineAttachmentStatus]:
    """Create initial attachment status records when processing is skipped."""

    return [
        PipelineAttachmentStatus(
            attachment_id=att["attachment_id"],
            filename=att["filename"],
            download_status=download_status,
            processing_status="not_run",
            understanding_status="not_run",
        )
        for att in discovery.get("attachments", [])
    ]


def process_discovered_gmail_form(
    discovery: dict[str, Any],
    *,
    attachment_fetcher: Callable[[str, str], bytes] | None = None,
    downloaded_attachments: list[dict[str, Any]] | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
    classifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    form_understander: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Coordinate classification, attachment retrieval, document extraction,
    and form understanding for a single discovered Gmail form candidate.

    One attachment failure does not prevent other valid attachments in the
    same email from proceeding to form understanding.

    This service never:
    - Connects to Gmail without an injected authorized fetcher.
    - Opens or fetches external form links.
    - Accesses the Personal Information Vault.
    - Submits forms.
    """

    validated_discovery = _validate_discovery_payload(discovery)
    discovery_id = validated_discovery["discovery_id"]
    message_id = str(validated_discovery.get("message_id") or "")
    thread_id = validated_discovery.get("thread_id")
    subject = str(validated_discovery.get("subject") or "")
    form_links = list(validated_discovery.get("form_links", []))

    classify_fn = classifier or classify_discovered_form
    understand_fn = form_understander or understand_gmail_forms

    # Step 1: Classification
    try:
        classification = classify_fn(validated_discovery)
        if not isinstance(classification, dict):
            raise ValueError("Invalid classification response.")
    except ValueError:
        raise
    except Exception as exc:
        logger.warning(
            "Classification failed for discovery %s: %s",
            discovery_id,
            type(exc).__name__,
        )
        return GmailCandidatePipelineResult(
            discovery_id=discovery_id,
            message_id=message_id,
            thread_id=thread_id,
            subject=subject,
            workflow_status="failed",
            classification_status="needs_review",
            form_category="unknown",
            confidence=0.0,
            attachments=_build_initial_attachment_statuses(validated_discovery),
            form_links=form_links,
            warnings=["Form classification could not be completed safely."],
        ).model_dump()

    classification_status = str(
        classification.get("classification_status", "needs_review")
    )
    form_category = str(classification.get("form_category", "unknown"))
    confidence = float(classification.get("confidence", 0.0) or 0.0)

    # Stop early for non-forms and uncertain candidates before downloading attachments.
    if classification_status == "not_form":
        return GmailCandidatePipelineResult(
            discovery_id=discovery_id,
            message_id=message_id,
            thread_id=thread_id,
            subject=subject,
            workflow_status="not_a_form",
            classification_status=classification_status,
            form_category=form_category,
            confidence=confidence,
            attachments=_build_initial_attachment_statuses(validated_discovery),
            form_links=[],
            warnings=["The candidate was classified as not a form."],
        ).model_dump()

    if classification_status == "needs_review":
        return GmailCandidatePipelineResult(
            discovery_id=discovery_id,
            message_id=message_id,
            thread_id=thread_id,
            subject=subject,
            workflow_status="awaiting_user_review",
            classification_status=classification_status,
            form_category=form_category,
            confidence=confidence,
            attachments=_build_initial_attachment_statuses(validated_discovery),
            form_links=form_links,
            warnings=[
                "Classification is uncertain. Review this candidate before processing."
            ],
        ).model_dump()

    # Step 2: Independent per-attachment download
    valid_downloaded, download_status_by_id, download_warning_by_id = (
        _collect_downloaded_attachments(
            validated_discovery,
            attachment_fetcher=attachment_fetcher,
            downloaded_attachments=downloaded_attachments,
        )
    )

    # Step 3: Attachment document processing
    if document_processor is not None:
        process_doc_fn = document_processor
    elif valid_downloaded:
        from app.services.document_processing_service import process_document

        process_doc_fn = process_document
    else:
        process_doc_fn = None

    processing_result = process_gmail_form_candidate(
        discovery=validated_discovery,
        classification=classification,
        downloaded_attachments=valid_downloaded,
        document_processor=process_doc_fn,
    )

    warnings: list[str] = []
    for att_warning in download_warning_by_id.values():
        warnings.append(att_warning)

    for w in processing_result.get("warnings", []):
        if w not in warnings:
            warnings.append(w)

    processed_by_id = {
        item["attachment_id"]: item
        for item in processing_result.get("processed_attachments", [])
    }

    # Step 4: Form understanding on all successfully processed attachments
    # Project strictly to GmailUnderstandingInput fields to respect extra="forbid",
    # and force workflow_status="ready_for_form_understanding" whenever at least one
    # attachment succeeded so a single failed attachment never blocks the others.
    successful_processed = [
        item
        for item in processing_result.get("processed_attachments", [])
        if item.get("processing_status") == "processed"
    ]

    understood_by_id: dict[str, dict[str, Any]] = {}
    understood_forms_payload: list[dict[str, Any]] = []

    if successful_processed:
        understanding_input = {
            "discovery_id": discovery_id,
            "workflow_status": "ready_for_form_understanding",
            "processed_attachments": successful_processed,
        }

        try:
            understanding_result = understand_fn(understanding_input)
            if not isinstance(understanding_result, dict):
                raise ValueError("Invalid form understanding output.")

            for w in understanding_result.get("warnings", []):
                if w not in warnings:
                    warnings.append(w)

            for item in understanding_result.get("understood_forms", []):
                att_id = item.get("attachment_id")
                if att_id:
                    understood_by_id[att_id] = item
                if item.get("understanding_status") == "completed":
                    understood_forms_payload.append(item)

        except Exception as exc:
            logger.warning(
                "Form understanding failed for discovery %s: %s",
                discovery_id,
                type(exc).__name__,
            )
            warnings.append(
                "Form understanding could not be completed safely."
            )
            for item in successful_processed:
                att_id = item["attachment_id"]
                understood_by_id[att_id] = {
                    "attachment_id": att_id,
                    "filename": item["filename"],
                    "understanding_status": "failed",
                    "form_understanding": None,
                    "warning": "Form understanding could not be completed safely.",
                }

    # Assemble per-attachment statuses
    attachment_statuses: list[PipelineAttachmentStatus] = []
    for att in validated_discovery.get("attachments", []):
        att_id = att["attachment_id"]
        filename = att["filename"]
        dl_status = download_status_by_id.get(att_id, "missing")
        att_warnings: list[str] = []

        if att_id in download_warning_by_id:
            att_warnings.append(download_warning_by_id[att_id])

        proc_entry = processed_by_id.get(att_id)
        if proc_entry is not None:
            proc_status = proc_entry["processing_status"]
            if proc_entry.get("warning"):
                att_warnings.append(proc_entry["warning"])
        elif dl_status == "failed":
            proc_status = "not_run"
        else:
            proc_status = "skipped"

        und_entry = understood_by_id.get(att_id)
        if und_entry is not None:
            und_status = und_entry["understanding_status"]
            if und_entry.get("warning"):
                att_warnings.append(und_entry["warning"])
            form_understanding_data = und_entry.get("form_understanding")
        elif proc_status == "failed":
            und_status = "not_run"
            form_understanding_data = None
        elif proc_status == "processed":
            und_status = "skipped"
            form_understanding_data = None
        else:
            und_status = "not_run"
            form_understanding_data = None

        attachment_statuses.append(
            PipelineAttachmentStatus(
                attachment_id=att_id,
                filename=filename,
                download_status=dl_status,
                processing_status=proc_status,
                understanding_status=und_status,
                form_understanding=form_understanding_data,
                warnings=att_warnings,
            )
        )

    completed_att = sum(
        item.understanding_status == "completed" for item in attachment_statuses
    )
    failed_att = sum(
        item.download_status == "failed"
        or item.processing_status == "failed"
        or item.understanding_status == "failed"
        for item in attachment_statuses
    )
    skipped_or_missing_att = sum(
        item.download_status == "missing"
        or item.processing_status == "skipped"
        or item.understanding_status == "skipped"
        for item in attachment_statuses
    )

    if not attachment_statuses:
        workflow_status: CandidateWorkflowStatus = "awaiting_user_review"
    elif completed_att > 0 and failed_att == 0 and skipped_or_missing_att == 0:
        workflow_status = "completed"
    elif completed_att > 0:
        workflow_status = "partially_completed"
    elif failed_att > 0:
        workflow_status = "failed"
    else:
        workflow_status = "awaiting_user_review"

    return GmailCandidatePipelineResult(
        discovery_id=discovery_id,
        message_id=message_id,
        thread_id=thread_id,
        subject=subject,
        workflow_status=workflow_status,
        classification_status=classification_status,
        form_category=form_category,
        confidence=confidence,
        attachments=attachment_statuses,
        understood_forms=understood_forms_payload,
        form_links=list(processing_result.get("form_links", form_links)),
        warnings=warnings,
    ).model_dump()


def run_gmail_form_pipeline(
    messages: list[GmailMessageInput | dict[str, Any]] | None = None,
    *,
    message_fetcher: Callable[[], list[GmailMessageInput | dict[str, Any]]] | None = None,
    attachment_fetcher: Callable[[str, str], bytes] | None = None,
    downloaded_attachments_by_message: dict[str, list[dict[str, Any]]] | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
    classifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    form_understander: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    End-to-end orchestration for the Gmail form discovery pipeline.

    Accepts normalized authorized email data directly or via a
    dependency-injected message_fetcher. Never manages OAuth tokens or
    connects to Gmail directly.

    Handles multiple discovered forms and multiple attachments independently
    so one failure does not stop other candidates or attachments.
    """

    if messages is None:
        if message_fetcher is None:
            raise ValueError(
                "Either normalized messages or an authorized message_fetcher is required."
            )
        try:
            messages = message_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized message_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Messages could not be retrieved from the authorized Gmail client."
            ) from None

    if not isinstance(messages, list):
        raise ValueError("Messages must be provided as a list.")

    if len(messages) > MAX_PIPELINE_MESSAGES:
        raise ValueError(
            "A single pipeline batch cannot exceed 500 messages."
        )

    discoveries = discover_forms_from_messages(messages)

    if not discoveries:
        return GmailFormPipelineResult(
            pipeline_status="no_forms_found",
            total_messages_scanned=len(messages),
            discovered_count=0,
            completed_count=0,
            partially_completed_count=0,
            awaiting_review_count=0,
            not_a_form_count=0,
            failed_count=0,
            candidates=[],
            warnings=[],
        ).model_dump()

    attachments_map = downloaded_attachments_by_message or {}
    if not isinstance(attachments_map, dict):
        raise ValueError("downloaded_attachments_by_message must be a dictionary.")

    candidates: list[GmailCandidatePipelineResult] = []
    batch_warnings: list[str] = []

    for discovery in discoveries:
        msg_id = str(discovery.get("message_id") or "")
        disc_id = str(discovery.get("discovery_id") or "")
        msg_downloads = attachments_map.get(msg_id)

        try:
            candidate_dict = process_discovered_gmail_form(
                discovery,
                attachment_fetcher=attachment_fetcher,
                downloaded_attachments=msg_downloads,
                document_processor=document_processor,
                classifier=classifier,
                form_understander=form_understander,
            )
            candidates.append(
                GmailCandidatePipelineResult.model_validate(candidate_dict)
            )
        except Exception as exc:
            logger.warning(
                "Candidate pipeline failed for discovery %s: %s",
                disc_id,
                type(exc).__name__,
            )
            batch_warnings.append(
                f"Processing failed safely for discovered candidate {disc_id}."
            )
            candidates.append(
                GmailCandidatePipelineResult(
                    discovery_id=disc_id,
                    message_id=msg_id,
                    thread_id=discovery.get("thread_id"),
                    subject=str(discovery.get("subject") or ""),
                    workflow_status="failed",
                    classification_status="needs_review",
                    form_category="unknown",
                    confidence=0.0,
                    attachments=_build_initial_attachment_statuses(discovery),
                    form_links=list(discovery.get("form_links", [])),
                    warnings=[
                        "Form pipeline processing could not be completed safely."
                    ],
                )
            )

    completed_count = sum(c.workflow_status == "completed" for c in candidates)
    partially_completed_count = sum(
        c.workflow_status == "partially_completed" for c in candidates
    )
    awaiting_review_count = sum(
        c.workflow_status == "awaiting_user_review" for c in candidates
    )
    not_a_form_count = sum(c.workflow_status == "not_a_form" for c in candidates)
    failed_count = sum(c.workflow_status == "failed" for c in candidates)

    if completed_count == len(candidates):
        pipeline_status: PipelineBatchStatus = "completed"
    elif failed_count == len(candidates):
        pipeline_status = "failed"
    elif completed_count > 0 or partially_completed_count > 0:
        pipeline_status = "partially_completed"
    elif awaiting_review_count > 0:
        pipeline_status = "awaiting_user_review"
    else:
        # All candidates were classified as not_a_form
        pipeline_status = "completed"

    return GmailFormPipelineResult(
        pipeline_status=pipeline_status,
        total_messages_scanned=len(messages),
        discovered_count=len(candidates),
        completed_count=completed_count,
        partially_completed_count=partially_completed_count,
        awaiting_review_count=awaiting_review_count,
        not_a_form_count=not_a_form_count,
        failed_count=failed_count,
        candidates=candidates,
        warnings=batch_warnings,
    ).model_dump()
