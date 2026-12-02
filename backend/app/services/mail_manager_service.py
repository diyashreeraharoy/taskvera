from collections.abc import Callable
from datetime import datetime
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.gmail_form_discovery_service import discover_forms_from_message
from app.services.gmail_form_pipeline_service import process_discovered_gmail_form
from app.services.mail_action_service import (
    extract_email_actions,
    prepare_email_actions_for_review,
)
from app.services.mail_reply_service import ReplyTone, draft_email_reply
from app.services.mail_schemas import MailMessageInput, validate_mail_input
from app.services.mail_triage_service import (
    classify_email,
    detect_important_email,
    summarize_email,
    understand_email_intent,
)


logger = logging.getLogger(__name__)

MAX_MAIL_BATCH_SIZE = 200


class MailReviewPackage(BaseModel):
    """
    Unified Mail Manager output for a single normalized email, ready for
    user review. Never executes external actions automatically.
    """

    model_config = ConfigDict(extra="forbid")

    message_id: str
    thread_id: str | None = None
    subject: str = ""
    sender: str = ""
    processing_status: Literal[
        "completed",
        "partially_completed",
        "skipped_spam",
        "failed",
    ]
    classification: dict[str, Any] | None = None
    importance: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    intent: dict[str, Any] | None = None
    action_extraction: dict[str, Any] | None = None
    action_review: dict[str, Any] | None = None
    reply_draft: dict[str, Any] | None = None
    discovered_form: dict[str, Any] | None = None
    form_pipeline_result: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    send_allowed: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    payment_execution_allowed: Literal[False] = False
    automatic_form_submission_allowed: Literal[False] = False


class MailBatchResult(BaseModel):
    """Batch Mail Manager processing summary across authorized emails."""

    model_config = ConfigDict(extra="forbid")

    batch_status: Literal[
        "empty",
        "completed",
        "partially_completed",
        "failed",
    ]
    total_emails: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    partially_completed_count: int = Field(ge=0)
    skipped_spam_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    results: list[MailReviewPackage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    send_allowed: Literal[False] = False
    auto_execute_allowed: Literal[False] = False


def _to_gmail_discovery_message(email: MailMessageInput) -> dict[str, Any]:
    """Project MailMessageInput into the exact GmailMessageInput contract."""

    return {
        "message_id": email.message_id,
        "thread_id": email.thread_id,
        "subject": email.subject,
        "sender": email.sender,
        "received_at": email.received_at,
        "snippet": email.snippet,
        "body_text": email.body_text,
        "attachments": [
            {
                "attachment_id": att.attachment_id,
                "filename": att.filename,
                "mime_type": att.mime_type,
                "size": att.size,
            }
            for att in email.attachments
        ],
    }


def process_email_for_review(
    email: MailMessageInput | dict[str, Any],
    *,
    current_datetime: datetime | None = None,
    include_reply_draft: bool = False,
    reply_instructions: str | None = None,
    reply_tone: ReplyTone = "professional",
    run_form_discovery: bool = True,
    run_form_pipeline: bool = False,
    attachment_fetcher: Callable[[str, str], bytes] | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Process one normalized, authorized email through TaskVera's Mail Manager
    AI pipeline and connect form-related emails to the Smart Form Filler
    discovery/pipeline services.

    Each step fails safely without leaking sensitive exceptions, and no external
    action (send, payment, form submission) is ever executed automatically.
    """

    validated = validate_mail_input(email)
    warnings: list[str] = []
    step_failures = 0

    classification: dict[str, Any] | None = None
    importance: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    intent: dict[str, Any] | None = None
    action_extraction: dict[str, Any] | None = None
    action_review: dict[str, Any] | None = None
    reply_draft: dict[str, Any] | None = None
    discovered_form: dict[str, Any] | None = None
    form_pipeline_result: dict[str, Any] | None = None

    # 1. Classification
    try:
        classification = classify_email(validated)
    except Exception as exc:
        logger.warning(
            "Mail classification failed for %s: %s",
            validated.message_id,
            type(exc).__name__,
        )
        step_failures += 1
        warnings.append("Email classification could not be completed safely.")

    # Skip heavy downstream AI calls for clear spam/irrelevant messages.
    if classification and classification.get("is_spam_or_irrelevant"):
        return MailReviewPackage(
            message_id=validated.message_id,
            thread_id=validated.thread_id,
            subject=validated.subject,
            sender=validated.sender,
            processing_status="skipped_spam",
            classification=classification,
            warnings=[
                "Message classified as spam or irrelevant; further AI processing was skipped."
            ],
        ).model_dump()

    # 2. Importance detection
    try:
        importance = detect_important_email(validated)
    except Exception as exc:
        logger.warning(
            "Importance detection failed for %s: %s",
            validated.message_id,
            type(exc).__name__,
        )
        step_failures += 1
        warnings.append("Importance detection could not be completed safely.")

    # 3. Summarisation
    try:
        summary = summarize_email(validated)
    except Exception as exc:
        logger.warning(
            "Summarisation failed for %s: %s",
            validated.message_id,
            type(exc).__name__,
        )
        step_failures += 1
        warnings.append("Email summary could not be generated safely.")

    # 4. Intent understanding
    try:
        intent = understand_email_intent(validated)
    except Exception as exc:
        logger.warning(
            "Intent understanding failed for %s: %s",
            validated.message_id,
            type(exc).__name__,
        )
        step_failures += 1
        warnings.append("Email intent analysis could not be completed safely.")

    # 5. Action-item and deadline extraction + safe review preparation
    try:
        action_extraction = extract_email_actions(
            validated,
            current_datetime=current_datetime,
        )
        action_review = prepare_email_actions_for_review(
            validated,
            action_extraction,
        )
    except Exception as exc:
        logger.warning(
            "Action extraction failed for %s: %s",
            validated.message_id,
            type(exc).__name__,
        )
        step_failures += 1
        warnings.append("Action-item extraction could not be completed safely.")

    # 6. Connect to Smart Form Filler discovery/pipeline when applicable
    is_form_candidate = bool(
        (classification and classification.get("contains_form_indicator"))
        or (classification and classification.get("category") == "forms_applications")
        or (intent and intent.get("form_mentioned"))
        or (intent and intent.get("primary_intent") == "request_form_completion")
    )

    if run_form_discovery and (is_form_candidate or validated.attachments):
        try:
            discovered_form = discover_forms_from_message(
                _to_gmail_discovery_message(validated)
            )
            if discovered_form is not None and run_form_pipeline:
                form_pipeline_result = process_discovered_gmail_form(
                    discovered_form,
                    attachment_fetcher=attachment_fetcher,
                    document_processor=document_processor,
                )
        except Exception as exc:
            logger.warning(
                "Form discovery bridge failed for %s: %s",
                validated.message_id,
                type(exc).__name__,
            )
            step_failures += 1
            warnings.append(
                "Form discovery integration could not be completed safely."
            )

    # 7. Optional reply draft preparation (never sent automatically)
    should_draft = include_reply_draft and (
        intent is None or intent.get("expects_reply", True)
    )
    if should_draft:
        try:
            reply_draft = draft_email_reply(
                validated,
                user_instructions=reply_instructions,
                tone=reply_tone,
                intent_summary=(
                    intent.get("explanation") if intent else None
                ),
            )
        except Exception as exc:
            logger.warning(
                "Reply drafting failed for %s: %s",
                validated.message_id,
                type(exc).__name__,
            )
            step_failures += 1
            warnings.append("Reply draft could not be prepared safely.")

    completed_core = any(
        item is not None
        for item in (classification, importance, summary, intent, action_extraction)
    )

    if not completed_core:
        status: Literal[
            "completed",
            "partially_completed",
            "skipped_spam",
            "failed",
        ] = "failed"
    elif step_failures > 0:
        status = "partially_completed"
    else:
        status = "completed"

    return MailReviewPackage(
        message_id=validated.message_id,
        thread_id=validated.thread_id,
        subject=validated.subject,
        sender=validated.sender,
        processing_status=status,
        classification=classification,
        importance=importance,
        summary=summary,
        intent=intent,
        action_extraction=action_extraction,
        action_review=action_review,
        reply_draft=reply_draft,
        discovered_form=discovered_form,
        form_pipeline_result=form_pipeline_result,
        warnings=warnings,
    ).model_dump()


def process_mailbox_batch(
    messages: list[MailMessageInput | dict[str, Any]] | None = None,
    *,
    email_fetcher: Callable[[], list[MailMessageInput | dict[str, Any]]] | None = None,
    current_datetime: datetime | None = None,
    include_reply_draft: bool = False,
    run_form_discovery: bool = True,
    run_form_pipeline: bool = False,
    attachment_fetcher: Callable[[str, str], bytes] | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Process a batch of normalized, authorized emails individually.

    Never sends the entire inbox to Groq in a single request and isolates
    failures per email so one failure does not stop the remaining emails.
    """

    if messages is None:
        if email_fetcher is None:
            raise ValueError(
                "Either normalized messages or an authorized email_fetcher is required."
            )
        try:
            messages = email_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized email_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Emails could not be retrieved from the authorized Gmail client."
            ) from None

    if not isinstance(messages, list):
        raise ValueError("messages must be a list.")

    if len(messages) > MAX_MAIL_BATCH_SIZE:
        raise ValueError(
            f"A single mail batch cannot exceed {MAX_MAIL_BATCH_SIZE} messages."
        )

    if not messages:
        return MailBatchResult(
            batch_status="empty",
            total_emails=0,
            completed_count=0,
            partially_completed_count=0,
            skipped_spam_count=0,
            failed_count=0,
            results=[],
        ).model_dump()

    results: list[MailReviewPackage] = []
    batch_warnings: list[str] = []

    for index, raw_message in enumerate(messages):
        fallback_id = (
            str(raw_message.get("message_id") or f"unknown_{index}")
            if isinstance(raw_message, dict)
            else getattr(raw_message, "message_id", f"unknown_{index}")
        )
        try:
            package_dict = process_email_for_review(
                raw_message,
                current_datetime=current_datetime,
                include_reply_draft=include_reply_draft,
                run_form_discovery=run_form_discovery,
                run_form_pipeline=run_form_pipeline,
                attachment_fetcher=attachment_fetcher,
                document_processor=document_processor,
            )
            results.append(MailReviewPackage.model_validate(package_dict))
        except Exception as exc:
            logger.warning(
                "Batch mail processing failed for message %s: %s",
                fallback_id,
                type(exc).__name__,
            )
            batch_warnings.append(
                f"Email {fallback_id} could not be processed safely."
            )
            results.append(
                MailReviewPackage(
                    message_id=fallback_id,
                    processing_status="failed",
                    warnings=["Email processing could not be completed safely."],
                )
            )

    completed_count = sum(r.processing_status == "completed" for r in results)
    partially_completed_count = sum(
        r.processing_status == "partially_completed" for r in results
    )
    skipped_spam_count = sum(r.processing_status == "skipped_spam" for r in results)
    failed_count = sum(r.processing_status == "failed" for r in results)

    if failed_count == len(results):
        batch_status: Literal[
            "empty",
            "completed",
            "partially_completed",
            "failed",
        ] = "failed"
    elif failed_count > 0 or partially_completed_count > 0:
        batch_status = "partially_completed"
    else:
        batch_status = "completed"

    return MailBatchResult(
        batch_status=batch_status,
        total_emails=len(results),
        completed_count=completed_count,
        partially_completed_count=partially_completed_count,
        skipped_spam_count=skipped_spam_count,
        failed_count=failed_count,
        results=results,
        warnings=batch_warnings,
    ).model_dump()
