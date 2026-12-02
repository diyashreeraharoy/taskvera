from collections.abc import Callable
from datetime import datetime
import hashlib
import hmac
import json
import logging
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.services.bill_duplicate_service import detect_duplicate_bills
from app.services.bill_extraction_service import (
    extract_bill_from_document,
    extract_bill_from_email,
    extract_bill_from_text,
)
from app.services.bill_reminder_service import (
    build_bill_reminders,
    prepare_bill_calendar_proposals,
)
from app.services.bill_schemas import (
    BillExtractionResult,
    BillPaymentActionProposal,
    BillReminderPlan,
    DuplicateCheckResult,
    ExistingBillInput,
    ValidatedBillRecord,
)
from app.services.bill_validation_service import (
    _normalize_currency,
    _parse_amount,
    validate_and_normalize_bill,
)
from app.services.calendar_schemas import (
    AvailabilityWindow,
    CalendarEventProposal,
    ExistingCalendarEvent,
    parse_yyyy_mm_dd,
    resolve_timezone,
)
from app.services.mail_schemas import MailMessageInput


logger = logging.getLogger(__name__)


class ScheduleBillsWorkflowResult(BaseModel):
    """Unified Schedule & Bills AI output awaiting explicit user review."""

    model_config = ConfigDict(extra="forbid")

    workflow_status: Literal[
        "ready_for_review",
        "needs_clarification",
        "duplicate_detected",
        "not_a_bill",
    ]
    extraction: BillExtractionResult
    validated_bill: ValidatedBillRecord | None = None
    duplicate_check: DuplicateCheckResult | None = None
    reminder_plan: BillReminderPlan | None = None
    calendar_proposals: list[CalendarEventProposal] = Field(default_factory=list)
    payment_proposal: BillPaymentActionProposal | None = None
    warnings: list[str] = Field(default_factory=list)
    requires_user_approval: Literal[True] = True
    payment_execution_allowed: Literal[False] = False
    calendar_write_allowed: Literal[False] = False
    auto_merge_allowed: Literal[False] = False
    email_send_allowed: Literal[False] = False


def compute_payment_proposal_fingerprint(
    *,
    action_type: Literal["review_and_pay_bill", "review_bill_only"],
    provider: str | None,
    invoice_number: str | None,
    account_reference: str | None,
    total_amount: float | None,
    currency: str | None,
    due_date: str | None,
    timezone: str,
    payment_instructions: str | None,
    payment_link: str | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over a payment action proposal."""

    canonical = {
        "action_type": action_type,
        "provider": (provider or "").strip(),
        "invoice_number": (invoice_number or "").strip(),
        "account_reference": (account_reference or "").strip(),
        "total_amount": f"{total_amount:.2f}" if total_amount is not None else "",
        "currency": (currency or "").strip().upper(),
        "due_date": due_date or "",
        "timezone": timezone.strip(),
        "payment_instructions": (payment_instructions or "").strip(),
        "payment_link": (payment_link or "").strip(),
    }
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_bill_payment_proposal_integrity(
    proposal: BillPaymentActionProposal | dict[str, Any],
    approved_fingerprint: str,
) -> bool:
    """Verify exact integrity of a payment proposal against server-stored approval."""

    if not isinstance(approved_fingerprint, str) or not approved_fingerprint.strip():
        return False

    validated = (
        proposal
        if isinstance(proposal, BillPaymentActionProposal)
        else BillPaymentActionProposal.model_validate(proposal)
    )
    current = compute_payment_proposal_fingerprint(
        action_type=validated.action_type,
        provider=validated.provider,
        invoice_number=validated.invoice_number,
        account_reference=validated.account_reference,
        total_amount=validated.total_amount,
        currency=validated.currency,
        due_date=validated.due_date,
        timezone=validated.timezone,
        payment_instructions=validated.payment_instructions,
        payment_link=validated.payment_link,
    )
    return hmac.compare_digest(current, approved_fingerprint.strip())


def prepare_bill_payment_proposal(
    validated_bill: ValidatedBillRecord | dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare a non-executable payment review proposal for a validated bill.

    TaskVera never executes payments, clicks links, or submits payment forms.
    """

    bill = (
        validated_bill
        if isinstance(validated_bill, ValidatedBillRecord)
        else ValidatedBillRecord.model_validate(validated_bill)
    )

    can_pay = (
        bill.payment_status != "paid"
        and bill.total_amount is not None
        and bill.currency is not None
    )
    action_type: Literal["review_and_pay_bill", "review_bill_only"] = (
        "review_and_pay_bill" if can_pay else "review_bill_only"
    )

    needs_clarification = (
        not bill.is_valid
        or bool(bill.missing_fields)
        or bool(bill.ambiguities)
    )
    review_status: Literal["pending_review", "needs_clarification"] = (
        "needs_clarification" if needs_clarification else "pending_review"
    )

    safety_notice = (
        "Bill is marked paid with supporting evidence; no payment action prepared."
        if bill.payment_status == "paid"
        else "Payment review only. TaskVera never makes payments, clicks payment links, or submits payment forms automatically."
    )

    fp = compute_payment_proposal_fingerprint(
        action_type=action_type,
        provider=bill.provider,
        invoice_number=bill.invoice_number,
        account_reference=bill.account_reference,
        total_amount=bill.total_amount,
        currency=bill.currency,
        due_date=bill.due_date,
        timezone=bill.timezone,
        payment_instructions=bill.payment_instructions,
        payment_link=bill.payment_link,
    )

    return BillPaymentActionProposal(
        proposal_id=str(uuid4()),
        action_type=action_type,
        bill_title=bill.title,
        provider=bill.provider,
        invoice_number=bill.invoice_number,
        account_reference=bill.account_reference,
        total_amount=bill.total_amount,
        currency=bill.currency,
        due_date=bill.due_date,
        timezone=bill.timezone,
        payment_status=bill.payment_status,
        payment_instructions=bill.payment_instructions,
        payment_link=bill.payment_link,
        late_fee_info=bill.late_fee_info,
        bill_fingerprint=bill.bill_fingerprint,
        payment_proposal_fingerprint=fp,
        review_status=review_status,
        safety_notice=safety_notice,
        warnings=list(bill.warnings),
    ).model_dump()


def edit_bill_payment_proposal(
    proposal: BillPaymentActionProposal | dict[str, Any],
    *,
    provider: str | None = None,
    invoice_number: str | None = None,
    account_reference: str | None = None,
    total_amount: float | int | str | None = None,
    currency: str | None = None,
    due_date: str | None = None,
    timezone: str | None = None,
    payment_instructions: str | None = None,
) -> dict[str, Any]:
    """
    Apply explicit user edits to a payment proposal, validate values,
    recompute payment_proposal_fingerprint, and invalidate previous approval.
    """

    validated = (
        proposal
        if isinstance(proposal, BillPaymentActionProposal)
        else BillPaymentActionProposal.model_validate(proposal)
    )

    new_tz = (timezone or validated.timezone).strip()
    resolve_timezone(new_tz)

    val_errors: list[str] = []
    ambiguities: list[str] = []

    if total_amount is not None:
        parsed_amount, _ = _parse_amount(total_amount, "total_amount", val_errors)
        if val_errors:
            raise ValueError(val_errors[0])
        new_amount = parsed_amount
    else:
        new_amount = validated.total_amount

    if currency is not None:
        new_currency = _normalize_currency(currency, val_errors, ambiguities)
        if val_errors:
            raise ValueError(val_errors[0])
    else:
        new_currency = validated.currency

    if due_date is not None:
        new_due_date = parse_yyyy_mm_dd(due_date).isoformat()
    else:
        new_due_date = validated.due_date

    new_provider = validated.provider if provider is None else (provider.strip() or None)
    new_invoice = (
        validated.invoice_number
        if invoice_number is None
        else (invoice_number.strip() or None)
    )
    new_account = (
        validated.account_reference
        if account_reference is None
        else (account_reference.strip() or None)
    )
    new_instructions = (
        validated.payment_instructions
        if payment_instructions is None
        else (payment_instructions.strip() or None)
    )

    new_fp = compute_payment_proposal_fingerprint(
        action_type=validated.action_type,
        provider=new_provider,
        invoice_number=new_invoice,
        account_reference=new_account,
        total_amount=new_amount,
        currency=new_currency,
        due_date=new_due_date,
        timezone=new_tz,
        payment_instructions=new_instructions,
        payment_link=validated.payment_link,
    )

    changed = new_fp != validated.payment_proposal_fingerprint
    review_status = (
        "needs_clarification" if ambiguities else validated.review_status
    )

    updated = BillPaymentActionProposal(
        proposal_id=str(uuid4()) if changed else validated.proposal_id,
        action_type=validated.action_type,
        bill_title=validated.bill_title,
        provider=new_provider,
        invoice_number=new_invoice,
        account_reference=new_account,
        total_amount=new_amount,
        currency=new_currency,
        due_date=new_due_date,
        timezone=new_tz,
        payment_status=validated.payment_status,
        payment_instructions=new_instructions,
        payment_link=validated.payment_link,
        late_fee_info=validated.late_fee_info,
        bill_fingerprint=validated.bill_fingerprint,
        payment_proposal_fingerprint=new_fp,
        review_status=review_status,
        edited_by_user=validated.edited_by_user or changed,
        fresh_approval_required=True if changed else validated.fresh_approval_required,
        safety_notice=validated.safety_notice,
        warnings=list(validated.warnings) + ambiguities,
    )
    return updated.model_dump()


def process_bill_for_review(
    *,
    text: str | None = None,
    email: MailMessageInput | dict[str, Any] | None = None,
    processed_document: dict[str, Any] | None = None,
    file_bytes: bytes | None = None,
    filename: str | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
    attachment_text: str | None = None,
    attachment_filename: str | None = None,
    current_datetime: datetime | None = None,
    user_timezone: str | None = None,
    user_priority: Literal["high", "medium", "low"] | None = None,
    existing_bills: list[ExistingBillInput | dict[str, Any]] | None = None,
    existing_bills_fetcher: Callable[[], list[ExistingBillInput | dict[str, Any]]] | None = None,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None = None,
    existing_events_fetcher: Callable[[], list[ExistingCalendarEvent | dict[str, Any]]] | None = None,
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None = None,
    custom_reminder_dates: list[str] | None = None,
    reminder_offsets_days: list[int] | None = None,
    include_calendar_proposals: bool = True,
    use_ai_recommendations: bool = False,
) -> dict[str, Any]:
    """
    End-to-end Schedule & Bills AI workflow from text, email, or document to a
    validated bill record, duplicate report, reminder plan, optional calendar
    proposals, and payment review proposal.

    Never executes payments, clicks links, writes calendars, or auto-merges bills.
    """

    if user_timezone is not None:
        resolve_timezone(user_timezone)

    if existing_bills is None and existing_bills_fetcher is not None:
        try:
            existing_bills = existing_bills_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized existing_bills_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Existing bills could not be retrieved from the authorized backend."
            ) from None

    if existing_events is None and existing_events_fetcher is not None:
        try:
            existing_events = existing_events_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized existing_events_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Existing calendar events could not be retrieved from the authorized backend."
            ) from None

    if email is not None:
        extraction_dict = extract_bill_from_email(
            email,
            current_datetime=current_datetime,
            user_timezone=user_timezone,
            attachment_text=attachment_text,
            attachment_filename=attachment_filename,
        )
    elif processed_document is not None or (file_bytes is not None and filename):
        extraction_dict = extract_bill_from_document(
            processed_document=processed_document,
            file_bytes=file_bytes,
            filename=filename,
            document_processor=document_processor,
            current_datetime=current_datetime,
            user_timezone=user_timezone,
        )
    elif text is not None:
        extraction_dict = extract_bill_from_text(
            text,
            current_datetime=current_datetime,
            user_timezone=user_timezone,
        )
    else:
        raise ValueError(
            "Provide text, email, processed_document, or file_bytes and filename."
        )

    extraction = BillExtractionResult.model_validate(extraction_dict)

    if not extraction.is_bill_or_invoice:
        return ScheduleBillsWorkflowResult(
            workflow_status="not_a_bill",
            extraction=extraction,
            warnings=list(extraction.warnings),
        ).model_dump()

    validated_dict = validate_and_normalize_bill(
        extraction,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
        user_priority=user_priority,
    )
    validated_bill = ValidatedBillRecord.model_validate(validated_dict)

    dup_dict = detect_duplicate_bills(
        validated_bill,
        list(existing_bills or []),
    )
    duplicate_check = DuplicateCheckResult.model_validate(dup_dict)

    reminder_dict = build_bill_reminders(
        validated_bill,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
        custom_reminder_dates=custom_reminder_dates,
        reminder_offsets_days=reminder_offsets_days,
        use_ai_recommendations=use_ai_recommendations,
    )
    reminder_plan = BillReminderPlan.model_validate(reminder_dict)

    calendar_proposals: list[CalendarEventProposal] = []
    if include_calendar_proposals and validated_bill.is_valid and reminder_plan.reminders:
        raw_proposals = prepare_bill_calendar_proposals(
            validated_bill,
            reminder_plan,
            existing_events=existing_events,
            availability_windows=availability_windows,
            current_datetime=current_datetime,
            user_timezone=user_timezone,
        )
        calendar_proposals = [
            CalendarEventProposal.model_validate(p) for p in raw_proposals
        ]

    payment_dict = prepare_bill_payment_proposal(validated_bill)
    payment_proposal = BillPaymentActionProposal.model_validate(payment_dict)

    warnings = list(validated_bill.warnings)
    for w in duplicate_check.warnings:
        if w not in warnings:
            warnings.append(w)

    if (
        not validated_bill.is_valid
        or bool(validated_bill.missing_fields)
        or bool(validated_bill.ambiguities)
    ):
        status: Literal[
            "ready_for_review",
            "needs_clarification",
            "duplicate_detected",
            "not_a_bill",
        ] = "needs_clarification"
    elif duplicate_check.has_duplicates:
        status = "duplicate_detected"
    else:
        status = "ready_for_review"

    return ScheduleBillsWorkflowResult(
        workflow_status=status,
        extraction=extraction,
        validated_bill=validated_bill,
        duplicate_check=duplicate_check,
        reminder_plan=reminder_plan,
        calendar_proposals=calendar_proposals,
        payment_proposal=payment_proposal,
        warnings=warnings,
    ).model_dump()
