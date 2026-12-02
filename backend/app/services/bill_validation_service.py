from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
import re
from typing import Any, Literal

from app.services.bill_schemas import (
    BillExtractionResult,
    BillPaymentStatus,
    RecurringInterval,
    ValidatedBillRecord,
)
from app.services.calendar_schemas import parse_yyyy_mm_dd, resolve_timezone


_CURRENCY_ALIASES: dict[str, str] = {
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "INR": "INR",
    "USD": "USD",
    "US$": "USD",
    "EUR": "EUR",
    "€": "EUR",
    "GBP": "GBP",
    "£": "GBP",
    "AUD": "AUD",
    "CAD": "CAD",
    "SGD": "SGD",
    "JPY": "JPY",
    "AED": "AED",
}


def _parse_amount(
    raw_amount: float | int | str | None,
    field_name: str,
    validation_errors: list[str],
) -> tuple[float | None, str | None]:
    """Deterministically parse and validate a non-negative monetary amount."""

    if raw_amount is None:
        return None, None

    if isinstance(raw_amount, bool):
        validation_errors.append(f"{field_name} cannot be a boolean.")
        return None, None

    if isinstance(raw_amount, (int, float)):
        raw_str = str(raw_amount)
    elif isinstance(raw_amount, str):
        raw_str = raw_amount.strip().replace(",", "")
        if not raw_str:
            return None, None
    else:
        validation_errors.append(f"{field_name} has an invalid type.")
        return None, None

    try:
        dec = Decimal(raw_str)
    except InvalidOperation:
        validation_errors.append(f"{field_name} is not a valid numeric amount.")
        return None, None

    if not dec.is_finite():
        validation_errors.append(f"{field_name} must be a finite number.")
        return None, None

    if dec < Decimal("0"):
        validation_errors.append(f"{field_name} cannot be negative.")
        return None, None

    if dec > Decimal("1000000000"):
        validation_errors.append(f"{field_name} exceeds maximum allowed limit.")
        return None, None

    quantized = dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(quantized), str(quantized)


def _normalize_currency(
    raw_currency: str | None,
    validation_errors: list[str],
    ambiguities: list[str],
) -> str | None:
    """Validate and normalize currency code."""

    if raw_currency is None:
        return None
    cleaned = raw_currency.strip()
    if not cleaned:
        return None

    upper = cleaned.upper()
    if upper in _CURRENCY_ALIASES:
        return _CURRENCY_ALIASES[upper]

    if cleaned == "$":
        ambiguities.append(
            "Currency symbol '$' was normalized to USD; confirm if another dollar currency applies."
        )
        return "USD"

    if re.fullmatch(r"[A-Z]{3}", upper):
        return upper

    validation_errors.append(f"Unsupported or invalid currency format: '{cleaned}'.")
    return None


def _validate_iso_date(
    raw_date: str | None,
    field_name: str,
    validation_errors: list[str],
) -> date | None:
    if raw_date is None:
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None
    try:
        return parse_yyyy_mm_dd(cleaned)
    except ValueError:
        validation_errors.append(
            f"{field_name} must use YYYY-MM-DD format (got '{cleaned}')."
        )
        return None


def compute_bill_fingerprint(
    *,
    provider: str | None,
    invoice_number: str | None,
    account_reference: str | None,
    amount_decimal_str: str | None,
    currency: str | None,
    due_date: str | None,
    billing_period_start: str | None,
    billing_period_end: str | None,
    billing_period_label: str | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a normalized bill record."""

    canonical = {
        "provider": (provider or "").strip().casefold(),
        "invoice_number": (invoice_number or "").strip().casefold(),
        "account_reference": (account_reference or "").strip().casefold(),
        "amount": amount_decimal_str or "",
        "currency": (currency or "").strip().upper(),
        "due_date": due_date or "",
        "billing_period_start": billing_period_start or "",
        "billing_period_end": billing_period_end or "",
        "billing_period_label": (billing_period_label or "").strip().casefold(),
    }
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_and_normalize_bill(
    extraction: BillExtractionResult | dict[str, Any],
    *,
    current_datetime: datetime | None = None,
    user_timezone: str | None = None,
    user_priority: Literal["high", "medium", "low"] | None = None,
) -> dict[str, Any]:
    """
    Deterministically validate, normalize, and check consistency of an
    extracted bill or invoice.

    Priority order for timezone:
    1. Explicit timezone extracted from the bill/email/document.
    2. Authenticated user's profile timezone (user_timezone).
    3. "UTC".
    """

    extracted = (
        extraction
        if isinstance(extraction, BillExtractionResult)
        else BillExtractionResult.model_validate(extraction)
    )

    if user_timezone is not None:
        resolve_timezone(user_timezone)

    effective_tz = (
        extracted.explicit_timezone
        or (user_timezone.strip() if user_timezone else None)
        or extracted.timezone
        or "UTC"
    ).strip()
    tz_obj = resolve_timezone(effective_tz)

    if current_datetime is not None:
        if not isinstance(current_datetime, datetime):
            raise ValueError("current_datetime must be a valid datetime.")
        ref_local = (
            current_datetime.replace(tzinfo=tz_obj)
            if current_datetime.tzinfo is None
            else current_datetime.astimezone(tz_obj)
        )
    else:
        ref_local = datetime.now(timezone.utc).astimezone(tz_obj)

    today_local = ref_local.date()

    validation_errors: list[str] = []
    warnings = list(extracted.warnings)
    ambiguities = list(extracted.ambiguities)

    total_amount, amount_str = _parse_amount(
        extracted.total_amount,
        "total_amount",
        validation_errors,
    )
    late_fee_amount, _ = _parse_amount(
        extracted.late_fee_amount,
        "late_fee_amount",
        validation_errors,
    )
    currency = _normalize_currency(
        extracted.currency,
        validation_errors,
        ambiguities,
    )

    if total_amount is not None and currency is None:
        ambiguities.append("Bill amount is present without a valid currency.")

    issue_date_obj = _validate_iso_date(
        extracted.issue_date, "issue_date", validation_errors
    )
    due_date_obj = _validate_iso_date(
        extracted.due_date, "due_date", validation_errors
    )
    period_start_obj = _validate_iso_date(
        extracted.billing_period_start,
        "billing_period_start",
        validation_errors,
    )
    period_end_obj = _validate_iso_date(
        extracted.billing_period_end,
        "billing_period_end",
        validation_errors,
    )

    if issue_date_obj and due_date_obj and due_date_obj < issue_date_obj:
        validation_errors.append("due_date cannot be earlier than issue_date.")

    if period_start_obj and period_end_obj and period_end_obj < period_start_obj:
        validation_errors.append(
            "billing_period_end cannot be earlier than billing_period_start."
        )

    # Payment status consistency checks
    payment_status: BillPaymentStatus = extracted.payment_status
    payment_evidence = extracted.payment_status_evidence
    if payment_status == "paid" and not (payment_evidence and payment_evidence.strip()):
        payment_status = "unknown"
        warnings.append(
            "Payment status 'paid' lacked supporting evidence and was reset to 'unknown'."
        )

    days_until_due: int | None = None
    is_overdue = False
    if due_date_obj is not None:
        days_until_due = (due_date_obj - today_local).days
        if days_until_due < 0 and payment_status != "paid":
            is_overdue = True
            if payment_status in ("unpaid", "unknown"):
                payment_status = "overdue"
        elif payment_status == "overdue" and days_until_due >= 0:
            warnings.append(
                "Bill was marked overdue despite a due_date in the future or today; reset to 'unpaid'."
            )
            payment_status = "unpaid"

    # Recurring consistency checks
    recurring_interval: RecurringInterval = extracted.recurring_interval
    if extracted.is_recurring is True:
        is_recurring = True
        if recurring_interval in ("none", "unknown"):
            recurring_interval = "unknown"
            ambiguities.append("Bill is marked recurring, but the interval is unspecified.")
    elif extracted.is_recurring is False:
        is_recurring = False
        if recurring_interval not in ("none", "unknown"):
            warnings.append(
                f"Conflicting recurring flag (false) with interval '{recurring_interval}'; interval kept as 'none'."
            )
        recurring_interval = "none"
    else:
        if recurring_interval not in ("none", "unknown"):
            is_recurring = True
        else:
            is_recurring = False
            recurring_interval = "none"

    missing_fields: list[str] = []
    if extracted.is_bill_or_invoice:
        if not extracted.provider:
            missing_fields.append("provider")
        if total_amount is None:
            missing_fields.append("total_amount")
        if currency is None:
            missing_fields.append("currency")
        if due_date_obj is None:
            missing_fields.append("due_date")

    issue_str = issue_date_obj.isoformat() if issue_date_obj else None
    due_str = due_date_obj.isoformat() if due_date_obj else None
    p_start_str = period_start_obj.isoformat() if period_start_obj else None
    p_end_str = period_end_obj.isoformat() if period_end_obj else None

    bill_fp = compute_bill_fingerprint(
        provider=extracted.provider,
        invoice_number=extracted.invoice_number,
        account_reference=extracted.account_reference,
        amount_decimal_str=amount_str,
        currency=currency,
        due_date=due_str,
        billing_period_start=p_start_str,
        billing_period_end=p_end_str,
        billing_period_label=extracted.billing_period_label,
    )

    is_valid = bool(extracted.is_bill_or_invoice and not validation_errors)

    return ValidatedBillRecord(
        source_type=extracted.source_type,
        source_id=extracted.source_id,
        source_filename=extracted.source_filename,
        is_bill_or_invoice=extracted.is_bill_or_invoice,
        title=extracted.title,
        bill_type=extracted.bill_type,
        category=extracted.category,
        provider=extracted.provider,
        account_reference=extracted.account_reference,
        invoice_number=extracted.invoice_number,
        total_amount=total_amount,
        amount_decimal_str=amount_str,
        currency=currency,
        issue_date=issue_str,
        due_date=due_str,
        billing_period_start=p_start_str,
        billing_period_end=p_end_str,
        billing_period_label=extracted.billing_period_label,
        payment_status=payment_status,
        payment_status_evidence=payment_evidence,
        is_overdue=is_overdue,
        days_until_due=days_until_due,
        payment_instructions=extracted.payment_instructions,
        payment_link=extracted.payment_link,
        late_fee_info=extracted.late_fee_info,
        late_fee_amount=late_fee_amount,
        is_recurring=is_recurring,
        recurring_interval=recurring_interval,
        timezone=effective_tz,
        explicit_timezone=extracted.explicit_timezone,
        user_priority=user_priority,
        supporting_evidence=list(extracted.supporting_evidence),
        missing_fields=missing_fields,
        ambiguities=ambiguities,
        validation_errors=validation_errors,
        is_valid=is_valid,
        confidence=extracted.confidence,
        bill_fingerprint=bill_fp,
        warnings=warnings,
    ).model_dump()
