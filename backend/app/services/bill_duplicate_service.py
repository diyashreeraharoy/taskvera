from datetime import date
import re
from typing import Any

from app.services.bill_schemas import (
    MAX_EXISTING_BILLS,
    DuplicateBillCandidate,
    DuplicateCheckResult,
    ExistingBillInput,
    ValidatedBillRecord,
)
from app.services.calendar_schemas import parse_yyyy_mm_dd


def _norm(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _norm_exact_id(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _periods_explicitly_differ(
    candidate: ValidatedBillRecord,
    existing: ExistingBillInput,
) -> bool:
    """
    Return True when both bills clearly represent different billing periods
    (for example, October vs November statements of a recurring bill).
    """

    if (
        candidate.billing_period_start
        and existing.billing_period_start
        and candidate.billing_period_start != existing.billing_period_start
    ):
        return True

    if (
        candidate.billing_period_end
        and existing.billing_period_end
        and candidate.billing_period_end != existing.billing_period_end
    ):
        return True

    if (
        candidate.billing_period_label
        and existing.billing_period_label
        and _norm(candidate.billing_period_label) != _norm(existing.billing_period_label)
    ):
        return True

    # For recurring bills without explicit period labels, due dates separated
    # by >= 14 days indicate distinct billing cycles rather than duplicates.
    if (candidate.is_recurring or existing.is_recurring) and candidate.due_date and existing.due_date:
        try:
            d1 = parse_yyyy_mm_dd(candidate.due_date)
            d2 = parse_yyyy_mm_dd(existing.due_date)
            if abs((d1 - d2).days) >= 14:
                return True
        except ValueError:
            pass

    return False


def _amounts_match(
    a_val: float | None,
    a_curr: str | None,
    b_val: float | None,
    b_curr: str | None,
) -> bool:
    if a_val is None or b_val is None:
        return False
    if a_curr and b_curr and a_curr.upper() != b_curr.upper():
        return False
    return abs(round(a_val, 2) - round(b_val, 2)) < 0.005


def detect_duplicate_bills(
    candidate_bill: ValidatedBillRecord | dict[str, Any],
    existing_bills: list[ExistingBillInput | dict[str, Any]],
) -> dict[str, Any]:
    """
    Deterministically detect duplicate or possibly-duplicate bills against
    existing bills supplied by Person 1's backend.

    Never auto-merges or silently overwrites existing bills, and never treats
    recurring bills from different billing periods as duplicates merely
    because provider and amount match.
    """

    if not isinstance(existing_bills, list):
        raise ValueError("existing_bills must be a list.")
    if len(existing_bills) > MAX_EXISTING_BILLS:
        raise ValueError(f"Cannot compare more than {MAX_EXISTING_BILLS} existing bills.")

    candidate = (
        candidate_bill
        if isinstance(candidate_bill, ValidatedBillRecord)
        else ValidatedBillRecord.model_validate(candidate_bill)
    )

    validated_existing = [
        item if isinstance(item, ExistingBillInput) else ExistingBillInput.model_validate(item)
        for item in existing_bills
    ]

    cand_provider = _norm(candidate.provider)
    cand_invoice = _norm_exact_id(candidate.invoice_number)
    cand_account = _norm_exact_id(candidate.account_reference)

    candidates: list[DuplicateBillCandidate] = []
    warnings: list[str] = []

    for existing in validated_existing:
        ex_provider = _norm(existing.provider)
        ex_invoice = _norm_exact_id(existing.invoice_number)
        ex_account = _norm_exact_id(existing.account_reference)

        same_provider = bool(cand_provider and ex_provider and cand_provider == ex_provider)
        same_invoice = bool(cand_invoice and ex_invoice and cand_invoice == ex_invoice)
        same_account = bool(cand_account and ex_account and cand_account == ex_account)
        same_amount = _amounts_match(
            candidate.total_amount,
            candidate.currency,
            existing.total_amount,
            existing.currency,
        )
        same_due_date = bool(
            candidate.due_date and existing.due_date and candidate.due_date == existing.due_date
        )
        same_period = bool(
            (
                candidate.billing_period_start
                and existing.billing_period_start
                and candidate.billing_period_start == existing.billing_period_start
                and candidate.billing_period_end == existing.billing_period_end
            )
            or (
                candidate.billing_period_label
                and existing.billing_period_label
                and _norm(candidate.billing_period_label) == _norm(existing.billing_period_label)
            )
        )

        different_periods = _periods_explicitly_differ(candidate, existing)

        matched_fields: list[str] = []
        if same_invoice:
            matched_fields.append("invoice_number")
        if same_provider:
            matched_fields.append("provider")
        if same_account:
            matched_fields.append("account_reference")
        if same_amount:
            matched_fields.append("amount")
        if same_period:
            matched_fields.append("billing_period")
        if same_due_date:
            matched_fields.append("due_date")

        # 1. Exact invoice number + same provider (or no conflicting period)
        if same_invoice and (same_provider or not cand_provider or not ex_provider):
            if different_periods:
                candidates.append(
                    DuplicateBillCandidate(
                        existing_bill_id=existing.bill_id,
                        existing_title=existing.title,
                        existing_provider=existing.provider,
                        existing_invoice_number=existing.invoice_number,
                        existing_due_date=existing.due_date,
                        match_strength="possible_duplicate",
                        matched_fields=matched_fields,
                        explanation=(
                            "Invoice number matches an existing bill, though the billing periods differ. "
                            "Ask the user to confirm before saving or updating."
                        ),
                        recommended_action="ask_user_update_existing",
                    )
                )
            else:
                candidates.append(
                    DuplicateBillCandidate(
                        existing_bill_id=existing.bill_id,
                        existing_title=existing.title,
                        existing_provider=existing.provider,
                        existing_invoice_number=existing.invoice_number,
                        existing_due_date=existing.due_date,
                        match_strength="exact_duplicate",
                        matched_fields=matched_fields,
                        explanation=(
                            "An existing bill shares the same invoice number and provider."
                        ),
                        recommended_action="ask_user_keep_or_ignore",
                    )
                )
            continue

        # 2. If billing periods explicitly differ (recurring cycles), never treat
        #    matching provider + amount (+ account) as a duplicate!
        if different_periods:
            continue

        # 3. Same provider + same billing period or same due date + matching amount/account
        if same_provider and (same_period or same_due_date) and (same_amount or same_account):
            strength = (
                "exact_duplicate"
                if (same_amount and same_due_date and (same_account or same_period))
                else "possible_duplicate"
            )
            action = (
                "ask_user_keep_or_ignore"
                if strength == "exact_duplicate"
                else "ask_user_update_existing"
            )
            candidates.append(
                DuplicateBillCandidate(
                    existing_bill_id=existing.bill_id,
                    existing_title=existing.title,
                    existing_provider=existing.provider,
                    existing_invoice_number=existing.invoice_number,
                    existing_due_date=existing.due_date,
                    match_strength=strength,
                    matched_fields=matched_fields,
                    explanation=(
                        "Existing bill from the same provider has matching cycle/due date and amount or account."
                    ),
                    recommended_action=action,
                )
            )

    return DuplicateCheckResult(
        has_duplicates=bool(candidates),
        duplicate_count=len(candidates),
        candidates=candidates,
        warnings=warnings,
    ).model_dump()
