from datetime import datetime
import json
from unittest.mock import patch

from pydantic import ValidationError
import pytest

from app.services.bill_schemas import BillPaymentActionProposal, BillReminderPlan
from app.services.calendar_schemas import CalendarEventProposal
from app.services.schedule_bills_service import (
    edit_bill_payment_proposal,
    process_bill_for_review,
    verify_bill_payment_proposal_integrity,
)


REF_DT = datetime(2026, 12, 1, 9, 0)


def make_bill_ai_response(**overrides):
    data = {
        "is_bill_or_invoice": True,
        "title": "Health Insurance Premium",
        "bill_type": "Insurance Renewal",
        "category": "insurance",
        "provider": "CareShield Insurance",
        "account_reference": "POL-7788",
        "invoice_number": "INS-2026-99",
        "total_amount": 4500.0,
        "currency": "INR",
        "issue_date": "2026-11-20",
        "due_date": "2026-12-08",
        "billing_period_start": "2026-12-01",
        "billing_period_end": "2027-11-30",
        "billing_period_label": "2026-2027",
        "payment_status": "unpaid",
        "payment_status_evidence": "Premium due Dec 8, 2026",
        "payment_instructions": "Pay via netbanking",
        "payment_link": "https://careshield.example/pay/99",
        "late_fee_info": None,
        "late_fee_amount": None,
        "is_recurring": True,
        "recurring_interval": "yearly",
        "timezone": None,
        "supporting_evidence": ["Amount: INR 4500"],
        "ambiguities": [],
        "confidence": 0.96,
        "warnings": [],
    }
    data.update(overrides)
    return data


def test_process_bill_for_review_end_to_end_enforces_approval_and_safety():
    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(make_bill_ai_response()),
    ):
        result = process_bill_for_review(
            email={
                "message_id": "mail_ins_001",
                "subject": "CareShield Insurance Renewal",
                "sender": "billing@careshield.example",
                "body_text": "Your annual premium of INR 4500 is due 2026-12-08.",
            },
            current_datetime=REF_DT,
            user_timezone="Asia/Kolkata",
            existing_bills_fetcher=lambda: [],
            existing_events_fetcher=lambda: [],
        )

    assert result["workflow_status"] == "ready_for_review"
    assert result["requires_user_approval"] is True
    assert result["payment_execution_allowed"] is False
    assert result["calendar_write_allowed"] is False
    assert result["auto_merge_allowed"] is False
    assert result["email_send_allowed"] is False

    payment = result["payment_proposal"]
    assert payment["approved"] is False
    assert payment["payment_execution_allowed"] is False
    assert payment["link_click_allowed"] is False
    assert payment["form_submission_allowed"] is False
    assert len(result["calendar_proposals"]) >= 1
    assert result["calendar_proposals"][0]["calendar_write_allowed"] is False


def test_edit_payment_proposal_invalidates_fingerprint():
    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(make_bill_ai_response()),
    ):
        result = process_bill_for_review(
            text="CareShield Insurance INR 4500 due 2026-12-08",
            current_datetime=REF_DT,
            include_calendar_proposals=False,
        )

    orig = result["payment_proposal"]
    orig_fp = orig["payment_proposal_fingerprint"]
    assert verify_bill_payment_proposal_integrity(orig, orig_fp) is True

    edited = edit_bill_payment_proposal(
        orig,
        total_amount=4750.0,
        due_date="2026-12-09",
    )

    assert edited["proposal_id"] != orig["proposal_id"]
    assert edited["payment_proposal_fingerprint"] != orig_fp
    assert edited["fresh_approval_required"] is True
    assert edited["approved"] is False
    assert edited["payment_execution_allowed"] is False
    assert verify_bill_payment_proposal_integrity(edited, orig_fp) is False
    assert (
        verify_bill_payment_proposal_integrity(
            edited, edited["payment_proposal_fingerprint"]
        )
        is True
    )


def test_duplicate_and_non_bill_workflow_statuses():
    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(make_bill_ai_response()),
    ):
        dup_result = process_bill_for_review(
            text="CareShield Insurance INS-2026-99",
            current_datetime=REF_DT,
            existing_bills=[
                {
                    "bill_id": "existing_ins_99",
                    "provider": "CareShield Insurance",
                    "invoice_number": "INS-2026-99",
                    "total_amount": 4500.0,
                    "currency": "INR",
                    "due_date": "2026-12-08",
                }
            ],
            include_calendar_proposals=False,
        )

    assert dup_result["workflow_status"] == "duplicate_detected"
    assert dup_result["duplicate_check"]["has_duplicates"] is True
    assert dup_result["auto_merge_allowed"] is False

    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(
            make_bill_ai_response(is_bill_or_invoice=False)
        ),
    ):
        non_bill = process_bill_for_review(
            text="Meeting notes from Monday standup.",
            current_datetime=REF_DT,
        )

    assert non_bill["workflow_status"] == "not_a_bill"
    assert non_bill["payment_proposal"] is None


def test_invalid_bill_skips_calendar_proposals_and_forged_approval_is_rejected():
    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(
            make_bill_ai_response(
                issue_date="2026-12-20",
                due_date="2026-12-05",
            )
        ),
    ):
        invalid_res = process_bill_for_review(
            text="Invalid date bill",
            current_datetime=REF_DT,
        )

    assert invalid_res["workflow_status"] == "needs_clarification"
    assert invalid_res["reminder_plan"]["review_status"] == "needs_clarification"
    assert invalid_res["calendar_proposals"] == []

    # Forged approved=True payloads must always be rejected by strict Pydantic schemas.
    with patch(
        "app.services.bill_extraction_service.ask_groq",
        return_value=json.dumps(make_bill_ai_response()),
    ):
        valid_res = process_bill_for_review(
            text="Valid bill",
            current_datetime=REF_DT,
        )

    forged_reminder = {**valid_res["reminder_plan"], "approved": True}
    forged_payment = {**valid_res["payment_proposal"], "approved": True}
    forged_cal = {**valid_res["calendar_proposals"][0], "approved": True}

    with pytest.raises(ValidationError):
        BillReminderPlan.model_validate(forged_reminder)
    with pytest.raises(ValidationError):
        BillPaymentActionProposal.model_validate(forged_payment)
    with pytest.raises(ValidationError):
        CalendarEventProposal.model_validate(forged_cal)
