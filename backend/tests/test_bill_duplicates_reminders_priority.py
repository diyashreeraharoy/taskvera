from datetime import datetime
import json
from unittest.mock import patch

from app.services.bill_duplicate_service import detect_duplicate_bills
from app.services.bill_priority_service import prioritize_bills
from app.services.bill_reminder_service import (
    build_bill_reminders,
    edit_bill_reminder_plan,
    prepare_bill_calendar_proposals,
    summarize_bills_schedule,
    verify_reminder_plan_integrity,
)
from app.services.bill_validation_service import validate_and_normalize_bill


REF_DT = datetime(2026, 12, 1, 9, 0)


def make_validated_bill(**overrides):
    raw = {
        "source_type": "email",
        "source_id": "mail_001",
        "source_filename": None,
        "is_bill_or_invoice": True,
        "title": "Fiber Internet Bill",
        "bill_type": "Utility Bill",
        "category": "internet_mobile",
        "provider": "SpeedNet Fiber",
        "account_reference": "SN-4455",
        "invoice_number": "INV-DEC-2026",
        "total_amount": 999.0,
        "currency": "INR",
        "issue_date": "2026-12-01",
        "due_date": "2026-12-10",
        "billing_period_start": "2026-12-01",
        "billing_period_end": "2026-12-31",
        "billing_period_label": "December 2026",
        "payment_status": "unpaid",
        "payment_status_evidence": "Due Dec 10",
        "payment_instructions": "Pay via UPI",
        "payment_link": "https://speednet.example/pay",
        "late_fee_info": "Rs 50 late fee",
        "late_fee_amount": 50.0,
        "is_recurring": True,
        "recurring_interval": "monthly",
        "timezone": "Asia/Kolkata",
        "explicit_timezone": None,
        "supporting_evidence": ["Rs 999 due Dec 10"],
        "missing_fields": [],
        "ambiguities": [],
        "confidence": 0.95,
        "warnings": [],
    }
    raw.update(overrides)
    return validate_and_normalize_bill(raw, current_datetime=REF_DT, user_timezone="Asia/Kolkata")


def test_duplicate_detection_exact_and_different_recurring_periods():
    dec_bill = make_validated_bill()

    existing_same = {
        "bill_id": "bill_dec_existing",
        "title": "Fiber Internet Bill",
        "provider": "SpeedNet Fiber",
        "account_reference": "SN-4455",
        "invoice_number": "INV-DEC-2026",
        "total_amount": 999.0,
        "currency": "INR",
        "due_date": "2026-12-10",
        "billing_period_start": "2026-12-01",
        "billing_period_end": "2026-12-31",
        "billing_period_label": "December 2026",
        "is_recurring": True,
    }

    existing_nov_cycle = {
        "bill_id": "bill_nov_existing",
        "title": "Fiber Internet Bill",
        "provider": "SpeedNet Fiber",
        "account_reference": "SN-4455",
        "invoice_number": "INV-NOV-2026",
        "total_amount": 999.0,
        "currency": "INR",
        "due_date": "2026-11-10",
        "billing_period_start": "2026-11-01",
        "billing_period_end": "2026-11-30",
        "billing_period_label": "November 2026",
        "is_recurring": True,
    }

    res_dup = detect_duplicate_bills(dec_bill, [existing_same])
    assert res_dup["has_duplicates"] is True
    assert res_dup["candidates"][0]["match_strength"] == "exact_duplicate"
    assert res_dup["auto_merge_allowed"] is False
    assert res_dup["silent_overwrite_allowed"] is False
    assert res_dup["requires_user_decision"] is True

    # Different billing period recurring bill with same provider & amount is NOT duplicate!
    res_non_dup = detect_duplicate_bills(dec_bill, [existing_nov_cycle])
    assert res_non_dup["has_duplicates"] is False
    assert res_non_dup["duplicate_count"] == 0


def test_reminders_custom_dates_overdue_and_edit_invalidates_fingerprint():
    bill = make_validated_bill(due_date="2026-12-05")

    plan = build_bill_reminders(
        bill,
        current_datetime=REF_DT,
        user_timezone="Asia/Kolkata",
        custom_reminder_dates=["2026-12-03"],
        reminder_offsets_days=[3, 1, 0],
    )

    dates = [r["reminder_date"] for r in plan["reminders"]]
    assert dates == ["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05"]
    assert plan["approved"] is False
    assert plan["calendar_write_allowed"] is False
    assert plan["notification_dispatch_allowed"] is False
    assert verify_reminder_plan_integrity(plan, plan["plan_fingerprint"]) is True

    edited_plan = edit_bill_reminder_plan(
        plan,
        custom_reminder_dates=["2026-12-04"],
        reminder_time="11:30",
    )
    assert edited_plan["plan_id"] != plan["plan_id"]
    assert edited_plan["edited_by_user"] is True
    assert edited_plan["fresh_approval_required"] is True
    assert edited_plan["approved"] is False
    assert edited_plan["requires_user_approval"] is True
    assert verify_reminder_plan_integrity(edited_plan, plan["plan_fingerprint"]) is False

    time_only_edit = edit_bill_reminder_plan(edited_plan, reminder_time="16:00")
    assert time_only_edit["plan_id"] != edited_plan["plan_id"]
    assert verify_reminder_plan_integrity(time_only_edit, edited_plan["plan_fingerprint"]) is False

    # Overdue bill produces immediate overdue alert
    overdue_bill = make_validated_bill(due_date="2026-11-29")
    overdue_plan = build_bill_reminders(overdue_bill, current_datetime=REF_DT)
    assert overdue_plan["is_overdue"] is True
    assert overdue_plan["reminders"][0]["reminder_type"] == "overdue_alert"


def test_prepare_bill_calendar_proposals_never_writes_calendar():
    bill = make_validated_bill(due_date="2026-12-04")
    plan = build_bill_reminders(
        bill,
        current_datetime=REF_DT,
        reminder_offsets_days=[1, 0],
    )

    proposals = prepare_bill_calendar_proposals(
        bill,
        plan,
        existing_events=[
            {
                "event_id": "evt_morning",
                "title": "Team Standup",
                "start_at": "2026-12-03T09:00:00+05:30",
                "end_at": "2026-12-03T09:30:00+05:30",
                "status": "confirmed",
            }
        ],
        current_datetime=REF_DT,
        user_timezone="Asia/Kolkata",
    )

    assert len(proposals) == 2
    assert proposals[0]["conflict_report"]["has_conflicts"] is True
    for p in proposals:
        assert p["approved"] is False
        assert p["calendar_write_allowed"] is False
        assert p["requires_explicit_approval"] is True


def test_prioritize_bills_and_daily_weekly_summaries():
    overdue = make_validated_bill(
        title="Overdue Credit Card",
        due_date="2026-11-28",
        total_amount=15000.0,
        currency="INR",
        late_fee_info="Late fee applies",
    )
    due_today = make_validated_bill(
        title="Rent",
        due_date="2026-12-01",
        total_amount=20000.0,
        currency="INR",
        late_fee_info=None,
        late_fee_amount=None,
    )
    paid_bill = make_validated_bill(
        title="Already Paid Gas",
        due_date="2026-12-01",
        total_amount=800.0,
        currency="INR",
        payment_status="paid",
        payment_status_evidence="Receipt #123 Paid",
    )

    with patch(
        "app.services.bill_priority_service.ask_groq",
        return_value=json.dumps({
            "explanations": [
                {
                    "bill_id": overdue["bill_fingerprint"],
                    "explanation": "Overdue with late-fee risk.",
                }
            ]
        }),
    ):
        prio = prioritize_bills(
            [paid_bill, due_today, overdue],
            current_datetime=REF_DT,
            user_timezone="Asia/Kolkata",
            use_ai_explanation=True,
        )

    assert prio["prioritized_bills"][0]["title"] == "Overdue Credit Card"
    assert prio["prioritized_bills"][0]["recommended_priority"] == "critical"
    assert prio["prioritized_bills"][-1]["title"] == "Already Paid Gas"

    summary = summarize_bills_schedule(
        [paid_bill, due_today, overdue],
        current_datetime=REF_DT,
        user_timezone="Asia/Kolkata",
    )
    assert summary["overdue_count"] == 1
    assert summary["due_today_count"] == 1
    assert summary["totals_by_currency_overdue"]["INR"] == 15000.0
    assert summary["totals_by_currency_due_today"]["INR"] == 20000.0
