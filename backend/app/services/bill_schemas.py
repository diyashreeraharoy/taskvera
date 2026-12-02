from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_BILL_TEXT_LENGTH = 5000
MAX_EXISTING_BILLS = 500
MAX_REMINDERS_PER_BILL = 20

BillCategory = Literal[
    "electricity",
    "water",
    "gas",
    "internet_mobile",
    "rent",
    "loan_emi",
    "credit_card",
    "insurance",
    "subscription",
    "education",
    "medical",
    "tax",
    "other",
    "unknown",
]

BillPaymentStatus = Literal[
    "unpaid",
    "paid",
    "partially_paid",
    "overdue",
    "unknown",
]

RecurringInterval = Literal[
    "none",
    "weekly",
    "biweekly",
    "monthly",
    "quarterly",
    "half_yearly",
    "yearly",
    "custom",
    "unknown",
]

BillPriorityLevel = Literal["critical", "high", "medium", "low"]

BillSourceType = Literal["text", "email", "document", "attachment"]


class BillExtractionResult(BaseModel):
    """Raw structured bill extraction output validated from Groq."""

    model_config = ConfigDict(extra="forbid")

    source_type: BillSourceType
    source_id: str | None = None
    source_filename: str | None = None
    is_bill_or_invoice: bool
    title: str | None = Field(default=None, max_length=200)
    bill_type: str | None = Field(default=None, max_length=100)
    category: BillCategory = "unknown"
    provider: str | None = Field(default=None, max_length=200)
    account_reference: str | None = Field(default=None, max_length=150)
    invoice_number: str | None = Field(default=None, max_length=150)
    total_amount: float | str | None = None
    currency: str | None = Field(default=None, max_length=20)
    issue_date: str | None = None
    due_date: str | None = None
    billing_period_start: str | None = None
    billing_period_end: str | None = None
    billing_period_label: str | None = Field(default=None, max_length=120)
    payment_status: BillPaymentStatus = "unknown"
    payment_status_evidence: str | None = Field(default=None, max_length=400)
    payment_instructions: str | None = Field(default=None, max_length=1000)
    payment_link: str | None = Field(default=None, max_length=1000)
    late_fee_info: str | None = Field(default=None, max_length=500)
    late_fee_amount: float | str | None = None
    is_recurring: bool | None = None
    recurring_interval: RecurringInterval = "unknown"
    timezone: str = Field(default="UTC", max_length=100)
    explicit_timezone: str | None = Field(default=None, max_length=100)
    supporting_evidence: list[str] = Field(default_factory=list, max_length=15)
    missing_fields: list[str] = Field(default_factory=list, max_length=20)
    ambiguities: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    requires_user_approval: Literal[True] = True
    payment_execution_allowed: Literal[False] = False


class ValidatedBillRecord(BaseModel):
    """Deterministically validated and normalized bill record ready for review."""

    model_config = ConfigDict(extra="forbid")

    source_type: BillSourceType
    source_id: str | None = None
    source_filename: str | None = None
    is_bill_or_invoice: bool
    title: str | None = None
    bill_type: str | None = None
    category: BillCategory = "unknown"
    provider: str | None = None
    account_reference: str | None = None
    invoice_number: str | None = None
    total_amount: float | None = Field(default=None, ge=0.0)
    amount_decimal_str: str | None = None
    currency: str | None = None
    issue_date: str | None = None
    due_date: str | None = None
    billing_period_start: str | None = None
    billing_period_end: str | None = None
    billing_period_label: str | None = None
    payment_status: BillPaymentStatus = "unknown"
    payment_status_evidence: str | None = None
    is_overdue: bool = False
    days_until_due: int | None = None
    payment_instructions: str | None = None
    payment_link: str | None = None
    late_fee_info: str | None = None
    late_fee_amount: float | None = Field(default=None, ge=0.0)
    is_recurring: bool = False
    recurring_interval: RecurringInterval = "none"
    timezone: str = "UTC"
    explicit_timezone: str | None = None
    user_priority: Literal["high", "medium", "low"] | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    is_valid: bool
    confidence: float = Field(ge=0.0, le=1.0)
    bill_fingerprint: str
    warnings: list[str] = Field(default_factory=list)
    requires_user_approval: Literal[True] = True
    payment_execution_allowed: Literal[False] = False


class ExistingBillInput(BaseModel):
    """Existing bill metadata supplied by Person 1's backend for duplicate checks."""

    model_config = ConfigDict(extra="forbid")

    bill_id: str = Field(min_length=1, max_length=300)
    title: str | None = Field(default=None, max_length=200)
    provider: str | None = Field(default=None, max_length=200)
    account_reference: str | None = Field(default=None, max_length=150)
    invoice_number: str | None = Field(default=None, max_length=150)
    total_amount: float | None = Field(default=None, ge=0.0)
    currency: str | None = Field(default=None, max_length=10)
    issue_date: str | None = None
    due_date: str | None = None
    billing_period_start: str | None = None
    billing_period_end: str | None = None
    billing_period_label: str | None = Field(default=None, max_length=120)
    is_recurring: bool = False
    payment_status: BillPaymentStatus = "unknown"

    @field_validator("bill_id")
    @classmethod
    def reject_blank_bill_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("bill_id cannot be blank.")
        return value


class DuplicateBillCandidate(BaseModel):
    """A potential duplicate bill match requiring explicit user decision."""

    model_config = ConfigDict(extra="forbid")

    existing_bill_id: str
    existing_title: str | None = None
    existing_provider: str | None = None
    existing_invoice_number: str | None = None
    existing_due_date: str | None = None
    match_strength: Literal["exact_duplicate", "possible_duplicate"]
    matched_fields: list[str] = Field(default_factory=list)
    explanation: str
    recommended_action: Literal[
        "ask_user_keep_or_ignore",
        "ask_user_update_existing",
    ]
    requires_user_decision: Literal[True] = True
    auto_merge_allowed: Literal[False] = False
    silent_overwrite_allowed: Literal[False] = False


class DuplicateCheckResult(BaseModel):
    """Complete deterministic duplicate bill detection result."""

    model_config = ConfigDict(extra="forbid")

    has_duplicates: bool
    duplicate_count: int = Field(ge=0)
    candidates: list[DuplicateBillCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_decision: Literal[True] = True
    auto_merge_allowed: Literal[False] = False
    silent_overwrite_allowed: Literal[False] = False


class BillReminderItem(BaseModel):
    """One proposed reminder date/time for a bill (non-executable until approved)."""

    model_config = ConfigDict(extra="forbid")

    reminder_id: str
    reminder_date: str
    reminder_time: str
    timezone: str
    reminder_type: Literal[
        "overdue_alert",
        "due_today",
        "upcoming_due",
        "custom",
        "ai_recommended",
    ]
    days_before_due: int | None = None
    message: str
    requires_user_approval: Literal[True] = True
    auto_create_allowed: Literal[False] = False


class BillReminderPlan(BaseModel):
    """Structured reminder plan for one bill awaiting user approval."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str
    bill_fingerprint: str
    bill_title: str | None = None
    due_date: str | None = None
    timezone: str
    is_overdue: bool = False
    days_until_due: int | None = None
    recommended_priority: BillPriorityLevel
    reminders: list[BillReminderItem] = Field(default_factory=list)
    ai_timing_recommendation: str | None = None
    plan_fingerprint: str
    review_status: Literal["pending_review", "needs_clarification"]
    edited_by_user: bool = False
    approved: Literal[False] = False
    fresh_approval_required: bool = False
    requires_user_approval: Literal[True] = True
    calendar_write_allowed: Literal[False] = False
    notification_dispatch_allowed: Literal[False] = False
    warnings: list[str] = Field(default_factory=list)


class BillPriorityItem(BaseModel):
    """Deterministic priority assessment for one bill."""

    model_config = ConfigDict(extra="forbid")

    bill_id: str
    title: str | None = None
    provider: str | None = None
    due_date: str | None = None
    total_amount: float | None = None
    currency: str | None = None
    is_overdue: bool
    days_until_due: int | None = None
    has_late_fee: bool
    user_priority: Literal["high", "medium", "low"] | None = None
    recommended_priority: BillPriorityLevel
    priority_score: float = Field(ge=0.0)
    reasons: list[str] = Field(default_factory=list)
    ai_explanation: str | None = None


class BillPrioritizationResult(BaseModel):
    """Ordered bill prioritisation output."""

    model_config = ConfigDict(extra="forbid")

    timezone: str
    reference_date: str
    prioritized_bills: list[BillPriorityItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_user_approval: Literal[True] = True
    auto_schedule_allowed: Literal[False] = False


class BillScheduleSummary(BaseModel):
    """Daily and weekly deterministic bill summary."""

    model_config = ConfigDict(extra="forbid")

    reference_date: str
    timezone: str
    overdue_count: int = Field(ge=0)
    due_today_count: int = Field(ge=0)
    due_this_week_count: int = Field(ge=0)
    totals_by_currency_overdue: dict[str, float] = Field(default_factory=dict)
    totals_by_currency_due_today: dict[str, float] = Field(default_factory=dict)
    totals_by_currency_due_this_week: dict[str, float] = Field(default_factory=dict)
    overdue_bills: list[dict[str, Any]] = Field(default_factory=list)
    due_today_bills: list[dict[str, Any]] = Field(default_factory=list)
    due_this_week_bills: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class BillPaymentActionProposal(BaseModel):
    """
    Non-executable bill payment action proposal prepared for explicit user review.

    TaskVera never makes payments, clicks payment links, submits payment forms,
    or marks bills paid without verified evidence.
    """

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    action_type: Literal["review_and_pay_bill", "review_bill_only"]
    bill_title: str | None = None
    provider: str | None = None
    invoice_number: str | None = None
    account_reference: str | None = None
    total_amount: float | None = None
    currency: str | None = None
    due_date: str | None = None
    timezone: str
    payment_status: BillPaymentStatus
    payment_instructions: str | None = None
    payment_link: str | None = None
    late_fee_info: str | None = None
    bill_fingerprint: str
    payment_proposal_fingerprint: str
    review_status: Literal["pending_review", "needs_clarification"]
    edited_by_user: bool = False
    fresh_approval_required: bool = False
    approved: Literal[False] = False
    requires_explicit_approval: Literal[True] = True
    payment_execution_allowed: Literal[False] = False
    link_click_allowed: Literal[False] = False
    form_submission_allowed: Literal[False] = False
    email_send_allowed: Literal[False] = False
    calendar_write_allowed: Literal[False] = False
    safety_notice: str
    warnings: list[str] = Field(default_factory=list)
