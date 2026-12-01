
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.form_autofill_service import (
    FormAutofillResult,
    FilledField,
    UnfilledField,
)


# ---------------------------------------------------------
# 1. REVIEW INPUT MODELS
# ---------------------------------------------------------

class ReviewEdit(BaseModel):
    """
    An answer correction explicitly provided by the user.
    """

    model_config = ConfigDict(extra="forbid")

    form_field_id: str = Field(min_length=1, max_length=100)
    value: str = Field(max_length=5000)

    @field_validator("form_field_id")
    @classmethod
    def validate_field_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Field ID cannot be blank.")
        return value


# ---------------------------------------------------------
# 2. REVIEW OUTPUT MODELS
# ---------------------------------------------------------

class ReviewField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_field_id: str
    field_label: str
    value: str
    source: Literal[
        "personal_information_vault",
        "user_provided",
    ]
    edited_by_user: bool = False


class ReviewUnfilledField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_field_id: str
    field_label: str
    reason: str
    required: Literal[True, False, "unknown"]


class FormReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_id: str
    review_id: str

    source_type: Literal["upload", "gmail", "web_link"]

    fields: list[ReviewField]
    unfilled_fields: list[ReviewUnfilledField]
    validation_errors: list[dict]
    warnings: list[str]

    review_status: Literal["pending_review"] = "pending_review"

    # This service never grants submission permission.
    approved: Literal[False] = False
    submission_allowed: Literal[False] = False


# ---------------------------------------------------------
# 3. REVIEW PREPARATION
# ---------------------------------------------------------

def prepare_form_review(
    autofill_result: FormAutofillResult | dict,
) -> dict:
    """
    Creates a reviewable copy of the autofill result.

    This function:
    - Preserves prepared answers.
    - Preserves unanswered fields and warnings.
    - Creates a unique review ID.
    - Does not approve or submit the form.
    """

    if isinstance(autofill_result, dict):
        autofill_result = FormAutofillResult.model_validate(
            autofill_result
        )

    if autofill_result.submission_allowed:
        raise ValueError(
            "Autofill result cannot permit automatic submission."
        )

    review_fields = [
        ReviewField(
            form_field_id=field.form_field_id,
            field_label=field.field_label,
            value=field.value,
            source=field.source,
        )
        for field in autofill_result.filled_fields
    ]

    review_unfilled_fields = [
        ReviewUnfilledField(
            form_field_id=field.form_field_id,
            field_label=field.field_label,
            reason=field.reason,
            required=field.required,
        )
        for field in autofill_result.unfilled_fields
    ]

    result = FormReviewResult(
        form_id=autofill_result.form_id,
        review_id=str(uuid4()),
        source_type=autofill_result.source_type,
        fields=review_fields,
        unfilled_fields=review_unfilled_fields,
        validation_errors=[
            error.model_dump()
            for error in autofill_result.validation_errors
        ],
        warnings=list(autofill_result.warnings),
    )

    return result.model_dump()


# ---------------------------------------------------------
# 4. USER ANSWER EDITS
# ---------------------------------------------------------

def apply_review_edits(
    review_result: FormReviewResult | dict,
    edits: list[ReviewEdit | dict],
) -> dict:
    """
    Applies user-provided corrections to a review.

    Any edit creates a new review ID so that an earlier
    approval cannot be reused for the changed review.

    This function does not approve the updated review.
    """

    if isinstance(review_result, dict):
        review_result = FormReviewResult.model_validate(
            review_result
        )

    validated_edits = [
        edit if isinstance(edit, ReviewEdit)
        else ReviewEdit.model_validate(edit)
        for edit in edits
    ]

    edit_map = {}

    for edit in validated_edits:
        if edit.form_field_id in edit_map:
            raise ValueError(
                "Multiple edits for the same field are not allowed."
            )

        edit_map[edit.form_field_id] = edit.value

    existing_field_ids = {
        field.form_field_id
        for field in review_result.fields
    }

    # This version allows corrections to already-filled fields.
    # Missing fields will be handled through a separate answer
    # preparation flow before the next review is created.
    if not set(edit_map).issubset(existing_field_ids):
        raise ValueError(
            "An edit references a field that is not currently filled."
        )

    updated_fields = []

    for field in review_result.fields:
        if field.form_field_id in edit_map:
            new_value = edit_map[field.form_field_id].strip()

            if not new_value:
                raise ValueError(
                    "An edited answer cannot be blank."
                )

            updated_fields.append(
                ReviewField(
                    form_field_id=field.form_field_id,
                    field_label=field.field_label,
                    value=new_value,
                    source="user_provided",
                    edited_by_user=True,
                )
            )
        else:
            updated_fields.append(field)

    updated_result = review_result.model_copy(
        update={
            "review_id": str(uuid4()),
            "fields": updated_fields,
            "review_status": "pending_review",
            "approved": False,
            "submission_allowed": False,
        }
    )

    return updated_result.model_dump()
