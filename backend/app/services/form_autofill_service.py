
from typing import Literal, Any
from pydantic import BaseModel, ConfigDict, Field, field_validator
import re

from app.services.form_understanding_service import FormSourceType
from app.services.information_matching_service import (
    FieldMatchResult,
    MatchStatus,
)


# ---------------------------------------------------------
# 1. INPUT MODELS
# ---------------------------------------------------------

class AutofillFormField(BaseModel):
    """
    A form field with a stable ID assigned by the orchestration layer.

    The same field ID must be used by the Information Matching
    Service and the Form Autofill Service.
    """

    model_config = ConfigDict(extra="forbid")

    field_id: str = Field(min_length=1, max_length=100)
    field_label: str = Field(min_length=1, max_length=300)
    field_type: str = Field(default="unknown", max_length=50)
    required: Literal[True, False, "unknown"] = "unknown"
    options: list[str] = Field(default_factory=list, max_length=100)
    validation: dict[str, Any] = Field(default_factory=dict)

    @field_validator("field_id", "field_label")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Field value cannot be blank.")
        return value


class AuthorizedAnswer(BaseModel):
    """
    An answer separately authorized by the backend.

    This model does not retrieve information from the Vault.
    The backend must verify ownership, permissions and consent
    before passing an answer to this service.
    """

    model_config = ConfigDict(extra="forbid")

    form_field_id: str = Field(min_length=1, max_length=100)
    vault_field_id: str | None = Field(default=None, max_length=100)
    value: str = Field(max_length=5000)

    source: Literal[
        "personal_information_vault",
        "user_provided",
    ]

    # Whether the backend has authorized this answer for use.
    authorized: bool = False

    # Required for matches that need user confirmation.
    user_confirmed: bool = False

    # Sensitive Vault answers need explicit confirmation.
    is_sensitive: bool = False

    @field_validator("form_field_id")
    @classmethod
    def reject_blank_field_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Form field ID cannot be blank.")
        return value


# ---------------------------------------------------------
# 2. OUTPUT MODELS
# ---------------------------------------------------------

class FilledField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_field_id: str
    field_label: str
    value: str
    source: Literal[
        "personal_information_vault",
        "user_provided",
    ]
    status: Literal["filled"] = "filled"


class UnfilledField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_field_id: str
    field_label: str
    reason: str
    required: Literal[True, False, "unknown"]


class ValidationError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_field_id: str
    field_label: str
    reason: str


class FormAutofillResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    form_id: str
    source_type: FormSourceType

    filled_fields: list[FilledField]
    unfilled_fields: list[UnfilledField]
    validation_errors: list[ValidationError]
    warnings: list[str]

    review_required: Literal[True] = True
    submission_allowed: Literal[False] = False


# ---------------------------------------------------------
# 3. BASIC VALUE VALIDATION
# ---------------------------------------------------------

def _validate_answer(
    field: AutofillFormField,
    value: str,
) -> str | None:
    """
    Checks an answer against the field type and known constraints.

    Returns None when valid, otherwise a safe error message.
    """

    cleaned_value = value.strip()

    if not cleaned_value:
        return "The answer is empty."

    field_type = field.field_type.lower()

    if field_type == "email":
        email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

        if not re.fullmatch(email_pattern, cleaned_value):
            return "Enter a valid email address."

    elif field_type == "number":
        try:
            number = float(cleaned_value)
        except ValueError:
            return "Enter a valid number."
        else:
            minimum = field.validation.get("min")
            maximum = field.validation.get("max")

            if minimum is not None and number < minimum:
                return "The number is below the allowed minimum."

            if maximum is not None and number > maximum:
                return "The number exceeds the allowed maximum."

    elif field_type == "date":
        # Accept common date formats without changing the answer.
        from datetime import datetime

        accepted_formats = (
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%d-%m-%Y",
        )

        valid_date = False

        for date_format in accepted_formats:
            try:
                datetime.strptime(cleaned_value, date_format)
                valid_date = True
                break
            except ValueError:
                continue

        if not valid_date:
            return "The date format is not recognized."

    elif field_type in ("dropdown", "radio"):
        if field.options and cleaned_value not in field.options:
            return "The answer is not one of the available options."

    # Apply explicitly supplied length constraints.
    minimum_length = field.validation.get("min_length")
    maximum_length = field.validation.get("max_length")

    if minimum_length is not None and len(cleaned_value) < minimum_length:
        return "The answer is shorter than the allowed minimum length."

    if maximum_length is not None and len(cleaned_value) > maximum_length:
        return "The answer exceeds the allowed maximum length."

    return None


# ---------------------------------------------------------
# 4. MAIN AUTOFILL SERVICE
# ---------------------------------------------------------

def prepare_form_autofill(
    form_id: str,
    source_type: FormSourceType,
    form_fields: list[AutofillFormField],
    matching_results: list[FieldMatchResult],
    authorized_answers: list[AuthorizedAnswer],
) -> dict:
    """
    Prepares answers for form fields.

    It does not:
    - Retrieve information from the Personal Information Vault.
    - Call Groq.
    - Submit forms.
    - Send emails.
    - Perform browser actions.

    The backend must authorize all supplied answers before
    calling this function.
    """

    # Validate form ID.
    if not isinstance(form_id, str) or not form_id.strip():
        raise ValueError("A valid form ID is required.")

    form_id = form_id.strip()

    if len(form_id) > 100:
        raise ValueError("Form ID is too long.")

    if len(form_fields) > 200:
        raise ValueError("A form cannot contain more than 200 fields.")

    # Check duplicate field IDs.
    field_ids = [field.field_id for field in form_fields]

    if len(field_ids) != len(set(field_ids)):
        raise ValueError("Duplicate form field IDs are not allowed.")

    # Validate matching results.
    match_map = {}

    for match in matching_results:
        if match.form_field_id in match_map:
            raise ValueError("Duplicate matching results are not allowed.")

        match_map[match.form_field_id] = match

    # Validate answer IDs.
    answer_map = {}

    for answer in authorized_answers:
        if answer.form_field_id in answer_map:
            raise ValueError("Duplicate answers for a form field are not allowed.")

        answer_map[answer.form_field_id] = answer

    valid_field_id_set = set(field_ids)

    # Reject answers or matching results for unrelated fields.
    if not set(answer_map).issubset(valid_field_id_set):
        raise ValueError("An answer references an unknown form field.")

    if not set(match_map).issubset(valid_field_id_set):
        raise ValueError("A matching result references an unknown form field.")

    filled_fields = []
    unfilled_fields = []
    validation_errors = []
    warnings = []

    # Process each form field independently.
    for field in form_fields:

        match = match_map.get(field.field_id)
        answer = answer_map.get(field.field_id)

        if answer is None:
            reason = "No authorized answer was provided."

            if match is not None:
                if match.status == "needs_confirmation":
                    reason = "User confirmation is required before filling."
                elif match.status == "no_match":
                    reason = "No matching Personal Information Vault field was found."

            unfilled_fields.append(
                UnfilledField(
                    form_field_id=field.field_id,
                    field_label=field.field_label,
                    reason=reason,
                    required=field.required,
                )
            )

            continue

        # Every answer must be authorized by the backend.
        if not answer.authorized:
            unfilled_fields.append(
                UnfilledField(
                    form_field_id=field.field_id,
                    field_label=field.field_label,
                    reason="The answer has not been authorized.",
                    required=field.required,
                )
            )
            continue

        # Vault matches that require confirmation cannot be
        # used until the user confirms the exact field.
        if (
            match is not None
            and (
                match.status == "needs_confirmation"
                or match.requires_user_confirmation
            )
        ):
            if not answer.user_confirmed:
                unfilled_fields.append(
                    UnfilledField(
                        form_field_id=field.field_id,
                        field_label=field.field_label,
                        reason="Explicit user confirmation is required.",
                        required=field.required,
                    )
                )
                continue

        # Sensitive answers require explicit confirmation.
        if answer.is_sensitive and not answer.user_confirmed:
            unfilled_fields.append(
                UnfilledField(
                    form_field_id=field.field_id,
                    field_label=field.field_label,
                    reason="Sensitive information requires explicit confirmation.",
                    required=field.required,
                )
            )
            continue

        # Vault answers must be linked to the exact matched Vault field.
        if answer.source == "personal_information_vault":

            if (
                match is None
                or match.vault_field_id is None
                or answer.vault_field_id != match.vault_field_id
                or match.status == "no_match"
            ):
                unfilled_fields.append(
                    UnfilledField(
                        form_field_id=field.field_id,
                        field_label=field.field_label,
                        reason="The Vault answer could not be verified against the matching result.",
                        required=field.required,
                    )
                )
                continue

        # Validate the answer before preparing it.
        error = _validate_answer(field, answer.value)

        if error:
            validation_errors.append(
                ValidationError(
                    form_field_id=field.field_id,
                    field_label=field.field_label,
                    reason=error,
                )
            )

            unfilled_fields.append(
                UnfilledField(
                    form_field_id=field.field_id,
                    field_label=field.field_label,
                    reason="The answer did not pass validation.",
                    required=field.required,
                )
            )
            continue

        filled_fields.append(
            FilledField(
                form_field_id=field.field_id,
                field_label=field.field_label,
                value=answer.value.strip(),
                source=answer.source,
            )
        )

        if field.required == "unknown":
            warnings.append(
                f"Required status is unknown for: {field.field_label}"
            )

    result = FormAutofillResult(
        form_id=form_id,
        source_type=source_type,
        filled_fields=filled_fields,
        unfilled_fields=unfilled_fields,
        validation_errors=validation_errors,
        warnings=warnings,
    )

    return result.model_dump()
