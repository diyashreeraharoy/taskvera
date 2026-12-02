from collections.abc import Callable
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.form_autofill_service import (
    AutofillFormField,
    AuthorizedAnswer,
    prepare_form_autofill,
)
from app.services.form_review_service import (
    FormReviewResult,
    ReviewEdit,
    apply_review_edits,
    prepare_form_review,
)
from app.services.form_understanding_service import (
    FormSourceType,
    FormUnderstandingResult,
    understand_form,
)
from app.services.information_matching_service import (
    FieldMatchResult,
    FormFieldInput,
    VaultFieldInput,
    match_information,
)
from app.services.vault_answer_suggestion_service import (
    NewAnswerCandidateInput,
    suggest_vault_entries,
)


class NormalizedFormSchema(BaseModel):
    """Normalized form fields with deterministic IDs bridging understanding, matching and autofill."""

    model_config = ConfigDict(extra="forbid")

    form_title: str | None = None
    source_type: FormSourceType
    language: str | None = None
    matching_fields: list[FormFieldInput] = Field(default_factory=list)
    autofill_fields: list[AutofillFormField] = Field(default_factory=list)
    section_map: dict[str, str | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class SmartFormWorkflowResult(BaseModel):
    """Unified Smart Form Filler workflow output ready for user review."""

    model_config = ConfigDict(extra="forbid")

    form_id: str
    source_type: FormSourceType
    workflow_status: Literal[
        "ready_for_matching",
        "ready_for_user_review",
        "no_fields_detected",
    ]
    normalized_form: NormalizedFormSchema
    matching_result: dict[str, Any] | None = None
    autofill_result: dict[str, Any] | None = None
    review_result: dict[str, Any] | None = None
    content_hash: str | None = None
    vault_save_suggestions: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    requires_user_review: Literal[True] = True
    submission_allowed: Literal[False] = False
    auto_save_allowed: Literal[False] = False


def extract_normalized_form_fields(
    understanding_result: FormUnderstandingResult | dict[str, Any],
) -> dict[str, Any]:
    """
    Assign deterministic field IDs to FormUnderstandingResult fields so they
    connect cleanly into Information Matching and Form Autofill.
    """

    validated = (
        understanding_result
        if isinstance(understanding_result, FormUnderstandingResult)
        else FormUnderstandingResult.model_validate(understanding_result)
    )

    matching_fields: list[FormFieldInput] = []
    autofill_fields: list[AutofillFormField] = []
    section_map: dict[str, str | None] = {}

    counter = 0
    for section in validated.sections:
        for field in section.fields:
            counter += 1
            if counter > 200:
                raise ValueError("A form cannot contain more than 200 fields.")

            field_id = f"field_{counter:03d}"
            section_map[field_id] = section.section_title

            matching_fields.append(
                FormFieldInput(
                    field_id=field_id,
                    field_label=field.field_label,
                    field_type=field.field_type,
                )
            )

            autofill_fields.append(
                AutofillFormField(
                    field_id=field_id,
                    field_label=field.field_label,
                    field_type=field.field_type,
                    required=field.required,
                    options=list(field.options),
                    validation=dict(field.validation),
                )
            )

    return NormalizedFormSchema(
        form_title=validated.form_title,
        source_type=validated.source_type,
        language=validated.language,
        matching_fields=matching_fields,
        autofill_fields=autofill_fields,
        section_map=section_map,
        warnings=list(validated.warnings),
    ).model_dump()


def compute_review_content_hash(
    review_result: FormReviewResult | dict[str, Any],
    *,
    destination: str | None = None,
    submission_method: str | None = None,
) -> str:
    """
    Compute a deterministic SHA-256 fingerprint over the reviewed form and answers.

    Person 1's approval layer can verify this fingerprint so any change to
    answers, form identity, destination, or submission method invalidates
    prior approvals.
    """

    validated = (
        review_result
        if isinstance(review_result, FormReviewResult)
        else FormReviewResult.model_validate(review_result)
    )

    canonical_payload = {
        "form_id": validated.form_id,
        "source_type": validated.source_type,
        "destination": destination or "",
        "submission_method": submission_method or "",
        "fields": sorted(
            [
                {
                    "form_field_id": field.form_field_id,
                    "field_label": field.field_label,
                    "value": field.value,
                    "source": field.source,
                }
                for field in validated.fields
            ],
            key=lambda item: item["form_field_id"],
        ),
        "unfilled_fields": sorted(
            [
                {
                    "form_field_id": field.form_field_id,
                    "required": field.required,
                }
                for field in validated.unfilled_fields
            ],
            key=lambda item: item["form_field_id"],
        ),
    }

    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def prepare_smart_form_workflow(
    *,
    form_id: str,
    source_type: FormSourceType,
    understanding_result: FormUnderstandingResult | dict[str, Any] | None = None,
    form_text: str | None = None,
    file_bytes: bytes | None = None,
    filename: str | None = None,
    document_processor: Callable[[bytes, str], dict[str, Any]] | None = None,
    vault_fields: list[VaultFieldInput | dict[str, Any]] | None = None,
    authorized_answers: list[AuthorizedAnswer | dict[str, Any]] | None = None,
    destination: str | None = None,
    submission_method: str | None = None,
    use_ai_vault_suggestions: bool = True,
) -> dict[str, Any]:
    """
    Connect Document Processing -> Form Understanding -> Information Matching ->
    Form Autofill -> Form Review -> Vault Save Suggestions.

    Caller must supply already-authorized Vault metadata and authorized answers.
    Never accesses the database, never submits forms, and never auto-saves answers.
    """

    if not isinstance(form_id, str) or not form_id.strip():
        raise ValueError("A valid form_id is required.")
    form_id = form_id.strip()

    warnings: list[str] = []

    if understanding_result is None:
        if form_text is None:
            if file_bytes is None or not filename:
                raise ValueError(
                    "Provide understanding_result, form_text, or file_bytes and filename."
                )
            if document_processor is None:
                from app.services.document_processing_service import process_document

                doc_fn = process_document
            else:
                doc_fn = document_processor
            processed_doc = doc_fn(file_bytes, filename)
            warnings.extend(processed_doc.get("warnings", []))
            form_text = processed_doc.get("text", "")
            if not isinstance(form_text, str) or not form_text.strip():
                raise ValueError("No readable text could be extracted from the document.")

        understanding_result = understand_form(
            form_text=form_text,
            source_type=source_type,
        )

    normalized_dict = extract_normalized_form_fields(understanding_result)
    normalized = NormalizedFormSchema.model_validate(normalized_dict)
    warnings.extend(normalized.warnings)

    if normalized.source_type != source_type:
        raise ValueError("Form source_type does not match understanding result.")

    if not normalized.matching_fields:
        return SmartFormWorkflowResult(
            form_id=form_id,
            source_type=source_type,
            workflow_status="no_fields_detected",
            normalized_form=normalized,
            warnings=warnings + ["No form fields were identified."],
        ).model_dump()

    vault_list = [
        item.model_dump() if isinstance(item, VaultFieldInput) else item
        for item in (vault_fields or [])
    ]

    matching_dict = match_information(
        [item.model_dump() for item in normalized.matching_fields],
        vault_list,
    )

    if authorized_answers is None:
        return SmartFormWorkflowResult(
            form_id=form_id,
            source_type=source_type,
            workflow_status="ready_for_matching",
            normalized_form=normalized,
            matching_result=matching_dict,
            warnings=warnings,
        ).model_dump()

    validated_answers = [
        item if isinstance(item, AuthorizedAnswer) else AuthorizedAnswer.model_validate(item)
        for item in authorized_answers
    ]
    validated_matches = [
        FieldMatchResult.model_validate(item)
        for item in matching_dict.get("matches", [])
    ]

    autofill_dict = prepare_form_autofill(
        form_id=form_id,
        source_type=source_type,
        form_fields=normalized.autofill_fields,
        matching_results=validated_matches,
        authorized_answers=validated_answers,
    )
    warnings.extend(autofill_dict.get("warnings", []))

    review_dict = prepare_form_review(autofill_dict)
    content_hash = compute_review_content_hash(
        review_dict,
        destination=destination,
        submission_method=submission_method,
    )

    # Identify user-provided answers among filled fields for optional Vault saving.
    field_meta_by_id = {
        field.field_id: field for field in normalized.autofill_fields
    }
    new_answer_candidates = []
    for filled in review_dict.get("fields", []):
        if filled.get("source") == "user_provided":
            meta = field_meta_by_id.get(filled["form_field_id"])
            new_answer_candidates.append(
                NewAnswerCandidateInput(
                    form_field_id=filled["form_field_id"],
                    field_label=filled["field_label"],
                    field_type=meta.field_type if meta else "text",
                    source="user_provided",
                    edited_by_user=bool(filled.get("edited_by_user", False)),
                )
            )

    vault_suggestions = suggest_vault_entries(
        new_answer_candidates,
        vault_list,
        use_ai=use_ai_vault_suggestions,
    )

    return SmartFormWorkflowResult(
        form_id=form_id,
        source_type=source_type,
        workflow_status="ready_for_user_review",
        normalized_form=normalized,
        matching_result=matching_dict,
        autofill_result=autofill_dict,
        review_result=review_dict,
        content_hash=content_hash,
        vault_save_suggestions=vault_suggestions,
        warnings=warnings,
    ).model_dump()


def apply_smart_form_edits(
    review_result: FormReviewResult | dict[str, Any],
    edits: list[ReviewEdit | dict[str, Any]],
    *,
    vault_fields: list[VaultFieldInput | dict[str, Any]] | None = None,
    destination: str | None = None,
    submission_method: str | None = None,
    use_ai_vault_suggestions: bool = True,
) -> dict[str, Any]:
    """
    Apply user edits to a reviewed form, recompute its approval fingerprint,
    and update Vault save suggestions for newly edited answers.
    """

    updated_review = apply_review_edits(review_result, edits)
    updated_hash = compute_review_content_hash(
        updated_review,
        destination=destination,
        submission_method=submission_method,
    )

    new_answer_candidates = [
        NewAnswerCandidateInput(
            form_field_id=field["form_field_id"],
            field_label=field["field_label"],
            field_type="text",
            source=field["source"],
            edited_by_user=bool(field.get("edited_by_user", False)),
        )
        for field in updated_review.get("fields", [])
        if field.get("source") == "user_provided" or field.get("edited_by_user")
    ]

    vault_list = [
        item.model_dump() if isinstance(item, VaultFieldInput) else item
        for item in (vault_fields or [])
    ]

    vault_suggestions = suggest_vault_entries(
        new_answer_candidates,
        vault_list,
        use_ai=use_ai_vault_suggestions,
    )

    return {
        "review_result": updated_review,
        "content_hash": updated_hash,
        "vault_save_suggestions": vault_suggestions,
        "fresh_approval_required": True,
        "approved": False,
        "submission_allowed": False,
    }
