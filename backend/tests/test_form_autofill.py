
from app.services.form_autofill_service import (
    AutofillFormField,
    AuthorizedAnswer,
    prepare_form_autofill,
)

from app.services.information_matching_service import FieldMatchResult


def make_field(
    field_id="field_001",
    label="Full Name",
    field_type="text",
    required=True,
):
    return AutofillFormField(
        field_id=field_id,
        field_label=label,
        field_type=field_type,
        required=required,
    )


def make_match(
    form_field_id="field_001",
    vault_field_id="vault_001",
    status="exact_match",
    requires_confirmation=False,
):
    return FieldMatchResult(
        form_field_id=form_field_id,
        form_field_label="Full Name",
        vault_field_id=vault_field_id,
        vault_field_label="Full Name",
        status=status,
        requires_user_confirmation=requires_confirmation,
        reason="Test matching result",
    )


def make_answer(
    form_field_id="field_001",
    value="Rahul Roy",
    source="user_provided",
    authorized=True,
    user_confirmed=False,
    is_sensitive=False,
    vault_field_id=None,
):
    return AuthorizedAnswer(
        form_field_id=form_field_id,
        vault_field_id=vault_field_id,
        value=value,
        source=source,
        authorized=authorized,
        user_confirmed=user_confirmed,
        is_sensitive=is_sensitive,
    )


def test_prepare_authorized_user_answer():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[make_answer()],
    )

    assert len(result["filled_fields"]) == 1
    assert result["filled_fields"][0]["value"] == "Rahul Roy"
    assert result["filled_fields"][0]["source"] == "user_provided"


def test_reject_unauthorized_answer():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[
            make_answer(authorized=False)
        ],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["unfilled_fields"]) == 1


def test_reject_vault_answer_with_wrong_vault_field_id():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[
            make_match(vault_field_id="vault_001")
        ],
        authorized_answers=[
            make_answer(
                source="personal_information_vault",
                vault_field_id="vault_999",
            )
        ],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["unfilled_fields"]) == 1


def test_sensitive_answer_requires_confirmation():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[
            make_answer(
                is_sensitive=True,
                user_confirmed=False,
            )
        ],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["unfilled_fields"]) == 1


def test_confirmed_sensitive_answer_can_be_prepared():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[
            make_answer(
                is_sensitive=True,
                user_confirmed=True,
            )
        ],
    )

    assert len(result["filled_fields"]) == 1


def test_invalid_email_is_rejected():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[
            make_field(
                field_type="email",
                label="Email Address",
            )
        ],
        matching_results=[],
        authorized_answers=[
            make_answer(value="invalid-email")
        ],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["validation_errors"]) == 1
    assert len(result["unfilled_fields"]) == 1


def test_missing_required_field_remains_unfilled():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["unfilled_fields"]) == 1
    assert result["unfilled_fields"][0]["required"] is True


def test_confirmation_required_by_matching_result():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[
            make_match(
                status="needs_confirmation",
                requires_confirmation=True,
            )
        ],
        authorized_answers=[
            make_answer(
                source="personal_information_vault",
                vault_field_id="vault_001",
                user_confirmed=False,
            )
        ],
    )

    assert len(result["filled_fields"]) == 0
    assert len(result["unfilled_fields"]) == 1


def test_submission_is_never_allowed():
    result = prepare_form_autofill(
        form_id="form_001",
        source_type="upload",
        form_fields=[make_field()],
        matching_results=[],
        authorized_answers=[make_answer()],
    )

    assert result["review_required"] is True
    assert result["submission_allowed"] is False
