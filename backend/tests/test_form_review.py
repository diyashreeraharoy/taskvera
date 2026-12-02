
import pytest

from app.services.form_review_service import (
    prepare_form_review,
    apply_review_edits,
)


def make_autofill_result():
    return {
        "form_id": "form_001",
        "source_type": "upload",
        "filled_fields": [
            {
                "form_field_id": "field_001",
                "field_label": "Full Name",
                "value": "Rahul Roy",
                "source": "personal_information_vault",
                "status": "filled",
            },
            {
                "form_field_id": "field_002",
                "field_label": "Email Address",
                "value": "rahul@example.com",
                "source": "user_provided",
                "status": "filled",
            },
        ],
        "unfilled_fields": [
            {
                "form_field_id": "field_003",
                "field_label": "Institution Name",
                "reason": "Information not available.",
                "required": True,
            }
        ],
        "validation_errors": [],
        "warnings": [],
        "review_required": True,
        "submission_allowed": False,
    }


def test_prepare_form_review():
    result = prepare_form_review(make_autofill_result())

    assert result["form_id"] == "form_001"
    assert len(result["fields"]) == 2
    assert result["review_status"] == "pending_review"
    assert result["approved"] is False
    assert result["submission_allowed"] is False


def test_review_preserves_unfilled_fields():
    result = prepare_form_review(make_autofill_result())

    assert len(result["unfilled_fields"]) == 1
    assert result["unfilled_fields"][0]["field_label"] == "Institution Name"


def test_review_generates_unique_review_ids():
    first_review = prepare_form_review(make_autofill_result())
    second_review = prepare_form_review(make_autofill_result())

    assert first_review["review_id"] != second_review["review_id"]


def test_user_can_edit_filled_answer():
    review = prepare_form_review(make_autofill_result())

    updated = apply_review_edits(
        review,
        [
            {
                "form_field_id": "field_001",
                "value": "Rahul Kumar Roy",
            }
        ],
    )

    edited_field = next(
        field for field in updated["fields"]
        if field["form_field_id"] == "field_001"
    )

    assert edited_field["value"] == "Rahul Kumar Roy"
    assert edited_field["source"] == "user_provided"
    assert edited_field["edited_by_user"] is True


def test_edit_generates_new_review_id():
    review = prepare_form_review(make_autofill_result())

    updated = apply_review_edits(
        review,
        [
            {
                "form_field_id": "field_001",
                "value": "Rahul Kumar Roy",
            }
        ],
    )

    assert updated["review_id"] != review["review_id"]


def test_blank_answer_edit_is_rejected():
    review = prepare_form_review(make_autofill_result())

    with pytest.raises(ValueError):
        apply_review_edits(
            review,
            [
                {
                    "form_field_id": "field_001",
                    "value": "   ",
                }
            ],
        )


def test_unknown_field_edit_is_rejected():
    review = prepare_form_review(make_autofill_result())

    with pytest.raises(ValueError):
        apply_review_edits(
            review,
            [
                {
                    "form_field_id": "field_999",
                    "value": "Some answer",
                }
            ],
        )


def test_duplicate_edits_are_rejected():
    review = prepare_form_review(make_autofill_result())

    with pytest.raises(ValueError):
        apply_review_edits(
            review,
            [
                {
                    "form_field_id": "field_001",
                    "value": "First answer",
                },
                {
                    "form_field_id": "field_001",
                    "value": "Second answer",
                },
            ],
        )


def test_edited_review_is_not_approved():
    review = prepare_form_review(make_autofill_result())

    updated = apply_review_edits(
        review,
        [
            {
                "form_field_id": "field_001",
                "value": "Updated Name",
            }
        ],
    )

    assert updated["approved"] is False
    assert updated["submission_allowed"] is False
    assert updated["review_status"] == "pending_review"
