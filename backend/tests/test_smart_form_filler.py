import json
from unittest.mock import patch

import pytest

from app.services.smart_form_filler_service import (
    apply_smart_form_edits,
    compute_review_content_hash,
    extract_normalized_form_fields,
    prepare_smart_form_workflow,
)


SAMPLE_UNDERSTANDING = {
    "form_title": "Scholarship Form",
    "source_type": "upload",
    "language": "English",
    "sections": [
        {
            "section_title": "Applicant Info",
            "fields": [
                {
                    "field_label": "Full Name",
                    "field_type": "text",
                    "required": True,
                    "required_evidence": "Marked *",
                    "options": [],
                    "validation": {},
                    "description": None,
                    "confidence": 0.99,
                },
                {
                    "field_label": "Graduation Year",
                    "field_type": "number",
                    "required": True,
                    "required_evidence": "Marked *",
                    "options": [],
                    "validation": {"min": 1990, "max": 2035},
                    "description": None,
                    "confidence": 0.95,
                },
            ],
        }
    ],
    "warnings": [],
}

SAMPLE_VAULT = [
    {
        "vault_field_id": "vault_001",
        "field_label": "Full Name",
        "category": "Personal",
        "data_type": "text",
        "is_sensitive": False,
        "permission_granted": True,
    }
]


def test_extract_normalized_form_fields_assigns_deterministic_ids():
    normalized = extract_normalized_form_fields(SAMPLE_UNDERSTANDING)

    assert len(normalized["matching_fields"]) == 2
    assert normalized["matching_fields"][0]["field_id"] == "field_001"
    assert normalized["matching_fields"][1]["field_id"] == "field_002"
    assert normalized["section_map"]["field_001"] == "Applicant Info"


def test_end_to_end_smart_form_workflow_from_understanding():
    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value=json.dumps({"candidates": []}),
    ), patch(
        "app.services.vault_answer_suggestion_service.ask_groq",
        return_value=json.dumps({
            "suggestions": [
                {
                    "form_field_id": "field_002",
                    "suggested_field_key": "graduation_year",
                    "suggested_field_label": "Graduation Year",
                    "suggested_category": "Education",
                    "suggested_data_type": "number",
                    "suggested_sensitivity": "normal",
                    "possible_duplicate_vault_field_id": None,
                    "reason": "New education field.",
                }
            ]
        }),
    ):
        result = prepare_smart_form_workflow(
            form_id="form_001",
            source_type="upload",
            understanding_result=SAMPLE_UNDERSTANDING,
            vault_fields=SAMPLE_VAULT,
            authorized_answers=[
                {
                    "form_field_id": "field_001",
                    "vault_field_id": "vault_001",
                    "value": "Diya Roy",
                    "source": "personal_information_vault",
                    "authorized": True,
                },
                {
                    "form_field_id": "field_002",
                    "value": "2027",
                    "source": "user_provided",
                    "authorized": True,
                    "user_confirmed": True,
                },
            ],
            destination="https://college.example.edu/submit",
            submission_method="web",
        )

    assert result["workflow_status"] == "ready_for_user_review"
    assert result["requires_user_review"] is True
    assert result["submission_allowed"] is False
    assert result["auto_save_allowed"] is False
    assert len(result["review_result"]["fields"]) == 2
    assert len(result["content_hash"]) == 64
    assert result["vault_save_suggestions"]["total_candidates"] == 1
    assert (
        result["vault_save_suggestions"]["suggestions"][0]["suggested_category"]
        == "Education"
    )


def test_smart_form_edits_invalidate_content_hash_and_approval():
    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value=json.dumps({"candidates": []}),
    ):
        workflow = prepare_smart_form_workflow(
            form_id="form_001",
            source_type="upload",
            understanding_result=SAMPLE_UNDERSTANDING,
            vault_fields=SAMPLE_VAULT,
            authorized_answers=[
                {
                    "form_field_id": "field_001",
                    "vault_field_id": "vault_001",
                    "value": "Diya Roy",
                    "source": "personal_information_vault",
                    "authorized": True,
                }
            ],
            destination="https://college.example.edu/submit",
            submission_method="web",
            use_ai_vault_suggestions=False,
        )

    edited = apply_smart_form_edits(
        workflow["review_result"],
        [{"form_field_id": "field_001", "value": "Diyashree Roy"}],
        vault_fields=SAMPLE_VAULT,
        destination="https://college.example.edu/submit",
        submission_method="web",
        use_ai_vault_suggestions=False,
    )

    assert edited["fresh_approval_required"] is True
    assert edited["approved"] is False
    assert edited["submission_allowed"] is False
    assert edited["content_hash"] != workflow["content_hash"]
    assert edited["review_result"]["review_id"] != workflow["review_result"]["review_id"]
    assert edited["vault_save_suggestions"]["suggestions"][0]["duplicate_status"] == "exact_duplicate"


def test_content_hash_changes_when_destination_changes():
    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value=json.dumps({"candidates": []}),
    ):
        workflow = prepare_smart_form_workflow(
            form_id="form_001",
            source_type="upload",
            understanding_result=SAMPLE_UNDERSTANDING,
            vault_fields=SAMPLE_VAULT,
            authorized_answers=[],
            use_ai_vault_suggestions=False,
        )

    h1 = compute_review_content_hash(
        workflow["review_result"],
        destination="https://a.example.com",
        submission_method="web",
    )
    h2 = compute_review_content_hash(
        workflow["review_result"],
        destination="https://b.example.com",
        submission_method="web",
    )
    assert h1 != h2


def test_workflow_from_document_bytes_uses_document_processor(monkeypatch):
    monkeypatch.setattr(
        "app.services.form_understanding_service.ask_groq",
        lambda prompt: json.dumps(SAMPLE_UNDERSTANDING),
    )
    monkeypatch.setattr(
        "app.services.information_matching_service.ask_groq",
        lambda prompt: json.dumps({"candidates": []}),
    )

    result = prepare_smart_form_workflow(
        form_id="form_doc_001",
        source_type="upload",
        file_bytes=b"%PDF-1.4-mock",
        filename="form.pdf",
        document_processor=lambda file_bytes, filename: {
            "file_type": "pdf",
            "text": "Full Name *",
            "warnings": [],
        },
        vault_fields=SAMPLE_VAULT,
    )

    assert result["workflow_status"] == "ready_for_matching"
    assert result["matching_result"]["exact_matches"] == 1


def test_workflow_rejects_mismatched_source_type():
    with pytest.raises(ValueError, match="source_type"):
        prepare_smart_form_workflow(
            form_id="form_001",
            source_type="gmail",
            understanding_result=SAMPLE_UNDERSTANDING,
        )
