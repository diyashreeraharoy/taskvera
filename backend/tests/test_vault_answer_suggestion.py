import json
from unittest.mock import patch

import pytest

from app.services.vault_answer_suggestion_service import suggest_vault_entries


EXISTING_VAULT = [
    {
        "vault_field_id": "vault_001",
        "field_label": "Full Name",
        "category": "Personal",
        "data_type": "text",
        "is_sensitive": False,
        "permission_granted": True,
    },
    {
        "vault_field_id": "vault_002",
        "field_label": "Email",
        "category": "Contact",
        "data_type": "email",
        "is_sensitive": False,
        "permission_granted": True,
    },
    {
        "vault_field_id": "vault_secret",
        "field_label": "National Tax Secret",
        "category": "Personal",
        "data_type": "text",
        "is_sensitive": True,
        "permission_granted": True,
    },
]


def test_suggest_new_vault_entry_without_exposing_sensitive_vault_metadata():
    captured = {}

    def fake_groq(prompt):
        captured["prompt"] = prompt
        return json.dumps({
            "suggestions": [
                {
                    "form_field_id": "field_001",
                    "suggested_field_key": "graduation_year",
                    "suggested_field_label": "Graduation Year",
                    "suggested_category": "Education",
                    "suggested_data_type": "number",
                    "suggested_sensitivity": "normal",
                    "possible_duplicate_vault_field_id": None,
                    "reason": "Educational detail not currently in Vault.",
                }
            ]
        })

    with patch(
        "app.services.vault_answer_suggestion_service.ask_groq",
        side_effect=fake_groq,
    ):
        result = suggest_vault_entries(
            [
                {
                    "form_field_id": "field_001",
                    "field_label": "Graduation Year",
                    "field_type": "number",
                    "source": "user_provided",
                }
            ],
            EXISTING_VAULT,
        )

    assert "National Tax Secret" not in captured["prompt"]
    assert "untrusted data" in captured["prompt"].lower()
    assert result["requires_explicit_consent"] is True
    assert result["auto_save_allowed"] is False

    suggestion = result["suggestions"][0]
    assert suggestion["suggested_category"] == "Education"
    assert suggestion["duplicate_status"] == "no_duplicate"
    assert suggestion["recommended_action"] == "ask_to_save_new"
    assert suggestion["auto_save_allowed"] is False
    assert suggestion["silent_overwrite_allowed"] is False


def test_local_duplicate_detection_flags_equivalent_vault_field():
    fake_ai = {
        "suggestions": [
            {
                "form_field_id": "field_001",
                "suggested_field_key": "email_address",
                "suggested_field_label": "Email Address",
                "suggested_category": "Contact",
                "suggested_data_type": "email",
                "suggested_sensitivity": "normal",
                "possible_duplicate_vault_field_id": None,
                "reason": "Contact email.",
            }
        ]
    }

    with patch(
        "app.services.vault_answer_suggestion_service.ask_groq",
        return_value=json.dumps(fake_ai),
    ):
        result = suggest_vault_entries(
            [
                {
                    "form_field_id": "field_001",
                    "field_label": "Email Address",
                    "field_type": "email",
                    "source": "user_provided",
                    "edited_by_user": True,
                }
            ],
            EXISTING_VAULT,
        )

    assert result["duplicate_count"] == 1
    suggestion = result["suggestions"][0]
    assert suggestion["duplicate_status"] == "exact_duplicate"
    assert suggestion["existing_vault_field_id"] == "vault_002"
    assert suggestion["recommended_action"] == "ask_to_update_existing"


def test_sensitive_label_cannot_be_downgraded_by_ai():
    fake_ai = {
        "suggestions": [
            {
                "form_field_id": "field_001",
                "suggested_field_key": "passport_number",
                "suggested_field_label": "Passport Number",
                "suggested_category": "Personal",
                "suggested_data_type": "text",
                "suggested_sensitivity": "normal",
                "possible_duplicate_vault_field_id": None,
                "reason": "Identifier.",
            }
        ]
    }

    with patch(
        "app.services.vault_answer_suggestion_service.ask_groq",
        return_value=json.dumps(fake_ai),
    ):
        result = suggest_vault_entries(
            [
                {
                    "form_field_id": "field_001",
                    "field_label": "Passport Number",
                    "field_type": "text",
                    "source": "user_provided",
                }
            ],
            EXISTING_VAULT,
        )

    assert result["sensitive_count"] == 1
    assert result["suggestions"][0]["suggested_sensitivity"] == "sensitive"
    assert len(result["warnings"]) == 1


def test_reject_invalid_ai_suggestion_output():
    with patch(
        "app.services.vault_answer_suggestion_service.ask_groq",
        return_value="not json",
    ):
        with pytest.raises(ValueError):
            suggest_vault_entries(
                [
                    {
                        "form_field_id": "field_001",
                        "field_label": "Custom Note",
                        "field_type": "text",
                        "source": "user_provided",
                    }
                ],
                EXISTING_VAULT,
            )


def test_vault_sourced_unedited_fields_are_excluded_from_save_suggestions():
    result = suggest_vault_entries(
        [
            {
                "form_field_id": "field_001",
                "field_label": "Full Name",
                "field_type": "text",
                "source": "personal_information_vault",
                "edited_by_user": False,
            }
        ],
        EXISTING_VAULT,
        use_ai=True,
    )
    assert result["total_candidates"] == 0
    assert result["suggestions"] == []
