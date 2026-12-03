
import json
import pytest
from unittest.mock import patch

from app.services.information_matching_service import match_information


FORM_FIELDS = [
    {
        "field_id": "form_001",
        "field_label": "Full Name",
        "field_type": "text"
    },
    {
        "field_id": "form_002",
        "field_label": "Date of Birth",
        "field_type": "date"
    }
]

VAULT_FIELDS = [
    {
        "vault_field_id": "vault_001",
        "field_label": "Full Name",
        "category": "Personal",
        "data_type": "text",
        "is_sensitive": False,
        "permission_granted": True
    },
    {
        "vault_field_id": "vault_002",
        "field_label": "Email",
        "category": "Contact",
        "data_type": "email",
        "is_sensitive": False,
        "permission_granted": True
    }
]


def test_exact_match():
    result = match_information(
        [FORM_FIELDS[0]],
        VAULT_FIELDS
    )

    assert result["exact_matches"] == 1
    assert result["matches"][0]["status"] == "exact_match"
    assert result["matches"][0]["vault_field_id"] == "vault_001"


def test_no_match_without_accessible_vault_fields():
    result = match_information(
        [FORM_FIELDS[0]],
        []
    )

    assert result["no_matches"] == 1
    assert result["matches"][0]["status"] == "no_match"


def test_unapproved_vault_field_is_not_used():
    inaccessible_field = {
        **VAULT_FIELDS[0],
        "permission_granted": False
    }

    result = match_information(
        [FORM_FIELDS[0]],
        [inaccessible_field]
    )

    assert result["no_matches"] == 1
    assert result["matches"][0]["vault_field_id"] is None


def test_semantic_match_requires_confirmation():
    fake_response = {
        "candidates": [
            {
                "form_field_id": "form_001",
                "vault_field_id": "vault_002",
                "confidence": 0.85,
                "reason": "Possible semantic relationship."
            }
        ]
    }

    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value=json.dumps(fake_response)
    ):
        result = match_information(
            [
                {
                    "field_id": "form_001",
                    "field_label": "Contact Email",
                    "field_type": "email"
                }
            ],
            VAULT_FIELDS
        )

    assert result["needs_confirmation"] == 1
    assert result["matches"][0]["status"] == "needs_confirmation"
    assert result["matches"][0]["requires_user_confirmation"] is True


def test_semantic_match_with_invalid_vault_id_is_ignored():
    fake_response = {
        "candidates": [
            {
                "form_field_id": "form_001",
                "vault_field_id": "unknown_vault",
                "confidence": 0.95,
                "reason": "Invalid Vault reference."
            }
        ]
    }

    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value=json.dumps(fake_response)
    ):
        result = match_information(
            [
                {
                    "field_id": "form_001",
                    "field_label": "Contact Email",
                    "field_type": "email"
                }
            ],
            VAULT_FIELDS
        )

    assert result["no_matches"] == 1
    assert result["matches"][0]["status"] == "no_match"


def test_sensitive_field_requires_confirmation():
    sensitive_field = {
        **VAULT_FIELDS[0],
        "is_sensitive": True,
        "permission_granted": True
    }

    result = match_information(
        [FORM_FIELDS[0]],
        [sensitive_field]
    )

    assert result["needs_confirmation"] == 1
    assert result["matches"][0]["requires_user_confirmation"] is True


def test_reject_duplicate_form_field_ids():
    duplicate_fields = [
        FORM_FIELDS[0],
        {
            **FORM_FIELDS[0],
            "field_label": "Another Name"
        }
    ]

    with pytest.raises(ValueError):
        match_information(duplicate_fields, VAULT_FIELDS)


def test_reject_invalid_ai_response():
    with patch(
        "app.services.information_matching_service.ask_groq",
        return_value="This is not JSON"
    ):
        with pytest.raises(ValueError):
            match_information(
                [
                    {
                        "field_id": "form_001",
                        "field_label": "Contact Email",
                        "field_type": "email"
                    }
                ],
                VAULT_FIELDS
            )
