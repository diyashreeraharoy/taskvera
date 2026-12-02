
import pytest
from unittest.mock import patch

from app.services.form_understanding_service import understand_form


VALID_RESPONSE = {
    "form_title": "Student Registration Form",
    "source_type": "upload",
    "language": "English",
    "sections": [
        {
            "section_title": "Personal Information",
            "fields": [
                {
                    "field_label": "Full Name",
                    "field_type": "text",
                    "required": True,
                    "required_evidence": "Marked as required.",
                    "options": [],
                    "validation": {},
                    "description": "Enter your full name.",
                    "confidence": 0.98
                },
                {
                    "field_label": "Date of Birth",
                    "field_type": "date",
                    "required": "unknown",
                    "required_evidence": None,
                    "options": [],
                    "validation": {},
                    "description": None,
                    "confidence": 0.90
                }
            ]
        }
    ],
    "warnings": []
}


def test_understand_valid_form():
    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value=__import__("json").dumps(VALID_RESPONSE)
    ):
        result = understand_form(
            "Full Name (Required)\nDate of Birth",
            "upload"
        )

    assert result["form_title"] == "Student Registration Form"
    assert result["source_type"] == "upload"
    assert len(result["sections"]) == 1
    assert len(result["sections"][0]["fields"]) == 2


def test_reject_empty_form_content():
    with pytest.raises(ValueError):
        understand_form("   ", "upload")


def test_reject_unsupported_source_type():
    with pytest.raises(ValueError):
        understand_form("Registration form", "unknown")


def test_reject_invalid_json():
    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value="This is not JSON"
    ):
        with pytest.raises(ValueError):
            understand_form("Registration form", "upload")


def test_reject_invalid_field_type():
    import json

    invalid_response = VALID_RESPONSE.copy()
    invalid_response["sections"] = [
        {
            "section_title": "Personal Information",
            "fields": [
                {
                    **VALID_RESPONSE["sections"][0]["fields"][0],
                    "field_type": "password123"
                }
            ]
        }
    ]

    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value=json.dumps(invalid_response)
    ):
        with pytest.raises(ValueError):
            understand_form("Registration form", "upload")


def test_reject_invalid_confidence():
    import json

    invalid_response = VALID_RESPONSE.copy()
    invalid_response["sections"] = [
        {
            "section_title": "Personal Information",
            "fields": [
                {
                    **VALID_RESPONSE["sections"][0]["fields"][0],
                    "confidence": 1.5
                }
            ]
        }
    ]

    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value=json.dumps(invalid_response)
    ):
        with pytest.raises(ValueError):
            understand_form("Registration form", "upload")


def test_reject_unexpected_fields():
    import json

    invalid_response = VALID_RESPONSE.copy()
    invalid_response["send_form"] = True

    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value=json.dumps(invalid_response)
    ):
        with pytest.raises(ValueError):
            understand_form("Registration form", "upload")


def test_reject_wrong_source_type_from_ai():
    import json

    invalid_response = VALID_RESPONSE.copy()
    invalid_response["source_type"] = "gmail"

    with patch(
        "app.services.form_understanding_service.ask_groq",
        return_value=json.dumps(invalid_response)
    ):
        with pytest.raises(ValueError):
            understand_form("Registration form", "upload")
