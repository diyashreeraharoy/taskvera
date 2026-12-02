
import pytest
from datetime import datetime
from unittest.mock import patch
from app.services.task_extraction_service import extract_task
CURRENT_TIME = datetime(2026, 11, 28, 10, 0)
def test_extract_valid_task():
    """A valid AI response should produce structured task data."""
    fake_response = """
    {
        "title": "Submit assignment",
        "description": "Complete the Python assignment",
        "due_date": "2026-11-30",
        "due_time": "18:00",
        "priority": "high",
        "error": null
    }
    """
    with patch(
        "app.services.task_extraction_service.ask_groq",
        return_value=fake_response
    ):
        result = extract_task(
            "Submit my Python assignment by November 30 at 6 PM. High priority.",
            CURRENT_TIME
        )
    assert result["title"] == "Submit assignment"
    assert result["due_date"] == "2026-11-30"
    assert result["due_time"] == "18:00"
    assert result["priority"] == "high"
def test_reject_empty_instruction():
    """Empty instructions must be rejected before calling Groq."""
    with pytest.raises(ValueError):
        extract_task("   ", CURRENT_TIME)
def test_reject_invalid_json():
    """Malformed AI responses must be rejected."""
    with patch(
        "app.services.task_extraction_service.ask_groq",
        return_value="This is not JSON"
    ):
        with pytest.raises(ValueError):
            extract_task("Submit my assignment tomorrow", CURRENT_TIME)
def test_reject_invalid_priority():
    """AI must not introduce unsupported priority values."""
    fake_response = """
    {
        "title": "Submit assignment",
        "description": null,
        "due_date": null,
        "due_time": null,
        "priority": "urgent",
        "error": null
    }
    """
    with patch(
        "app.services.task_extraction_service.ask_groq",
        return_value=fake_response
    ):
        with pytest.raises(ValueError):
            extract_task("Submit my assignment", CURRENT_TIME)
def test_reject_unexpected_fields():
    """Unexpected AI-generated fields must not be accepted."""
    fake_response = """
    {
        "title": "Submit assignment",
        "description": null,
        "due_date": null,
        "due_time": null,
        "priority": "medium",
        "error": null,
        "send_email": true
    }
    """
    with patch(
        "app.services.task_extraction_service.ask_groq",
        return_value=fake_response
    ):
        with pytest.raises(ValueError):
            extract_task("Submit my assignment", CURRENT_TIME)
