from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app.services import groq_service
from scripts import evaluate_multilingual_router as eval_script


def _make_fake_rate_limit_error(
    *,
    headers: dict[str, str],
    body: dict | str | None = None,
    message: str = "Rate limit exceeded",
) -> groq.RateLimitError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code=429, headers=headers, request=request)
    return groq.RateLimitError(message, response=response, body=body)


def _valid_routing_completion_json(primary_intent: str = "mail", module: str = "mail", sub_intent: str = "summarize_inbox") -> str:
    return json.dumps({
        "primary_intent": primary_intent,
        "target_modules": [module],
        "module_intents": [
            {
                "module": module,
                "sub_intent": sub_intent,
                "confidence": 0.94,
                "reason": "Matched intent.",
                "missing_parameters": [],
            }
        ],
        "is_multi_module": False,
        "requires_clarification": False,
        "confidence": 0.94,
        "reasoning": "Matched cleanly.",
        "clarification_reason": None,
        "missing_fields": [],
        "ambiguities": [],
        "clarification_questions": [],
        "safety_notes": [],
    })


def test_parse_duration_and_retry_after_and_header_sanitization():
    assert eval_script.parse_duration_seconds("4.515s") == pytest.approx(4.515)
    assert eval_script.parse_duration_seconds("500ms") == pytest.approx(0.5)
    assert eval_script.parse_duration_seconds("20m9.6s") == pytest.approx(1209.6)
    assert eval_script.parse_duration_seconds("1h2m3s") == pytest.approx(3723.0)
    assert eval_script.parse_duration_seconds("invalid") is None

    assert eval_script.parse_retry_after_seconds("14.5") == pytest.approx(14.5)
    now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
    assert eval_script.parse_retry_after_seconds(
        "Wed, 02 Dec 2026 10:00:25 GMT",
        now=now,
    ) == pytest.approx(25.0)

    sanitized = eval_script.sanitize_response_headers({
        "Authorization": "Bearer super_secret_token",
        "x-api-key": "gsk_should_never_appear",
        "set-cookie": "session=secret",
        "Retry-After": "12",
        "X-RateLimit-Limit-Tokens": "8000",
        "X-RateLimit-Reset-Tokens": "14.2s",
    })
    assert "authorization" not in sanitized
    assert "x-api-key" not in sanitized
    assert "set-cookie" not in sanitized
    assert sanitized == {
        "retry-after": "12",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-reset-tokens": "14.2s",
    }


def test_classify_rate_limit_categories_and_bounded_backoff():
    tpm_info = eval_script.classify_rate_limit(
        status_code=429,
        headers={
            "retry-after": "14",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "120",
            "x-ratelimit-reset-tokens": "14.2s",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "985",
            "x-ratelimit-reset-requests": "20m9.6s",
        },
        body={
            "error": {
                "code": "rate_limit_exceeded",
                "message": "Rate limit reached for model on tokens per minute (TPM): Limit 8000, Used 7900, Requested 1600. Please try again in 14.2s.",
            }
        },
    )
    assert tpm_info.category == "tpm"
    assert tpm_info.is_daily_quota_exhausted is False
    assert tpm_info.retry_after_seconds == pytest.approx(14.0)
    assert tpm_info.reset_tokens_seconds == pytest.approx(14.2)
    assert tpm_info.limit_tokens == 8000

    wait_with_retry_after = eval_script.compute_retry_wait_seconds(
        tpm_info,
        attempt=0,
        max_retry_wait=65.0,
        rng=lambda a, b: 0.5,
    )
    assert wait_with_retry_after == pytest.approx(14.5)

    # Without Retry-After or reset header, bounded exponential backoff + jitter applies
    unknown_info = eval_script.classify_rate_limit(
        status_code=429,
        headers={"x-ratelimit-limit-requests": "30", "x-ratelimit-remaining-requests": "0"},
        body={"error": {"message": "Requests per minute limit reached."}},
    )
    assert unknown_info.category == "rpm"
    assert unknown_info.is_daily_quota_exhausted is False
    assert eval_script.compute_retry_wait_seconds(
        unknown_info, attempt=0, rng=lambda a, b: 0.5
    ) == pytest.approx(4.5)
    assert eval_script.compute_retry_wait_seconds(
        unknown_info, attempt=1, rng=lambda a, b: 0.5
    ) == pytest.approx(8.5)

    # Daily quota exhaustion is never retried
    daily_info = eval_script.classify_rate_limit(
        status_code=429,
        headers={"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "4h12m"},
        body={"error": {"message": "Rate limit reached on requests per day (RPD) with gsk_secret123456."}},
    )
    assert daily_info.category == "daily_quota"
    assert daily_info.is_daily_quota_exhausted is True
    assert "gsk_secret123456" not in (daily_info.safe_message or "")
    assert eval_script.compute_retry_wait_seconds(daily_info, attempt=0) is None


def test_transient_rate_limit_retries_with_retry_after_and_succeeds(monkeypatch):
    sleeps: list[float] = []
    rate_err = _make_fake_rate_limit_error(
        headers={
            "retry-after": "3",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-reset-tokens": "3.0s",
            "authorization": "Bearer must_not_leak",
        },
        body={"error": {"message": "TPM limit reached"}},
    )
    ok_json = _valid_routing_completion_json()
    ok_raw = MagicMock()
    ok_raw.headers = {"x-ratelimit-remaining-tokens": "6200"}
    ok_raw.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=ok_json))],
        usage=SimpleNamespace(prompt_tokens=1500, completion_tokens=120, total_tokens=1620),
    )

    mock_with_raw = MagicMock()
    mock_with_raw.create.side_effect = [rate_err, ok_raw]
    mock_eval_client = MagicMock()
    mock_eval_client.chat.completions.with_raw_response = mock_with_raw
    monkeypatch.setattr(groq_service.client, "with_options", lambda **kw: mock_eval_client)
    monkeypatch.setattr(eval_script.random, "uniform", lambda a, b: 0.5)

    case = eval_script.build_eval_cases()[0]
    outcome = eval_script.evaluate_single_case(
        case,
        max_retries=2,
        max_retry_wait=65.0,
        sleep_fn=sleeps.append,
    )

    assert outcome.overall_ok is True
    assert outcome.attempts == 2
    assert sleeps == [pytest.approx(3.5)]
    assert len(outcome.rate_limit_events) == 1
    assert outcome.rate_limit_events[0]["category"] == "tpm"
    assert "authorization" not in outcome.rate_limit_events[0]["sanitized_headers"]
    assert outcome.token_usage == {"prompt_tokens": 1500, "completion_tokens": 120, "total_tokens": 1620}


def test_daily_quota_stops_promptly_without_retry_and_marks_incomplete(monkeypatch):
    sleeps: list[float] = []
    daily_err = _make_fake_rate_limit_error(
        headers={
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "5h30m",
        },
        body={"error": {"message": "Rate limit reached on tokens per day (TPD)."}},
    )
    mock_with_raw = MagicMock()
    mock_with_raw.create.side_effect = daily_err
    mock_eval_client = MagicMock()
    mock_eval_client.chat.completions.with_raw_response = mock_with_raw
    monkeypatch.setattr(groq_service.client, "with_options", lambda **kw: mock_eval_client)

    summary = eval_script.run_evaluation(
        delay_seconds=1.0,
        max_retries=3,
        max_retry_wait=65.0,
        offset=0,
        limit=5,
        json_out=True,
        sleep_fn=sleeps.append,
    )

    # Stopped immediately on first request without sleeping/retrying or continuing to remaining cases.
    assert sleeps == []
    assert mock_with_raw.create.call_count == 1
    assert summary["run_status"] == "aborted_daily_quota"
    assert summary["target_evaluation_valid"] is False
    assert summary["attempted_requests"] == 1
    assert summary["unattempted_requests"] == 4
    assert summary["overall_passed"] == 0
    assert summary["rate_limit_error_count"] == 1
    assert len(summary["failed_cases"]) == 1
    assert summary["failed_cases"][0]["attempts"] == 1
    assert summary["failed_cases"][0]["error_type"] == "RateLimitError"


def test_max_retries_exhausted_aborts_cleanly_and_preserves_failure(monkeypatch):
    sleeps: list[float] = []
    tpm_err = _make_fake_rate_limit_error(
        headers={"retry-after": "2", "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "0"},
        body={"error": {"message": "Tokens per minute (TPM) exceeded."}},
    )
    mock_with_raw = MagicMock()
    mock_with_raw.create.side_effect = tpm_err
    mock_eval_client = MagicMock()
    mock_eval_client.chat.completions.with_raw_response = mock_with_raw
    monkeypatch.setattr(groq_service.client, "with_options", lambda **kw: mock_eval_client)
    monkeypatch.setattr(eval_script.random, "uniform", lambda a, b: 0.25)

    summary = eval_script.run_evaluation(
        delay_seconds=16.0,
        max_retries=2,
        max_retry_wait=65.0,
        offset=0,
        limit=5,
        json_out=True,
        sleep_fn=sleeps.append,
    )

    # 1 initial + 2 retries = 3 total attempts; stopped cleanly rather than calling remaining 4 cases.
    assert mock_with_raw.create.call_count == 3
    assert sleeps == [pytest.approx(2.25), pytest.approx(2.25)]
    assert summary["run_status"] == "aborted_rate_limit"
    assert summary["target_evaluation_valid"] is False
    assert summary["attempted_requests"] == 1
    assert summary["unattempted_requests"] == 4
    assert summary["rate_limit_error_count"] == 1
    assert summary["failed_cases"][0]["attempts"] == 3


def test_partial_batch_never_marked_as_complete_dataset(monkeypatch):
    cases = eval_script.build_eval_cases()
    assert len(cases) == 40
    by_lang = {}
    for c in cases:
        by_lang[c.language_style] = by_lang.get(c.language_style, 0) + 1
    for style, count in by_lang.items():
        assert count >= 5, f"{style} should have >= 5 evaluation cases"

    ok_raw = MagicMock()
    ok_raw.headers = {"x-ratelimit-remaining-tokens": "6200"}
    ok_raw.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=_valid_routing_completion_json()))],
        usage=SimpleNamespace(prompt_tokens=1500, completion_tokens=120, total_tokens=1620),
    )
    mock_with_raw = MagicMock()
    mock_with_raw.create.return_value = ok_raw
    mock_eval_client = MagicMock()
    mock_eval_client.chat.completions.with_raw_response = mock_with_raw
    monkeypatch.setattr(groq_service.client, "with_options", lambda **kw: mock_eval_client)

    summary = eval_script.run_evaluation(
        delay_seconds=0.0,
        max_retries=1,
        max_retry_wait=10.0,
        offset=0,
        limit=1,
        json_out=True,
    )
    assert summary["run_status"] == "completed_partial_slice"
    assert summary["target_evaluation_valid"] is False
    assert summary["accuracy_by_language"]["en"]["target_met"] is False
    assert summary["attempted_requests"] == 1
    assert summary["total_dataset_cases"] == 40
