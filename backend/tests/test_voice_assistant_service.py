"""Mocked end-to-end integration tests for Voice Assistant orchestration (Person 2)."""

from __future__ import annotations

import json
from unittest.mock import patch

from pydantic import ValidationError
import pytest

from app.services.central_assistant_service import AssistantExecutionContext
from app.services.voice_assistant_service import (
    VoiceAssistantResponse,
    VoiceAssistantTurnRequest,
    VoiceTranscriptDraft,
    get_voice_assistant_capabilities,
    handle_voice_assistant_turn,
    handle_voice_assistant_turn_async,
    transcribe_voice_draft,
)


FAKE_WAV_BYTES = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + b"\x00" * 32
FAKE_MP3_BYTES = b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x64" + b"\x00" * 64


class _MockTTSProvider:
    provider_name = "mock_edge_tts"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict] = []

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        self.calls.append({
            "text": text,
            "language": language,
            "voice": voice,
            "speed": speed,
        })
        if self.fail:
            from app.services.text_to_speech_service import TTSServiceError

            raise TTSServiceError("Simulated TTS outage.")
        return FAKE_MP3_BYTES

    async def synthesize_async(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        return self.synthesize(
            text=text,
            language=language,
            voice=voice,
            speed=speed,
            timeout_seconds=timeout_seconds,
        )


def _run_immediate_coro(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Expected non-blocking coroutine to complete immediately.")


def _router_json(**overrides) -> str:
    payload = {
        "primary_intent": "calendar",
        "target_modules": ["calendar"],
        "module_intents": [
            {
                "module": "calendar",
                "sub_intent": "schedule_event",
                "confidence": 0.95,
                "reason": "Schedule event.",
                "missing_parameters": [],
            }
        ],
        "is_multi_module": False,
        "requires_clarification": False,
        "confidence": 0.95,
        "reasoning": "Routed cleanly.",
        "clarification_reason": None,
        "missing_fields": [],
        "ambiguities": [],
        "clarification_questions": [],
        "safety_notes": [],
    }
    payload.update(overrides)
    return json.dumps(payload)


def _calendar_ai_json() -> str:
    return json.dumps({
        "is_calendar_candidate": True,
        "confidence": 0.95,
        "title": "Project Sync",
        "start_date": "2026-12-02",
        "start_time": "10:00",
        "end_time": "11:00",
        "timezone": "Asia/Kolkata",
        "location": None,
        "description": "Team sync.",
        "participants": ["alex@example.com"],
        "is_all_day": False,
        "missing_fields": [],
        "ambiguities": [],
        "notes": "Schedule sync.",
    })


def test_capabilities_metadata_and_schema_security_boundaries():
    caps = get_voice_assistant_capabilities()
    assert caps["supported_languages"] == ["en", "hi", "bn"]
    assert caps["safety_guarantees"]["voice_transcript_is_approval"] is False
    assert caps["safety_guarantees"]["voice_output_is_confirmation"] is False
    assert caps["safety_guarantees"]["requires_explicit_user_approval"] is True
    assert caps["safety_guarantees"]["auto_execute_allowed"] is False

    # Client request CANNOT smuggle stt_detected_language or execution_context
    with pytest.raises(ValidationError):
        VoiceAssistantTurnRequest(
            user_message="Hello",
            stt_detected_language="hi",  # type: ignore[call-arg]
        )

    # Strict booleans block string "false" coercion on muted
    with pytest.raises(ValidationError):
        VoiceAssistantTurnRequest(
            user_message="Hello",
            muted="false",  # type: ignore[arg-type]
        )

    # Unsupported tts_voice rejected before external calls
    with pytest.raises(ValidationError):
        VoiceAssistantTurnRequest(
            user_message="Hello",
            tts_voice="malicious-voice",
        )


def test_transcribe_voice_draft_returns_editable_non_authorizing_draft():
    fake_stt = {
        "text": "Haan kal subah 10 baje meeting fix karo aur approve kar do",
        "detected_language": "hi",
        "requested_language": None,
        "language_detection_mode": "auto",
        "model": "whisper-large-v3-turbo",
        "filename": "voice_note.wav",
        "audio_format": ".wav",
        "audio_size_bytes": len(FAKE_WAV_BYTES),
        "translated": False,
        "provider_metadata": {},
        "transcript_only": True,
        "requires_user_review": True,
        "is_user_approval": False,
        "auto_execute_allowed": False,
        "action_authorized": False,
    }
    with patch("app.services.voice_assistant_service.transcribe_audio", return_value=fake_stt):
        draft = transcribe_voice_draft(FAKE_WAV_BYTES, "voice_note.wav")

    assert isinstance(draft, VoiceTranscriptDraft)
    assert draft.normalized_supported_language == "hi"
    assert draft.editable is True
    assert draft.requires_user_review is True
    assert draft.is_user_approval is False
    assert draft.auto_execute_allowed is False
    assert draft.action_authorized is False
    assert draft.stored_on_disk is False


def test_full_audio_voice_turn_hindi_end_to_end_never_auto_executes():
    fake_stt = {
        "text": "कल सुबह 10 बजे Project Sync मीटिंग तय करें, हाँ अभी भेज दो।",
        "detected_language": "hi",
        "requested_language": None,
        "language_detection_mode": "auto",
        "model": "whisper-large-v3-turbo",
        "filename": "hindi_cmd.wav",
        "audio_format": ".wav",
        "audio_size_bytes": len(FAKE_WAV_BYTES),
        "translated": False,
        "provider_metadata": {},
        "transcript_only": True,
        "requires_user_review": True,
        "is_user_approval": False,
        "auto_execute_allowed": False,
        "action_authorized": False,
    }
    tts_provider = _MockTTSProvider()

    with (
        patch("app.services.voice_assistant_service.transcribe_audio", return_value=fake_stt),
        patch("app.services.assistant_router_service.ask_groq", return_value=_router_json()),
        patch("app.services.calendar_extraction_service.ask_groq", return_value=_calendar_ai_json()),
    ):
        resp = handle_voice_assistant_turn(
            {
                "input_source": "audio",
                "user_timezone": "Asia/Kolkata",
                "context_metadata": {
                    "connected_modules": ["calendar"],
                    "has_calendar_access": True,
                },
                "tts_speed": 1.1,
            },
            audio_bytes=FAKE_WAV_BYTES,
            audio_filename="hindi_cmd.wav",
            tts_provider=tts_provider,
        )

    assert isinstance(resp, VoiceAssistantResponse)
    assert resp.response_language == "hi"
    assert resp.transcript is not None
    assert resp.transcript.input_source == "audio"
    assert resp.transcript.normalized_stt_language == "hi"
    assert resp.transcript.transcript_is_approval is False

    # Spoken TTS runs in resolved response_language ("hi")
    assert resp.tts.status == "synthesized"
    assert resp.tts.language == "hi"
    assert resp.tts.voice == "hi-IN-SwaraNeural"
    assert resp.tts.audio_bytes == FAKE_MP3_BYTES
    assert tts_provider.calls[0]["language"] == "hi"
    assert tts_provider.calls[0]["speed"] == 1.1

    # Explicit UI approval always remains mandatory even if transcript said "हाँ अभी भेज दो"
    assert resp.approved is False
    assert resp.auto_execute_allowed is False
    assert resp.executed is False
    assert resp.voice_input_is_approval is False
    assert resp.voice_output_is_confirmation is False
    assert resp.assistant_response.approved is False
    assert resp.assistant_response.executed is False


def test_edited_transcript_voice_turn_and_voice_language_mismatch_fallback():
    tts_provider = _MockTTSProvider()
    trusted_ctx = AssistantExecutionContext.from_trusted_backend(
        stt_detected_language="bn",
    )

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="আপনার সব কাজের জন্য স্পষ্ট অনুমোদন প্রয়োজন।",
        ),
    ):
        # Client still had an English voice cached from earlier turn while response resolved to "bn"
        resp = handle_voice_assistant_turn(
            {
                "input_source": "voice_transcript",
                "user_message": "TaskVera কিভাবে কাজ করে?",
                "tts_voice": "en-US-AriaNeural",
            },
            execution_context=trusted_ctx,
            tts_provider=tts_provider,
        )

    assert resp.response_language == "bn"
    assert resp.transcript is not None
    assert resp.transcript.input_source == "voice_transcript"
    assert resp.transcript.normalized_stt_language == "bn"
    assert resp.tts.status == "synthesized"
    assert resp.tts.language == "bn"
    assert resp.tts.voice == "bn-IN-TanishaaNeural"
    assert resp.tts.warning is not None
    assert "does not match response language 'bn'" in resp.tts.warning


def test_tts_unavailable_or_muted_always_returns_full_text_response():
    broken_tts = _MockTTSProvider(fail=True)

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="TaskVera keeps external writes blocked until you approve.",
        ),
    ):
        # Outage fallback
        fallback_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(user_message="How do approvals work?", input_source="text"),
            tts_provider=broken_tts,
        )
        # Muted turn skips provider altogether
        muted_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="How do approvals work?",
                input_source="text",
                muted=True,
            ),
            tts_provider=broken_tts,
        )

    assert fallback_resp.tts.status == "unavailable_fallback"
    assert fallback_resp.tts.audio_bytes is None
    assert fallback_resp.tts.text_fallback_available is True
    assert "approve" in fallback_resp.assistant_response.assistant_message

    assert muted_resp.tts.status == "skipped_muted"
    assert muted_resp.tts.audio_bytes is None
    assert len(broken_tts.calls) == 1  # Not called when muted


def test_voice_turn_blocks_sensitive_speech_and_rejects_plain_dict_context():
    tts_provider = _MockTTSProvider()

    # Plain dict execution_context must be rejected immediately
    with pytest.raises(ValueError, match="AssistantExecutionContext"):
        handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(user_message="Hello"),
            execution_context={"trusted_backend_context": True},  # type: ignore[arg-type]
        )

    # Sensitive withheld disclosure is never spoken aloud by TTS
    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="Your OTP is 778899 for testing.",
        ),
    ):
        async_resp = _run_immediate_coro(
            handle_voice_assistant_turn_async(
                VoiceAssistantTurnRequest(user_message="Check test"),
                tts_provider=tts_provider,
            )
        )

    assert async_resp.tts.status == "skipped_sensitive_content"
    assert async_resp.tts.audio_bytes is None
    assert tts_provider.calls == []


def test_voice_turn_vault_secret_never_spoken_and_audio_bounds_enforced():
    tts_provider = _MockTTSProvider()
    vault_ctx = AssistantExecutionContext.from_trusted_backend(
        form_authorized_answers=(
            {
                "form_field_id": "f_pan",
                "vault_field_id": "v_pan",
                "value": "ABCDE1234F",
                "source": "personal_information_vault",
                "is_sensitive": True,
                "authorized": True,
                "user_confirmed": True,
            },
        ),
    )

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="Your profile is safe and requires explicit approval.",
        ),
    ):
        resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Check my profile",
                input_source="text",
                speaking_enabled=False,
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    assert resp.tts.status == "skipped_disabled"
    assert resp.tts.audio_bytes is None
    assert tts_provider.calls == []

    # Central Assistant rejects leaked Vault secret in Q&A, AND TTS independently blocks
    # withheld markers or leaked Vault secrets if they ever reach TTS
    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="Leaked ABCDE1234F",
        ),
        pytest.raises(ValueError, match="unsafe General Q&A response"),
    ):
        handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="What is my PAN?",
                input_source="text",
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="Summary: [Sensitive content withheld for privacy.]",
        ),
    ):
        redacted_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Summarize sensitive message",
                input_source="text",
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    assert redacted_resp.tts.status == "skipped_sensitive_content"
    assert redacted_resp.tts.audio_bytes is None
    assert tts_provider.calls == []

    # Direct defense-in-depth: even if assistant_response contained raw Vault secret, TTS blocks it
    mock_leaked_resp = redacted_resp.assistant_response.model_copy(
        update={"assistant_message": "Your code is ABCDE1234F"}
    )
    with patch(
        "app.services.voice_assistant_service.handle_assistant_request",
        return_value=mock_leaked_resp,
    ):
        blocked_raw_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Say code",
                input_source="text",
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    assert blocked_raw_resp.tts.status == "skipped_sensitive_content"
    assert blocked_raw_resp.tts.audio_bytes is None
    assert tts_provider.calls == []

    # Oversized STT transcript (>5000 chars) rejected cleanly before Groq routing
    oversized_stt = {
        "text": "x" * 5001,
        "detected_language": "en",
        "requested_language": None,
        "language_detection_mode": "auto",
        "model": "whisper-large-v3-turbo",
        "filename": "long.wav",
        "audio_format": ".wav",
        "audio_size_bytes": len(FAKE_WAV_BYTES),
        "translated": False,
        "provider_metadata": {},
        "transcript_only": True,
        "requires_user_review": True,
        "is_user_approval": False,
        "auto_execute_allowed": False,
        "action_authorized": False,
    }
    with (
        patch("app.services.voice_assistant_service.transcribe_audio", return_value=oversized_stt),
        pytest.raises(ValueError, match="maximum assistant length"),
    ):
        handle_voice_assistant_turn(
            {"input_source": "audio"},
            audio_bytes=FAKE_WAV_BYTES,
            audio_filename="long.wav",
            tts_provider=tts_provider,
        )

    # Unsupported STT detected language ("es") normalizes safely to None & falls back to "en"
    es_stt = {
        **oversized_stt,
        "text": "Summarize my inbox",
        "detected_language": "es",
    }
    with (
        patch("app.services.voice_assistant_service.transcribe_audio", return_value=es_stt),
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="mail",
                target_modules=["mail"],
                module_intents=[],
            ),
        ),
    ):
        es_resp = handle_voice_assistant_turn(
            {"input_source": "audio"},
            audio_bytes=FAKE_WAV_BYTES,
            audio_filename="es.wav",
            tts_provider=tts_provider,
        )

    assert es_resp.transcript is not None
    assert es_resp.transcript.stt_detected_language == "es"
    assert es_resp.transcript.normalized_stt_language is None
    assert es_resp.response_language == "en"
    assert es_resp.tts.language == "en"
    assert es_resp.tts.status == "synthesized"


@pytest.mark.parametrize(
    "sensitive_message",
    [
        "Your OTP is 482910.",
        "Your PIN code is 1234 and password is: secretVal99.",
        "আপনার ওটিপি হলো: 991234",
        "Summary: [Sensitive content withheld for privacy.]",
    ],
)
def test_client_allow_sensitive_speech_cannot_bypass_voice_tts_protections(
    sensitive_message: str,
):
    tts_provider = _MockTTSProvider()

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value=sensitive_message,
        ),
    ):
        resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Read my response",
                input_source="text",
                allow_sensitive_speech=True,
            ),
            tts_provider=tts_provider,
        )

    assert resp.tts.status == "skipped_sensitive_content"
    assert resp.tts.audio_bytes is None
    assert resp.tts.text_fallback_available is True
    assert tts_provider.calls == []


def test_case_altered_vault_secret_and_allow_sensitive_speech_blocked_end_to_end():
    tts_provider = _MockTTSProvider()
    vault_ctx = AssistantExecutionContext.from_trusted_backend(
        form_authorized_answers=(
            {
                "form_field_id": "f_pan",
                "vault_field_id": "v_pan",
                "value": "ABCDE1234F",
                "source": "personal_information_vault",
                "is_sensitive": True,
                "authorized": True,
                "user_confirmed": True,
            },
        ),
    )

    with (
        patch(
            "app.services.assistant_router_service.ask_groq",
            return_value=_router_json(
                primary_intent="general_qna",
                target_modules=[],
                module_intents=[],
            ),
        ),
        patch(
            "app.services.central_assistant_service.ask_groq",
            return_value="Your profile awaits explicit approval.",
        ),
    ):
        baseline_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Check profile status",
                input_source="text",
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    assert baseline_resp.tts.status == "synthesized"
    assert len(tts_provider.calls) == 1

    # Even if an upstream assistant message contained a lowercase Vault secret echo AND
    # client set allow_sensitive_speech=True, TTS blocks playback case-insensitively.
    leaked_case_resp = baseline_resp.assistant_response.model_copy(
        update={"assistant_message": "Reference abcde1234f prepared."}
    )
    with patch(
        "app.services.voice_assistant_service.handle_assistant_request",
        return_value=leaked_case_resp,
    ):
        blocked_resp = handle_voice_assistant_turn(
            VoiceAssistantTurnRequest(
                user_message="Read reference",
                input_source="text",
                allow_sensitive_speech=True,
            ),
            execution_context=vault_ctx,
            tts_provider=tts_provider,
        )

    assert blocked_resp.tts.status == "skipped_sensitive_content"
    assert blocked_resp.tts.audio_bytes is None
    assert len(tts_provider.calls) == 1  # No additional TTS call attempted
