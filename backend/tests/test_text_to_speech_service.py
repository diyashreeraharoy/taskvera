"""Mocked tests for TaskVera's multilingual Text-to-Speech service."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError
import pytest

from app.services import text_to_speech_service
from app.services.text_to_speech_service import (
    DEFAULT_TTS_VOICES,
    MAX_TTS_AUDIO_BYTES,
    MAX_TTS_SPEED,
    MAX_TTS_TEXT_LENGTH,
    MIN_TTS_SPEED,
    EdgeTTSProvider,
    SensitiveSpeechBlockedError,
    TTSPlaybackOutcome,
    TTSRequest,
    TTSResult,
    TTSServiceError,
    list_supported_tts_voices,
    resolve_tts_voice,
    synthesize_speech,
    synthesize_speech_async,
    synthesize_speech_safe,
)


FAKE_ID3_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x64" + b"\x00" * 64
FAKE_MPEG_SYNC_MP3 = b"\xff\xfb\x90\x64" + b"\x11" * 48


class _FakeSuccessTTSProvider:
    provider_name = "fake_tts"

    def __init__(self, audio_bytes: bytes = FAKE_ID3_MP3) -> None:
        self.audio_bytes = audio_bytes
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
            "timeout_seconds": timeout_seconds,
        })
        return self.audio_bytes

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


class _FakeErrorTTSProvider:
    provider_name = "fake_error_tts"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.call_count = 0

    def synthesize(self, **kwargs) -> bytes:
        self.call_count += 1
        raise self.exc

    async def synthesize_async(self, **kwargs) -> bytes:
        return self.synthesize(**kwargs)


def _run_immediate_coro(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Expected non-blocking coroutine to complete immediately.")


def test_supported_voices_and_resolution():
    all_voices = list_supported_tts_voices()
    assert len(all_voices) >= 6
    assert set(DEFAULT_TTS_VOICES.keys()) == {"en", "hi", "bn"}

    en_voices = list_supported_tts_voices("en")
    hi_voices = list_supported_tts_voices("hi")
    bn_voices = list_supported_tts_voices("bn")
    assert all(v.language == "en" for v in en_voices)
    assert all(v.language == "hi" for v in hi_voices)
    assert all(v.language == "bn" for v in bn_voices)

    assert resolve_tts_voice("en") == ("en", DEFAULT_TTS_VOICES["en"])
    assert resolve_tts_voice("hi") == ("hi", "hi-IN-SwaraNeural")
    assert resolve_tts_voice("bn", "bn-IN-BashkarNeural") == ("bn", "bn-IN-BashkarNeural")

    # Regional tags (e.g. hi-IN), cross-language mismatch, and unsupported voices rejected
    with pytest.raises(ValueError, match="Unsupported language"):
        resolve_tts_voice("hi-IN")
    with pytest.raises(ValueError, match="not 'bn'"):
        resolve_tts_voice("bn", "hi-IN-SwaraNeural")
    with pytest.raises(ValueError, match="not supported"):
        resolve_tts_voice("en", "unknown-evil-voice")


@pytest.mark.parametrize("bad_lang", ["", "   ", "fr", "es", "de", "123", "en\x00"])
def test_invalid_languages_rejected(bad_lang: str):
    with pytest.raises((ValidationError, ValueError)):
        TTSRequest(text="Hello world", language=bad_lang)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_speed", [True, False, "1.0", 0.5, 1.51, float("nan"), float("inf")])
def test_invalid_speeds_rejected(bad_speed):
    with pytest.raises((ValidationError, ValueError)):
        TTSRequest(text="Hello world", language="en", speed=bad_speed)


def test_valid_speed_boundaries_and_text_bounds():
    req_min = TTSRequest(text="  **Hello** world!  ", language="en", speed=MIN_TTS_SPEED)
    req_max = TTSRequest(text="नमस्ते", language="hi", speed=MAX_TTS_SPEED)
    assert req_min.speed == 0.75
    assert req_max.speed == 1.50

    # Exact max text length accepted
    max_text = "A" * MAX_TTS_TEXT_LENGTH
    assert TTSRequest(text=max_text, language="en").text == max_text

    # Oversized text rejected cleanly without truncation
    with pytest.raises((ValidationError, ValueError)):
        TTSRequest(text="A" * (MAX_TTS_TEXT_LENGTH + 1), language="en")

    with pytest.raises((ValidationError, ValueError)):
        TTSRequest(text="Hello\x00world", language="en")

    with pytest.raises((ValidationError, ValueError)):
        TTSRequest(text="   \n\t   ", language="en")


@pytest.mark.parametrize(
    ("lang", "text", "expected_voice"),
    [
        ("en", "Here is your [inbox summary](https://example.com) awaiting approval.", "en-US-AriaNeural"),
        ("hi", "आपकी कल की मीटिंग तैयार है। कृपया समीक्षा करें।", "hi-IN-SwaraNeural"),
        ("bn", "আপনার ক্যালেন্ডার প্রস্তাব প্রস্তুত। অনুগ্রহ করে পর্যালোচনা করুন।", "bn-IN-TanishaaNeural"),
    ],
)
def test_synthesize_speech_multilingual_mocked(lang: str, text: str, expected_voice: str):
    provider = _FakeSuccessTTSProvider(audio_bytes=FAKE_MPEG_SYNC_MP3)
    res = synthesize_speech(text, language=lang, provider=provider)

    assert isinstance(res, TTSResult)
    assert res.provider == "fake_tts"
    assert res.language == lang
    assert res.voice == expected_voice
    assert res.audio_format == "mp3"
    assert res.mime_type == "audio/mpeg"
    assert res.audio_bytes == FAKE_MPEG_SYNC_MP3
    assert res.audio_size_bytes == len(FAKE_MPEG_SYNC_MP3)
    assert res.stored_on_disk is False
    assert len(provider.calls) == 1
    assert "https://example.com" not in provider.calls[0]["text"]


@pytest.mark.parametrize(
    "secret_text",
    [
        "Your OTP is 482910",
        "Your password is: superSecret99",
        "आपका पासवर्ड: MySecret123",
        "আপনার ওটিপি হলো: 991234",
        "Token sk-abcdefghijklmnopqrstuvwxyz123456 leaked",
        "Authorization gsk_live1234567890abcdef",
        "Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456.sig1234",
        "Summary: [Sensitive content withheld for privacy.]",
    ],
)
def test_sensitive_content_never_spoken_aloud(secret_text: str):
    provider = _FakeSuccessTTSProvider()
    with pytest.raises(SensitiveSpeechBlockedError):
        synthesize_speech(secret_text, language="en", provider=provider)
    assert provider.calls == []

    # Safe wrapper falls back gracefully with no audio
    outcome = synthesize_speech_safe(secret_text, language="en", provider=provider)
    assert isinstance(outcome, TTSPlaybackOutcome)
    assert outcome.status == "skipped_sensitive_content"
    assert outcome.audio_bytes is None
    assert outcome.text_fallback_available is True
    assert provider.calls == []


def test_harmless_safety_reminder_is_spoken_while_protected_secrets_always_blocked():
    provider = _FakeSuccessTTSProvider()
    res = synthesize_speech(
        "Never share your password with anyone.",
        language="en",
        provider=provider,
    )
    assert res.audio_bytes == FAKE_ID3_MP3

    # Even with allow_sensitive_speech=True, explicit protected secrets & raw tokens remain blocked
    provider2 = _FakeSuccessTTSProvider()
    with pytest.raises(SensitiveSpeechBlockedError):
        synthesize_speech(
            "My vault secret is Aadhaar99887766",
            language="en",
            allow_sensitive_speech=True,
            protected_secrets=("Aadhaar99887766",),
            provider=provider2,
        )
    assert provider2.calls == []


def test_safe_fallback_mute_disabled_long_text_and_provider_failures():
    provider = _FakeSuccessTTSProvider()

    muted_out = synthesize_speech_safe(
        "Hello user",
        language="en",
        muted=True,
        provider=provider,
    )
    assert muted_out.status == "skipped_muted"
    assert muted_out.audio_bytes is None
    assert muted_out.text_fallback_available is True
    assert provider.calls == []

    disabled_out = synthesize_speech_safe(
        "Hello user",
        language="en",
        speaking_enabled=False,
        provider=provider,
    )
    assert disabled_out.status == "skipped_disabled"
    assert disabled_out.audio_bytes is None
    assert provider.calls == []

    too_long_out = synthesize_speech_safe(
        "A" * (MAX_TTS_TEXT_LENGTH + 50),
        language="en",
        provider=provider,
    )
    assert too_long_out.status == "skipped_text_too_long"
    assert too_long_out.audio_bytes is None
    assert provider.calls == []

    err_provider = _FakeErrorTTSProvider(TTSServiceError("Timeout reached."))
    fallback_out = synthesize_speech_safe(
        "Hello user",
        language="en",
        provider=err_provider,
    )
    assert fallback_out.status == "unavailable_fallback"
    assert fallback_out.audio_bytes is None
    assert fallback_out.text_fallback_available is True
    assert err_provider.call_count == 1  # No retry loop


def test_edge_tts_provider_disables_auto_retries_and_validates_audio(caplog):
    init_kwargs: list[dict] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str = "", **kwargs) -> None:
            init_kwargs.append({"text": text, "voice": voice, **kwargs})

        def stream_sync(self):
            yield {"type": "WordBoundary", "text": "Hello"}
            yield {"type": "audio", "data": FAKE_ID3_MP3}

    with (
        caplog.at_level(logging.DEBUG),
        patch("app.services.text_to_speech_service.edge_tts.Communicate", FakeCommunicate),
    ):
        res = synthesize_speech(
            "Hello secret phrase check",
            language="en",
            speed=1.25,
            timeout_seconds=8.0,
            provider=EdgeTTSProvider(),
        )

    assert len(init_kwargs) == 1
    assert init_kwargs[0]["max_retries"] == 0
    assert init_kwargs[0]["rate"] == "+25%"
    assert init_kwargs[0]["voice"] == "en-US-AriaNeural"
    assert res.audio_bytes == FAKE_ID3_MP3
    assert "Hello secret phrase check" not in caplog.text

    # Corrupt non-MP3 bytes rejected safely
    class BadBytesCommunicate:
        def __init__(self, text: str, voice: str = "", **kwargs) -> None:
            pass

        def stream_sync(self):
            yield {"type": "audio", "data": b"<html>403 forbidden</html>"}

    with (
        patch("app.services.text_to_speech_service.edge_tts.Communicate", BadBytesCommunicate),
        pytest.raises(TTSServiceError, match="empty or invalid audio"),
    ):
        synthesize_speech("Hello", language="en", provider=EdgeTTSProvider())


def test_sync_and_async_tts_extra_field_and_immutability_guards():
    with pytest.raises(ValidationError):
        TTSRequest(text="Hi", language="en", extra_field="bad")  # type: ignore[call-arg]

    provider = _FakeSuccessTTSProvider()
    outcome = synthesize_speech_safe("नमस्ते", language="hi", provider=provider)
    assert outcome.status == "synthesized"
    assert outcome.audio_size_bytes == len(FAKE_ID3_MP3)

    with pytest.raises((TypeError, ValidationError, ValueError)):
        outcome.status = "skipped_muted"  # type: ignore[misc]

    # Async entry works directly too (verified without OS socketpair dependency)
    async_res = _run_immediate_coro(
        synthesize_speech_async("স্বাগতম", language="bn", provider=provider)
    )
    assert async_res.language == "bn"
    assert async_res.audio_bytes == FAKE_ID3_MP3


@pytest.mark.parametrize(
    "blocked_text",
    [
        "Your OTP is 482910",
        "Your **OTP** is **482910**",
        "My PIN code is 1234",
        "MPIN: 5678",
        "TPIN=9988",
        "Your CVV is 741",
        "Your password is: superSecret99",
        "passcode=998877",
        "आपका ओटीपी 482910 है",
        "मेरा पिन नंबर है 4567",
        "আপনার ওটিপি হলো: 991234",
        "আপনার পিন নম্বর হলো 1234",
        "Token sk-abcdefghijklmnopqrstuvwxyz123456",
        "Authorization Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456.sig1234",
        "Summary: [Sensitive content withheld for privacy.]",
        "[Sensitive content withheld for privacy.] Your summary follows.",
    ],
)
def test_allow_sensitive_speech_cannot_bypass_credential_or_withheld_blocking(
    blocked_text: str,
):
    provider = _FakeSuccessTTSProvider()
    with pytest.raises(SensitiveSpeechBlockedError):
        synthesize_speech(
            blocked_text,
            language="en",
            allow_sensitive_speech=True,
            provider=provider,
        )
    assert provider.calls == []

    outcome = synthesize_speech_safe(
        blocked_text,
        language="en",
        allow_sensitive_speech=True,
        provider=provider,
    )
    assert outcome.status == "skipped_sensitive_content"
    assert outcome.audio_bytes is None
    assert outcome.text_fallback_available is True
    assert provider.calls == []


def test_case_altered_protected_vault_secrets_blocked_and_ordinary_sensitive_option_preserved():
    provider = _FakeSuccessTTSProvider()

    # Case-altered and Markdown-wrapped protected Vault secrets remain blocked even with allow_sensitive_speech=True
    for leaked_variant in (
        "Reference value abcde1234f",
        "Reference value AbCdE1234f",
        "Reference value `AbCdE`1234F",
    ):
        with pytest.raises(SensitiveSpeechBlockedError):
            synthesize_speech(
                leaked_variant,
                language="en",
                allow_sensitive_speech=True,
                protected_secrets=("ABCDE1234F",),
                provider=provider,
            )
    assert provider.calls == []

    # Ordinary caller-flagged non-credential sensitive summary is blocked by default
    # and allowed when user explicitly permits ordinary sensitive playback.
    ordinary_summary = "Your electricity bill due date is Dec 15 for INR 1200."
    default_out = synthesize_speech_safe(
        ordinary_summary,
        language="en",
        contains_sensitive_data=True,
        provider=provider,
    )
    assert default_out.status == "skipped_sensitive_content"
    assert default_out.audio_bytes is None
    assert provider.calls == []

    opted_in_out = synthesize_speech_safe(
        ordinary_summary,
        language="en",
        contains_sensitive_data=True,
        allow_sensitive_speech=True,
        provider=provider,
    )
    assert opted_in_out.status == "synthesized"
    assert opted_in_out.audio_bytes == FAKE_ID3_MP3
    assert len(provider.calls) == 1

    # Strict boolean enforcement on allow_sensitive_speech & contains_sensitive_data
    with pytest.raises(ValueError, match="booleans"):
        synthesize_speech_safe(
            ordinary_summary,
            language="en",
            allow_sensitive_speech="true",  # type: ignore[arg-type]
            provider=provider,
        )
