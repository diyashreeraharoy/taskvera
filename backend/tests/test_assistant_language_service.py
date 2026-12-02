from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from groq.types.audio import Transcription
from pydantic import ValidationError

from app.services import groq_service
from app.services.assistant_language_service import (
    DEFAULT_RESPONSE_LANGUAGE,
    MAX_STT_LANGUAGE_TAG_LENGTH,
    MIN_MIXED_INDIC_ALPHA_CHARS,
    MIN_MIXED_INDIC_RATIO,
    MIN_PURE_INDIC_ALPHA_CHARS,
    SUPPORTED_LANGUAGES,
    InputLanguageResolution,
    LanguagePreferencesResolution,
    ScriptDetectionResult,
    detect_unicode_script,
    normalize_stt_detected_language,
    resolve_input_language,
    resolve_language_context,
    resolve_response_language,
    validate_stt_detected_language_tag,
    validate_supported_language,
)
from app.services.assistant_schemas import AssistantUserRequest
from app.services.central_assistant_service import (
    AssistantExecutionContext,
    handle_assistant_request,
    resolve_assistant_language_preferences,
)
from app.services.speech_to_text_service import transcribe_audio


_EXACT_32_CHAR_TAG = "englishsubtagx-" + "a" * 8 + "-" + "b" * 8


def test_supported_language_constants_and_validation():
    assert SUPPORTED_LANGUAGES == ("en", "hi", "bn")
    assert DEFAULT_RESPONSE_LANGUAGE == "en"
    assert MAX_STT_LANGUAGE_TAG_LENGTH == 32
    assert MIN_PURE_INDIC_ALPHA_CHARS == 2
    assert MIN_MIXED_INDIC_ALPHA_CHARS == 5
    assert MIN_MIXED_INDIC_RATIO == pytest.approx(0.30)

    assert validate_supported_language(None) is None
    assert validate_supported_language("en") == "en"
    assert validate_supported_language(" HI ") == "hi"
    assert validate_supported_language("Bn") == "bn"


@pytest.mark.parametrize(
    "bad_code",
    [
        "fr",
        "es",
        "de",
        "ur",
        "ta",
        "english",
        "hindi",
        "bengali",
        "hinglish",
        "banglish",
        "en-US",
        "",
        "   ",
        "en\x00",
        "hi\n",
        123,
        True,
        {},
    ],
)
def test_invalid_language_codes_rejected(bad_code):
    with pytest.raises(ValueError):
        validate_supported_language(bad_code)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_stt_tag",
    [
        "",
        "   ",
        "en\x00",
        "en\n",
        "en\nus",
        "my secret password is 123",
        "secret password leaked",
        "123",
        "x",
        "en-",
        "-en",
        "en--us",
        "en_us_",
        "hinglish!",
        "x" * 33,
        "x" * 51,
        99,
        False,
    ],
)
def test_invalid_stt_detected_language_tag_rejected(bad_stt_tag):
    with pytest.raises(ValueError):
        validate_stt_detected_language_tag(bad_stt_tag)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw_tag", "expected_validated", "expected_normalized"),
    [
        (None, None, None),
        (" EN ", "en", "en"),
        ("en-US", "en-us", "en"),
        ("en_GB", "en_gb", "en"),
        ("hi-IN", "hi-in", "hi"),
        ("bn-BD", "bn-bd", "bn"),
        ("bn_IN", "bn_in", "bn"),
        ("Hindi", "hindi", "hi"),
        ("Bengali", "bengali", "bn"),
        ("Bangla", "bangla", "bn"),
        ("English", "english", "en"),
        ("fr", "fr", None),
        ("french", "french", None),
        ("fr-CA", "fr-ca", None),
        ("ur-PK", "ur-pk", None),
        ("es-ES", "es-es", None),
        (_EXACT_32_CHAR_TAG, _EXACT_32_CHAR_TAG, None),
    ],
)
def test_stt_tag_boundary_and_regional_normalization(
    raw_tag, expected_validated, expected_normalized
):
    assert validate_stt_detected_language_tag(raw_tag) == expected_validated
    assert normalize_stt_detected_language(raw_tag) == expected_normalized


def test_english_script_detection_reports_latin_and_honest_uncertainty():
    script = detect_unicode_script("Schedule a team sync tomorrow at 10 AM.")

    assert script.primary_script == "latin"
    assert script.scripts_present == ("latin",)
    assert script.is_mixed_script is False
    assert script.mixed_script_pair is None
    assert script.latin_char_count > 0
    assert script.devanagari_char_count == 0
    assert script.bengali_char_count == 0
    # Unicode Latin script alone cannot distinguish English from Romanized Hinglish/Banglish.
    assert script.reliable_language is None
    assert script.is_uncertain is True


def test_hindi_devanagari_script_detection():
    text = "कल सुबह दस बजे मीटिंग शेड्यूल करें और बिजली का बिल जांचें।"
    script = detect_unicode_script(text)

    assert script.primary_script == "devanagari"
    assert script.scripts_present == ("devanagari",)
    assert script.is_mixed_script is False
    assert script.devanagari_char_count > 0
    assert script.bengali_char_count == 0
    assert script.latin_char_count == 0
    assert script.reliable_language == "hi"
    assert script.is_uncertain is False

    resolved = resolve_input_language(text)
    assert resolved.resolved_language == "hi"
    assert resolved.resolution_source == "unicode_script"
    assert resolved.is_uncertain is False


def test_bengali_script_detection():
    text = "আগামীকাল সকাল দশটায় মিটিং নির্ধারণ করুন এবং বিদ্যুৎ বিল দেখুন।"
    script = detect_unicode_script(text)

    assert script.primary_script == "bengali"
    assert script.scripts_present == ("bengali",)
    assert script.is_mixed_script is False
    assert script.bengali_char_count > 0
    assert script.devanagari_char_count == 0
    assert script.latin_char_count == 0
    assert script.reliable_language == "bn"
    assert script.is_uncertain is False

    resolved = resolve_input_language(text)
    assert resolved.resolved_language == "bn"
    assert resolved.resolution_source == "unicode_script"
    assert resolved.is_uncertain is False


def test_unicode_script_alphabetic_thresholds_and_combining_marks():
    # Single Indic base letter + combining vowel matra counts as ONLY 1 alphabetic char.
    res_hi_1 = detect_unicode_script("क\u093e")
    assert res_hi_1.devanagari_char_count == 1
    assert res_hi_1.latin_char_count == 0
    assert res_hi_1.reliable_language is None
    assert res_hi_1.is_uncertain is True

    res_bn_1 = detect_unicode_script("ক\u09be")
    assert res_bn_1.bengali_char_count == 1
    assert res_bn_1.latin_char_count == 0
    assert res_bn_1.reliable_language is None
    assert res_bn_1.is_uncertain is True

    # Two alphabetic Indic chars resolve reliably for pure Indic text.
    res_hi_2 = detect_unicode_script("कल")
    assert res_hi_2.devanagari_char_count == 2
    assert res_hi_2.reliable_language == "hi"
    assert res_hi_2.is_uncertain is False

    res_bn_2 = detect_unicode_script("আমি")
    assert res_bn_2.bengali_char_count == 2
    assert res_bn_2.reliable_language == "bn"
    assert res_bn_2.is_uncertain is False


def test_mixed_devanagari_and_english_detection():
    text = "कल की meeting और review अभी schedule करना है।"
    script = detect_unicode_script(text)

    assert script.primary_script == "mixed"
    assert set(script.scripts_present) == {"devanagari", "latin"}
    assert script.is_mixed_script is True
    assert script.mixed_script_pair == "devanagari_latin"
    assert script.devanagari_char_count >= MIN_MIXED_INDIC_ALPHA_CHARS
    assert script.latin_char_count > 0
    assert script.reliable_language == "hi"
    assert script.is_uncertain is False

    ctx = resolve_language_context(user_message=text)
    assert ctx.input_language == "hi"
    assert ctx.is_mixed_script is True
    assert ctx.response_language == "hi"
    assert ctx.response_language_source == "resolved_input_language"


def test_mixed_bengali_and_english_detection():
    text = "আগামীকাল সকালের meeting আর project update এখন পাঠান।"
    script = detect_unicode_script(text)

    assert script.primary_script == "mixed"
    assert set(script.scripts_present) == {"bengali", "latin"}
    assert script.is_mixed_script is True
    assert script.mixed_script_pair == "bengali_latin"
    assert script.bengali_char_count >= MIN_MIXED_INDIC_ALPHA_CHARS
    assert script.latin_char_count > 0
    assert script.reliable_language == "bn"
    assert script.is_uncertain is False

    ctx = resolve_language_context(user_message=text)
    assert ctx.input_language == "bn"
    assert ctx.is_mixed_script is True
    assert ctx.response_language == "bn"
    assert ctx.response_language_source == "resolved_input_language"


@pytest.mark.parametrize(
    ("text", "expected_pair"),
    [
        ("Please email दियाश्री about tomorrow's meeting.", "devanagari_latin"),
        ("Please schedule a meeting with দিয়াশ্রী tomorrow.", "bengali_latin"),
        ("Please review item अ before the weekly meeting starts.", "devanagari_latin"),
        (
            "Please prepare a comprehensive quarterly budget summary about रामायणम "
            "for all engineering and product teams tomorrow morning.",
            "devanagari_latin",
        ),
        (
            "Please prepare a comprehensive quarterly budget summary about রবীন্দ্রনাথ "
            "for all engineering and product teams tomorrow morning.",
            "bengali_latin",
        ),
    ],
)
def test_indic_names_and_low_share_mixed_text_stay_uncertain(text, expected_pair):
    script = detect_unicode_script(text)
    assert script.is_mixed_script is True
    assert script.mixed_script_pair == expected_pair
    assert script.reliable_language is None
    assert script.is_uncertain is True

    resolved = resolve_input_language(text)
    assert resolved.resolved_language is None
    assert resolved.resolution_source == "unknown"
    assert resolved.is_uncertain is True


def test_romanized_hinglish_is_uncertain_without_reliable_signal():
    hinglish = "Kal subah 10 baje mera meeting schedule karo aur bijli bill check karo."
    resolved = resolve_input_language(hinglish)

    assert resolved.script_detection.primary_script == "latin"
    assert resolved.resolved_language is None
    assert resolved.resolution_source == "unknown"
    assert resolved.is_uncertain is True

    with_stt = resolve_input_language(hinglish, stt_detected_language="hi")
    assert with_stt.resolved_language == "hi"
    assert with_stt.resolution_source == "stt_metadata"
    assert with_stt.is_uncertain is False

    with_explicit = resolve_input_language(hinglish, input_language="hi")
    assert with_explicit.resolved_language == "hi"
    assert with_explicit.resolution_source == "explicit_input_language"
    assert with_explicit.is_uncertain is False


def test_romanized_banglish_is_uncertain_without_reliable_signal():
    banglish = "Aajker electricity bill check kore dao ar ekta reminder set koro."
    resolved = resolve_input_language(banglish)

    assert resolved.script_detection.primary_script == "latin"
    assert resolved.resolved_language is None
    assert resolved.resolution_source == "unknown"
    assert resolved.is_uncertain is True

    with_stt = resolve_input_language(banglish, stt_detected_language="bn")
    assert with_stt.resolved_language == "bn"
    assert with_stt.resolution_source == "stt_metadata"
    assert with_stt.is_uncertain is False


def test_stt_metadata_precedence_over_explicit_and_script():
    res = resolve_input_language(
        "আগামীকাল সকাল দশটায় মিটিং।",
        stt_detected_language="hindi",
        input_language="en",
    )

    assert res.resolved_language == "hi"
    assert res.resolution_source == "stt_metadata"
    assert res.stt_detected_language_raw == "hindi"
    assert res.stt_normalized_language == "hi"
    assert res.explicit_input_language == "en"
    assert res.is_uncertain is False

    res_regional = resolve_input_language(
        "Hello schedule meeting",
        stt_detected_language="hi-IN",
        input_language="en",
    )
    assert res_regional.resolved_language == "hi"
    assert res_regional.resolution_source == "stt_metadata"
    assert res_regional.stt_normalized_language == "hi"


def test_explicit_input_en_overrides_indic_script_when_stt_absent():
    explicit_hi = resolve_input_language(
        "कल 10 AM को मिलना है।",
        input_language="en",
        stt_detected_language=None,
    )
    assert explicit_hi.resolved_language == "en"
    assert explicit_hi.resolution_source == "explicit_input_language"

    explicit_bn = resolve_input_language(
        "আগামীকাল 10 AM এ মিটিং।",
        input_language="en",
        stt_detected_language="fr-CA",
    )
    assert explicit_bn.resolved_language == "en"
    assert explicit_bn.resolution_source == "explicit_input_language"
    assert explicit_bn.stt_normalized_language is None


def test_unsupported_stt_detected_language_falls_back_safely():
    assert normalize_stt_detected_language("fr") is None
    assert normalize_stt_detected_language("french") is None

    # Falls back to explicit input_language when STT reported an unsupported language.
    res_explicit = resolve_input_language(
        "Bonjour",
        stt_detected_language="fr",
        input_language="en",
    )
    assert res_explicit.resolved_language == "en"
    assert res_explicit.resolution_source == "explicit_input_language"
    assert any("unsupported language 'fr'" in n.lower() for n in res_explicit.notes)

    # Falls back to Devanagari script detection when explicit input_language is absent.
    res_script = resolve_input_language(
        "कल मीटिंग रखें।",
        stt_detected_language="spanish",
    )
    assert res_script.resolved_language == "hi"
    assert res_script.resolution_source == "unicode_script"
    assert any("unsupported language 'spanish'" in n.lower() for n in res_script.notes)

    # Otherwise unknown + English response fallback when no other signal exists.
    res_unknown = resolve_language_context(
        user_message="12345 ???",
        stt_detected_language="de",
    )
    assert res_unknown.input_language is None
    assert res_unknown.input_resolution_source == "unknown"
    assert res_unknown.input_is_uncertain is True
    assert res_unknown.response_language == "en"
    assert res_unknown.response_language_source == "default_fallback"
    assert any("unsupported language 'de'" in n.lower() for n in res_unknown.notes)


def test_preferred_response_language_precedence_and_input_response_separation():
    # Spoken Hindi, explicitly requested English response
    ctx_hi_to_en = resolve_language_context(
        user_message="कल मीटिंग रखो।",
        stt_detected_language="hi",
        preferred_response_language="en",
    )
    assert ctx_hi_to_en.input_language == "hi"
    assert ctx_hi_to_en.response_language == "en"
    assert ctx_hi_to_en.response_language_source == "preferred_response_language"
    assert ctx_hi_to_en.preferred_response_language == "en"

    # Spoken English, explicitly requested Bengali response
    ctx_en_to_bn = resolve_language_context(
        user_message="Schedule a call tomorrow.",
        input_language="en",
        preferred_response_language="bn",
    )
    assert ctx_en_to_bn.input_language == "en"
    assert ctx_en_to_bn.response_language == "bn"
    assert ctx_en_to_bn.response_language_source == "preferred_response_language"

    # No preferred response -> follows resolved input language
    ctx_same = resolve_language_context(user_message="আগামীকাল মিটিং।")
    assert ctx_same.input_language == "bn"
    assert ctx_same.response_language == "bn"
    assert ctx_same.response_language_source == "resolved_input_language"

    lang, src = resolve_response_language(
        preferred_response_language=None,
        resolved_input_language=None,
    )
    assert (lang, src) == ("en", "default_fallback")


def test_unknown_language_and_conflicting_scripts_fallback():
    empty_script = detect_unicode_script("   12345 !!!   ")
    assert empty_script.primary_script == "none"
    assert empty_script.is_uncertain is True

    blank_script = detect_unicode_script("")
    assert blank_script.primary_script == "none"
    assert blank_script.reliable_language is None
    assert blank_script.is_uncertain is True

    multi_indic = detect_unicode_script("कल এবং আগামীকাল")
    assert multi_indic.primary_script == "mixed"
    assert multi_indic.mixed_script_pair == "multi_script"
    assert multi_indic.reliable_language is None
    assert multi_indic.is_uncertain is True

    other_script = detect_unicode_script("مرحبا بالعالم")
    assert other_script.primary_script == "other"
    assert other_script.reliable_language is None
    assert other_script.is_uncertain is True

    ctx = resolve_language_context(user_message="कल এবং আগামীকাল")
    assert ctx.input_language is None
    assert ctx.input_resolution_source == "unknown"
    assert ctx.input_is_uncertain is True
    assert ctx.response_language == "en"
    assert ctx.response_language_source == "default_fallback"


def test_language_models_are_strict_frozen_and_revalidate_on_copy():
    script = detect_unicode_script("कल मीटिंग है।")
    ctx = resolve_language_context(user_message="कल मीटिंग है।", preferred_response_language="en")
    inp = resolve_input_language("कल मीटिंग है।")

    # Direct post-construction mutation is blocked.
    for model in (script, ctx, inp):
        with pytest.raises(ValidationError):
            model.is_uncertain = True  # type: ignore[misc]

    # Extra fields and forged approval flags are rejected by extra="forbid".
    with pytest.raises(ValidationError):
        ScriptDetectionResult.model_validate({
            "primary_script": "latin",
            "unexpected_field": True,
        })
    with pytest.raises(ValidationError):
        InputLanguageResolution.model_validate({
            "resolution_source": "unknown",
            "is_uncertain": True,
            "script_detection": script.model_dump(),
            "approved": True,
        })
    with pytest.raises(ValidationError):
        LanguagePreferencesResolution.model_validate({
            "input_resolution_source": "unknown",
            "input_is_uncertain": True,
            "is_mixed_script": False,
            "response_language": "en",
            "response_language_source": "default_fallback",
            "script_detection": script.model_dump(),
            "auto_execute_allowed": True,
        })

    # model_copy(update=...) revalidates field types and cross-field invariants.
    with pytest.raises(ValidationError):
        script.model_copy(update={"reliable_language": "fr"})
    with pytest.raises(ValidationError):
        script.model_copy(update={"reliable_language": "hi", "is_uncertain": True})
    with pytest.raises(ValidationError):
        inp.model_copy(update={"resolved_language": "hi", "is_uncertain": True})
    with pytest.raises(ValidationError):
        ctx.model_copy(update={"response_language": "fr"})
    with pytest.raises(ValidationError):
        ctx.model_copy(update={"input_language": "fr"})


def test_mocked_stt_handoff_to_trusted_execution_context_for_bengali(monkeypatch, caplog):
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = Transcription.model_validate({
        "text": "আমার বিদ্যুৎ বিল দেখান এবং রিমাইন্ডার তৈরি করুন।",
        "language": "bengali",
        "task": "transcribe",
        "duration": 3.0,
    })
    test_token_placeholder = "unit-test-placeholder-value"
    monkeypatch.setattr(groq_service, "client", fake_client)
    monkeypatch.setattr(groq_service, "GROQ_API_KEY", test_token_placeholder)
    monkeypatch.setenv("GROQ_API_KEY", test_token_placeholder)

    with caplog.at_level("INFO"):
        stt_res = transcribe_audio(b"OggS\x00\x02\x00\x00DATA", "voice_bn.ogg")

    assert isinstance(stt_res, dict)
    assert fake_client.audio.transcriptions.create.call_count == 1
    assert stt_res["detected_language"] == "bn"
    assert stt_res["transcript_only"] is True
    assert test_token_placeholder not in caplog.text
    assert "OggS" not in caplog.text

    client_req = AssistantUserRequest.model_validate({
        "user_message": stt_res["text"],
        "preferred_response_language": "en",
    })
    trusted_ctx = AssistantExecutionContext.from_trusted_backend(
        stt_detected_language=stt_res["detected_language"],
    )

    resolved = resolve_assistant_language_preferences(client_req, execution_context=trusted_ctx)
    assert resolved.input_language == "bn"
    assert resolved.input_resolution_source == "stt_metadata"
    assert resolved.response_language == "en"
    assert resolved.response_language_source == "preferred_response_language"


def test_mocked_stt_handoff_through_trusted_context_for_romanized_hinglish(monkeypatch, caplog):
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = Transcription.model_validate({
        "text": "Kal subah 10 baje project meeting schedule karna hai",
        "language": "hindi",
        "task": "transcribe",
        "duration": 3.2,
    })
    test_token_placeholder = "unit-test-placeholder-value"
    monkeypatch.setattr(groq_service, "client", fake_client)
    monkeypatch.setattr(groq_service, "GROQ_API_KEY", test_token_placeholder)
    monkeypatch.setenv("GROQ_API_KEY", test_token_placeholder)

    with caplog.at_level("INFO"):
        stt_res = transcribe_audio(b"RIFF\x24\x00\x00\x00WAVEfmt ", "voice_hi.wav")

    assert isinstance(stt_res, dict)
    assert fake_client.audio.transcriptions.create.call_count == 1
    assert stt_res["detected_language"] == "hi"
    assert test_token_placeholder not in caplog.text
    assert "RIFF" not in caplog.text

    client_req = AssistantUserRequest.model_validate({
        "user_message": stt_res["text"],
        "preferred_response_language": "en",
    })
    trusted_ctx = AssistantExecutionContext.from_trusted_backend(
        stt_detected_language=stt_res["detected_language"],
    )

    resolved = resolve_assistant_language_preferences(client_req, execution_context=trusted_ctx)
    assert resolved.input_language == "hi"
    assert resolved.input_resolution_source == "stt_metadata"
    assert resolved.response_language == "en"
    assert resolved.response_language_source == "preferred_response_language"


def test_trusted_stt_context_trust_boundary_immutability_and_safety_invariants():
    # 1. Client-supplied stt_detected_language is rejected on public AssistantUserRequest.
    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "Check my mail.",
            "stt_detected_language": "hi",
        })

    req = AssistantUserRequest.model_validate({
        "user_message": "Check my mail.",
        "input_language": "en",
        "preferred_response_language": "hi",
    })

    # 2. Plain dict and duck-typed objects cannot inject STT metadata into resolvers.
    with pytest.raises(ValueError):
        req.resolve_language_preferences(
            execution_context={"stt_detected_language": "bn", "trusted_backend_context": True}
        )
    fake_ctx = SimpleNamespace(
        trusted_backend_context=True,
        stt_detected_language="bn",
        assert_unmodified=lambda: None,
    )
    with pytest.raises(ValueError):
        req.resolve_language_preferences(execution_context=fake_ctx)
    with pytest.raises(ValueError):
        resolve_assistant_language_preferences(
            req,
            execution_context={"stt_detected_language": "bn", "trusted_backend_context": True},  # type: ignore[arg-type]
        )

    # 3. Trusted context validates STT metadata, is frozen, and blocks model_copy(update=...).
    trusted_ctx = AssistantExecutionContext.from_trusted_backend(
        stt_detected_language="hi-IN",
    )
    assert trusted_ctx.stt_detected_language == "hi-in"
    with pytest.raises(ValidationError):
        trusted_ctx.stt_detected_language = "bn"  # type: ignore[misc]
    with pytest.raises(ValueError, match="model_copy"):
        trusted_ctx.model_copy(update={"stt_detected_language": "bn"})

    # 4. Neither language preferences nor trusted STT can authorize fetchers or actions.
    unauthorized_fetcher = MagicMock()
    mail_router_json = (
        '{"primary_intent": "mail", "target_modules": ["mail"], '
        '"module_intents": [], "is_multi_module": false, '
        '"requires_clarification": false, "confidence": 0.9, '
        '"reasoning": "User wants to check mail."}'
    )
    with patch("app.services.assistant_router_service.ask_groq", return_value=mail_router_json):
        resp = handle_assistant_request(
            AssistantUserRequest.model_validate({
                "user_message": "मेरे ईमेल देखें।",
                "input_language": "hi",
                "preferred_response_language": "hi",
                "context_metadata": {"has_gmail_access": True},
            }),
            execution_context=AssistantExecutionContext.from_trusted_backend(
                mail_fetcher=unauthorized_fetcher,
                authorize_mail_fetch=False,
                stt_detected_language="hi",
            ),
        )
    assert unauthorized_fetcher.call_count == 0
    assert resp.response_status == "needs_clarification"
    assert resp.requires_user_approval is True
    assert resp.approved is False
    assert resp.auto_execute_allowed is False
    assert resp.executed is False
    assert resp.backend_approval_required_for_execution is True
