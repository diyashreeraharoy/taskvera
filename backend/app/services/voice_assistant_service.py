"""Multilingual Voice Assistant orchestration layer for TaskVera (Person 2 ownership).

This module bridges STT (`speech_to_text_service`), Central AI Assistant
orchestration (`central_assistant_service`), and optional spoken TTS playback
(`text_to_speech_service`) cleanly without FastAPI routes, DB models, or OAuth
storage (owned by Person 1).

Core safety guarantees:
- Voice transcripts are visible, editable user input, NEVER user approval.
- Client requests cannot spoof server-verified `stt_detected_language` or execution context.
- Audio files and TTS audio bytes remain strictly in-memory (`stored_on_disk=False`).
- Text responses are always returned even when TTS is muted, disabled, sensitive-blocked,
  or temporarily unavailable.
- Every prepared domain action remains non-executing (`approved=False`,
  `auto_execute_allowed=False`, `executed=False`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.services.assistant_language_service import (
    SUPPORTED_LANGUAGES,
    SupportedLanguage,
    normalize_stt_detected_language,
    validate_supported_language,
)
from app.services.assistant_schemas import (
    MAX_ASSISTANT_MESSAGE_LENGTH,
    AssistantContextMetadata,
    AssistantModule,
    AssistantResponse,
    AssistantUserRequest,
)
from app.services.central_assistant_service import (
    AssistantExecutionContext,
    handle_assistant_request,
)
from app.services.speech_to_text_service import (
    MAX_AUDIO_FILE_SIZE,
    MAX_TRANSCRIPT_LENGTH,
    SUPPORTED_AUDIO_EXTENSIONS,
    transcribe_audio,
)
from app.services.text_to_speech_service import (
    DEFAULT_TTS_VOICES,
    MAX_TTS_SPEED,
    MAX_TTS_TEXT_LENGTH,
    MIN_TTS_SPEED,
    SUPPORTED_TTS_VOICE_CATALOG,
    TTSPlaybackOutcome,
    TTSProvider,
    list_supported_tts_voices,
    resolve_tts_voice,
    synthesize_speech_safe,
    synthesize_speech_safe_async,
)


VoiceInputSource = Literal["text", "voice_transcript", "audio"]

_ALLOWLISTED_VOICE_LANGUAGES: Mapping[str, SupportedLanguage] = MappingProxyType({
    opt.voice_id: opt.language for opt in SUPPORTED_TTS_VOICE_CATALOG
})


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a strict boolean.")
    return value


def _validate_optional_clean_text(
    value: Any,
    field_name: str,
    *,
    max_len: int,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} contains invalid null characters.")
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length ({max_len}).")
    return cleaned


def _validate_tts_speed(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("tts_speed must be a numeric value.")
    speed = float(value)
    if speed < MIN_TTS_SPEED or speed > MAX_TTS_SPEED or speed != speed:
        raise ValueError(
            f"tts_speed must be between {MIN_TTS_SPEED} and {MAX_TTS_SPEED}."
        )
    return round(speed, 2)


def _validate_optional_allowlisted_voice(value: Any) -> str | None:
    cleaned = _validate_optional_clean_text(value, "tts_voice", max_len=80)
    if cleaned is None:
        return None
    if cleaned not in _ALLOWLISTED_VOICE_LANGUAGES:
        raise ValueError("Requested tts_voice is not in the supported voice allowlist.")
    return cleaned


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is None and not deep:
            return super().model_copy(deep=False)
        if update is not None and not isinstance(update, Mapping):
            raise ValueError("update must be a mapping.")
        merged = self.model_dump()
        if update:
            for key, val in update.items():
                merged[key] = val.model_dump() if isinstance(val, BaseModel) else val
        return type(self).model_validate(merged)


class VoiceTranscriptDraft(_StrictFrozenModel):
    """Editable voice transcript produced by STT before user submission/confirmation."""

    transcript_text: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_LENGTH)
    detected_language: str | None = Field(default=None, max_length=32)
    normalized_supported_language: SupportedLanguage | None = None
    requested_language: SupportedLanguage | None = None
    language_detection_mode: Literal["auto", "explicit"]
    stt_model: str = Field(min_length=1, max_length=100)
    filename: str = Field(min_length=1, max_length=300)
    audio_format: str = Field(min_length=1, max_length=20)
    audio_size_bytes: int = Field(ge=1, le=MAX_AUDIO_FILE_SIZE)
    translated: Literal[False] = False
    editable: Literal[True] = True
    requires_user_review: Literal[True] = True
    is_user_approval: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    action_authorized: Literal[False] = False
    stored_on_disk: Literal[False] = False


class VoiceTranscriptMetadata(_StrictFrozenModel):
    """Visible transcript metadata attached to a completed voice turn response."""

    input_source: Literal["voice_transcript", "audio"]
    transcript_text: str = Field(min_length=1, max_length=MAX_ASSISTANT_MESSAGE_LENGTH)
    stt_detected_language: str | None = Field(default=None, max_length=32)
    normalized_stt_language: SupportedLanguage | None = None
    stt_model: str | None = Field(default=None, max_length=100)
    editable_before_submit: Literal[True] = True
    transcript_is_approval: Literal[False] = False


class VoiceAssistantTurnRequest(_StrictFrozenModel):
    """Client-safe request schema for typed or voice assistant turns.

    Intentionally forbids `stt_detected_language` and `execution_context`; trusted
    STT language and user account authorizations must be supplied only via server-side
    `AssistantExecutionContext`.
    """

    request_id: str | None = Field(default=None, max_length=100)
    input_source: VoiceInputSource = "text"
    user_message: str | None = Field(
        default=None,
        max_length=MAX_ASSISTANT_MESSAGE_LENGTH,
    )
    stt_language_hint: SupportedLanguage | None = None
    input_language: str | None = Field(default=None, max_length=32)
    preferred_response_language: str | None = Field(default=None, max_length=32)
    allow_multi_module: bool = False
    preferred_modules: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    context_metadata: AssistantContextMetadata = Field(
        default_factory=AssistantContextMetadata
    )
    user_timezone: str | None = Field(default=None, max_length=100)
    current_datetime: datetime | None = None

    # Playback / voice UX controls (client-safe)
    speaking_enabled: bool = True
    muted: bool = False
    tts_voice: str | None = Field(default=None, max_length=80)
    tts_speed: float = 1.0
    # Client preference for ordinary non-credential sensitive summaries ONLY;
    # never authorizes actions and never overrides credential, Vault, or withheld-content blocks.
    allow_sensitive_speech: bool = False

    @field_validator(
        "allow_multi_module",
        "speaking_enabled",
        "muted",
        "allow_sensitive_speech",
        mode="before",
    )
    @classmethod
    def check_strict_booleans(cls, value: Any, info: Any) -> bool:
        return _require_strict_bool(value, info.field_name)

    @field_validator("user_message", mode="before")
    @classmethod
    def clean_user_message(cls, value: Any) -> str | None:
        return _validate_optional_clean_text(
            value,
            "user_message",
            max_len=MAX_ASSISTANT_MESSAGE_LENGTH,
        )

    @field_validator("stt_language_hint", mode="before")
    @classmethod
    def clean_stt_hint(cls, value: Any) -> SupportedLanguage | None:
        if value is None:
            return None
        return validate_supported_language(value, field_name="stt_language_hint")

    @field_validator("tts_voice", mode="before")
    @classmethod
    def clean_tts_voice(cls, value: Any) -> str | None:
        return _validate_optional_allowlisted_voice(value)

    @field_validator("tts_speed", mode="before")
    @classmethod
    def clean_tts_speed(cls, value: Any) -> float:
        return _validate_tts_speed(value)

    @model_validator(mode="after")
    def validate_source_inputs(self) -> VoiceAssistantTurnRequest:
        if self.input_source in ("text", "voice_transcript"):
            if not self.user_message:
                raise ValueError(
                    f"user_message is required when input_source is '{self.input_source}'."
                )
        elif self.input_source == "audio":
            if self.user_message is not None:
                raise ValueError(
                    "user_message must be None when input_source is 'audio' so raw audio transcribes cleanly."
                )
        return self


class VoiceAssistantResponse(_StrictFrozenModel):
    """Complete single-turn voice/multilingual assistant output for Person 1 APIs."""

    assistant_response: AssistantResponse
    response_language: SupportedLanguage
    input_source: VoiceInputSource
    transcript: VoiceTranscriptMetadata | None = None
    tts: TTSPlaybackOutcome
    requires_user_approval: Literal[True] = True
    approved: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    executed: Literal[False] = False
    voice_input_is_approval: Literal[False] = False
    voice_output_is_confirmation: Literal[False] = False


def get_voice_assistant_capabilities() -> dict[str, Any]:
    """Return read-only multilingual voice capability metadata for UI/API discovery."""

    return {
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "default_response_language": "en",
        "stt_supported_formats": sorted(SUPPORTED_AUDIO_EXTENSIONS),
        "stt_max_audio_bytes": MAX_AUDIO_FILE_SIZE,
        "stt_max_transcript_length": MAX_TRANSCRIPT_LENGTH,
        "assistant_max_message_length": MAX_ASSISTANT_MESSAGE_LENGTH,
        "tts_max_text_length": MAX_TTS_TEXT_LENGTH,
        "tts_speed_range": {"min": MIN_TTS_SPEED, "max": MAX_TTS_SPEED, "default": 1.0},
        "tts_default_voices": dict(DEFAULT_TTS_VOICES),
        "tts_voices": [
            {
                "voice_id": opt.voice_id,
                "language": opt.language,
                "locale": opt.locale,
                "gender": opt.gender,
                "display_name": opt.display_name,
                "is_default": opt.is_default,
            }
            for opt in list_supported_tts_voices()
        ],
        "safety_guarantees": {
            "voice_transcript_is_approval": False,
            "voice_output_is_confirmation": False,
            "requires_explicit_user_approval": True,
            "auto_execute_allowed": False,
            "text_fallback_always_available": True,
            "audio_stored_on_disk": False,
        },
    }


def transcribe_voice_draft(
    audio_bytes: bytes,
    filename: str,
    *,
    language: str | None = None,
) -> VoiceTranscriptDraft:
    """
    Transcribe spoken user audio into a visible, editable transcript draft.

    This step NEVER routes or executes any action and NEVER treats a spoken
    phrase ("yes", "approve", "confirm") as user authorization.
    """

    stt_res = transcribe_audio(audio_bytes, filename, language=language)
    raw_detected = stt_res.get("detected_language")
    norm_lang = normalize_stt_detected_language(raw_detected)

    return VoiceTranscriptDraft(
        transcript_text=stt_res["text"],
        detected_language=raw_detected,
        normalized_supported_language=norm_lang,
        requested_language=stt_res.get("requested_language"),
        language_detection_mode=stt_res["language_detection_mode"],
        stt_model=stt_res["model"],
        filename=stt_res["filename"],
        audio_format=stt_res["audio_format"],
        audio_size_bytes=stt_res["audio_size_bytes"],
    )


def _with_trusted_stt_metadata(
    execution_context: AssistantExecutionContext | None,
    *,
    stt_detected_language: str | None,
) -> AssistantExecutionContext:
    if execution_context is None:
        return AssistantExecutionContext.from_trusted_backend(
            stt_detected_language=stt_detected_language,
        )

    if not isinstance(execution_context, AssistantExecutionContext):
        raise ValueError(
            "execution_context must be an explicitly constructed AssistantExecutionContext instance; plain dictionaries are not allowed."
        )

    if stt_detected_language is None or execution_context.stt_detected_language is not None:
        return execution_context

    field_values = {
        field_name: getattr(execution_context, field_name)
        for field_name in AssistantExecutionContext.model_fields
        if field_name != "trusted_backend_context"
    }
    field_values["stt_detected_language"] = stt_detected_language
    return AssistantExecutionContext.from_trusted_backend(**field_values)


def _extract_protected_vault_secrets(ctx: AssistantExecutionContext) -> tuple[str, ...]:
    secrets_list: list[str] = []
    if ctx.form_authorized_answers:
        for ans in ctx.form_authorized_answers:
            raw_val = getattr(ans, "value", None)
            is_sensitive_vault = (
                getattr(ans, "source", None) == "personal_information_vault"
                or bool(getattr(ans, "is_sensitive", False))
            )
            if is_sensitive_vault and isinstance(raw_val, str) and len(raw_val.strip()) >= 4:
                secrets_list.append(raw_val.strip())
    return tuple(secrets_list)


def _select_tts_voice_for_response(
    *,
    requested_voice: str | None,
    response_language: SupportedLanguage,
) -> tuple[str, str | None]:
    if requested_voice is None:
        _, default_voice = resolve_tts_voice(response_language, None)
        return default_voice, None

    voice_lang = _ALLOWLISTED_VOICE_LANGUAGES.get(requested_voice)
    if voice_lang == response_language:
        return requested_voice, None

    _, fallback_voice = resolve_tts_voice(response_language, None)
    return (
        fallback_voice,
        (
            f"Requested voice '{requested_voice}' does not match response language "
            f"'{response_language}'; using '{fallback_voice}' instead."
        ),
    )


def _prepare_turn_inputs(
    validated_req: VoiceAssistantTurnRequest,
    *,
    audio_bytes: bytes | None,
    audio_filename: str | None,
    execution_context: AssistantExecutionContext | None,
) -> tuple[
    AssistantUserRequest,
    AssistantExecutionContext,
    VoiceTranscriptMetadata | None,
    tuple[str, ...],
]:
    if execution_context is not None and not isinstance(
        execution_context, AssistantExecutionContext
    ):
        raise ValueError(
            "execution_context must be an explicitly constructed AssistantExecutionContext instance; plain dictionaries are not allowed."
        )

    transcript_meta: VoiceTranscriptMetadata | None = None
    effective_ctx: AssistantExecutionContext

    if validated_req.input_source == "audio":
        if audio_bytes is None or audio_filename is None:
            raise ValueError(
                "audio_bytes and audio_filename are required when input_source is 'audio'."
            )
        draft = transcribe_voice_draft(
            audio_bytes,
            audio_filename,
            language=validated_req.stt_language_hint,
        )
        if len(draft.transcript_text) > MAX_ASSISTANT_MESSAGE_LENGTH:
            raise ValueError(
                f"Transcribed voice message exceeds maximum assistant length ({MAX_ASSISTANT_MESSAGE_LENGTH} characters); please edit/shorten before sending."
            )
        user_msg = draft.transcript_text
        effective_ctx = _with_trusted_stt_metadata(
            execution_context,
            stt_detected_language=draft.detected_language,
        )
        transcript_meta = VoiceTranscriptMetadata(
            input_source="audio",
            transcript_text=user_msg,
            stt_detected_language=effective_ctx.stt_detected_language,
            normalized_stt_language=normalize_stt_detected_language(
                effective_ctx.stt_detected_language
            ),
            stt_model=draft.stt_model,
        )
    else:
        if audio_bytes is not None or audio_filename is not None:
            raise ValueError(
                "audio_bytes/audio_filename may only be passed when input_source is 'audio'."
            )
        assert validated_req.user_message is not None
        user_msg = validated_req.user_message
        effective_ctx = (
            execution_context
            if execution_context is not None
            else AssistantExecutionContext.from_trusted_backend()
        )
        if validated_req.input_source == "voice_transcript":
            transcript_meta = VoiceTranscriptMetadata(
                input_source="voice_transcript",
                transcript_text=user_msg,
                stt_detected_language=effective_ctx.stt_detected_language,
                normalized_stt_language=normalize_stt_detected_language(
                    effective_ctx.stt_detected_language
                ),
            )

    assistant_req = AssistantUserRequest(
        request_id=validated_req.request_id,
        user_message=user_msg,
        input_language=validated_req.input_language,
        preferred_response_language=validated_req.preferred_response_language,
        allow_multi_module=validated_req.allow_multi_module,
        preferred_modules=list(validated_req.preferred_modules),
        context_metadata=validated_req.context_metadata,
        user_timezone=validated_req.user_timezone,
        current_datetime=validated_req.current_datetime,
    )
    protected_secrets = _extract_protected_vault_secrets(effective_ctx)
    return assistant_req, effective_ctx, transcript_meta, protected_secrets


def _build_voice_response(
    *,
    validated_req: VoiceAssistantTurnRequest,
    assistant_response: AssistantResponse,
    transcript_meta: VoiceTranscriptMetadata | None,
    tts_outcome: TTSPlaybackOutcome,
    voice_mismatch_warning: str | None,
) -> VoiceAssistantResponse:
    resolved_lang: SupportedLanguage = assistant_response.response_language or "en"
    if voice_mismatch_warning and not tts_outcome.warning:
        tts_outcome = tts_outcome.model_copy(update={"warning": voice_mismatch_warning})
    elif voice_mismatch_warning and tts_outcome.warning:
        combined_warn = f"{voice_mismatch_warning} {tts_outcome.warning}"[:500]
        tts_outcome = tts_outcome.model_copy(update={"warning": combined_warn})

    return VoiceAssistantResponse(
        assistant_response=assistant_response,
        response_language=resolved_lang,
        input_source=validated_req.input_source,
        transcript=transcript_meta,
        tts=tts_outcome,
    )


def handle_voice_assistant_turn(
    request: VoiceAssistantTurnRequest | Mapping[str, Any],
    *,
    audio_bytes: bytes | None = None,
    audio_filename: str | None = None,
    execution_context: AssistantExecutionContext | None = None,
    tts_provider: TTSProvider | None = None,
    tts_timeout_seconds: float | None = None,
) -> VoiceAssistantResponse:
    """
    Execute one synchronous typed or voice Central Assistant turn end-to-end.

    Guarantees visible transcript preservation, server-side STT metadata protection,
    localized Central Assistant orchestration, optional/mutable TTS playback with safe
    text-only fallback, and strict non-executing approval gates.
    """

    validated_req = (
        request
        if isinstance(request, VoiceAssistantTurnRequest)
        else VoiceAssistantTurnRequest.model_validate(request)
    )
    assistant_req, effective_ctx, transcript_meta, protected_secrets = _prepare_turn_inputs(
        validated_req,
        audio_bytes=audio_bytes,
        audio_filename=audio_filename,
        execution_context=execution_context,
    )

    assistant_response = handle_assistant_request(
        assistant_req,
        execution_context=effective_ctx,
    )
    resolved_lang: SupportedLanguage = assistant_response.response_language or "en"
    resolved_voice, voice_mismatch_warning = _select_tts_voice_for_response(
        requested_voice=validated_req.tts_voice,
        response_language=resolved_lang,
    )

    tts_outcome = synthesize_speech_safe(
        assistant_response.assistant_message,
        language=resolved_lang,
        voice=resolved_voice,
        speed=validated_req.tts_speed,
        speaking_enabled=validated_req.speaking_enabled,
        muted=validated_req.muted,
        timeout_seconds=tts_timeout_seconds,
        allow_sensitive_speech=validated_req.allow_sensitive_speech,
        protected_secrets=protected_secrets,
        provider=tts_provider,
    )

    return _build_voice_response(
        validated_req=validated_req,
        assistant_response=assistant_response,
        transcript_meta=transcript_meta,
        tts_outcome=tts_outcome,
        voice_mismatch_warning=voice_mismatch_warning,
    )


async def handle_voice_assistant_turn_async(
    request: VoiceAssistantTurnRequest | Mapping[str, Any],
    *,
    audio_bytes: bytes | None = None,
    audio_filename: str | None = None,
    execution_context: AssistantExecutionContext | None = None,
    tts_provider: TTSProvider | None = None,
    tts_timeout_seconds: float | None = None,
) -> VoiceAssistantResponse:
    """Async variant of `handle_voice_assistant_turn` awaiting async TTS natively."""

    validated_req = (
        request
        if isinstance(request, VoiceAssistantTurnRequest)
        else VoiceAssistantTurnRequest.model_validate(request)
    )
    assistant_req, effective_ctx, transcript_meta, protected_secrets = _prepare_turn_inputs(
        validated_req,
        audio_bytes=audio_bytes,
        audio_filename=audio_filename,
        execution_context=execution_context,
    )

    assistant_response = handle_assistant_request(
        assistant_req,
        execution_context=effective_ctx,
    )
    resolved_lang: SupportedLanguage = assistant_response.response_language or "en"
    resolved_voice, voice_mismatch_warning = _select_tts_voice_for_response(
        requested_voice=validated_req.tts_voice,
        response_language=resolved_lang,
    )

    tts_outcome = await synthesize_speech_safe_async(
        assistant_response.assistant_message,
        language=resolved_lang,
        voice=resolved_voice,
        speed=validated_req.tts_speed,
        speaking_enabled=validated_req.speaking_enabled,
        muted=validated_req.muted,
        timeout_seconds=tts_timeout_seconds,
        allow_sensitive_speech=validated_req.allow_sensitive_speech,
        protected_secrets=protected_secrets,
        provider=tts_provider,
    )

    return _build_voice_response(
        validated_req=validated_req,
        assistant_response=assistant_response,
        transcript_meta=transcript_meta,
        tts_outcome=tts_outcome,
        voice_mismatch_warning=voice_mismatch_warning,
    )
