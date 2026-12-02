"""Text-to-speech service with swappable free multilingual neural TTS provider support."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import os
import re
import time
from types import MappingProxyType
from typing import Any, Literal, Protocol, Self, runtime_checkable
import unicodedata

import edge_tts
from edge_tts.exceptions import EdgeTTSException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from app.services.assistant_language_service import (
    SupportedLanguage,
    validate_supported_language,
)


logger = logging.getLogger(__name__)

DEFAULT_TTS_PROVIDER_NAME = "edge_tts"
DEFAULT_TTS_TIMEOUT_SECONDS = 15.0
MAX_TTS_TIMEOUT_SECONDS = 30.0
MIN_TTS_SPEED = 0.75
MAX_TTS_SPEED = 1.50
MAX_TTS_TEXT_LENGTH = 2000
MAX_TTS_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB upper bound for single-turn MP3 audio

TTSStatus = Literal[
    "synthesized",
    "skipped_muted",
    "skipped_disabled",
    "skipped_sensitive_content",
    "skipped_text_too_long",
    "unavailable_fallback",
]


@dataclass(frozen=True, slots=True)
class TTSVoiceOption:
    """Metadata describing an allowlisted neural TTS voice."""

    voice_id: str
    language: SupportedLanguage
    locale: str
    gender: Literal["Female", "Male"]
    display_name: str
    is_default: bool = False


SUPPORTED_TTS_VOICE_CATALOG: tuple[TTSVoiceOption, ...] = (
    # English
    TTSVoiceOption(
        voice_id="en-US-AriaNeural",
        language="en",
        locale="en-US",
        gender="Female",
        display_name="Aria (English - US)",
        is_default=True,
    ),
    TTSVoiceOption(
        voice_id="en-US-GuyNeural",
        language="en",
        locale="en-US",
        gender="Male",
        display_name="Guy (English - US)",
    ),
    TTSVoiceOption(
        voice_id="en-US-JennyNeural",
        language="en",
        locale="en-US",
        gender="Female",
        display_name="Jenny (English - US)",
    ),
    TTSVoiceOption(
        voice_id="en-IN-NeerjaNeural",
        language="en",
        locale="en-IN",
        gender="Female",
        display_name="Neerja (English - India)",
    ),
    TTSVoiceOption(
        voice_id="en-IN-PrabhatNeural",
        language="en",
        locale="en-IN",
        gender="Male",
        display_name="Prabhat (English - India)",
    ),
    TTSVoiceOption(
        voice_id="en-GB-SoniaNeural",
        language="en",
        locale="en-GB",
        gender="Female",
        display_name="Sonia (English - UK)",
    ),
    TTSVoiceOption(
        voice_id="en-GB-RyanNeural",
        language="en",
        locale="en-GB",
        gender="Male",
        display_name="Ryan (English - UK)",
    ),
    # Hindi
    TTSVoiceOption(
        voice_id="hi-IN-SwaraNeural",
        language="hi",
        locale="hi-IN",
        gender="Female",
        display_name="Swara (Hindi - India)",
        is_default=True,
    ),
    TTSVoiceOption(
        voice_id="hi-IN-MadhurNeural",
        language="hi",
        locale="hi-IN",
        gender="Male",
        display_name="Madhur (Hindi - India)",
    ),
    # Bengali
    TTSVoiceOption(
        voice_id="bn-IN-TanishaaNeural",
        language="bn",
        locale="bn-IN",
        gender="Female",
        display_name="Tanishaa (Bengali - India)",
        is_default=True,
    ),
    TTSVoiceOption(
        voice_id="bn-IN-BashkarNeural",
        language="bn",
        locale="bn-IN",
        gender="Male",
        display_name="Bashkar (Bengali - India)",
    ),
    TTSVoiceOption(
        voice_id="bn-BD-NabanitaNeural",
        language="bn",
        locale="bn-BD",
        gender="Female",
        display_name="Nabanita (Bengali - Bangladesh)",
    ),
    TTSVoiceOption(
        voice_id="bn-BD-PradeepNeural",
        language="bn",
        locale="bn-BD",
        gender="Male",
        display_name="Pradeep (Bengali - Bangladesh)",
    ),
)

DEFAULT_TTS_VOICES: Mapping[SupportedLanguage, str] = MappingProxyType({
    opt.language: opt.voice_id
    for opt in SUPPORTED_TTS_VOICE_CATALOG
    if opt.is_default
})

SUPPORTED_TTS_VOICES_BY_LANGUAGE: Mapping[SupportedLanguage, tuple[str, ...]] = (
    MappingProxyType({
        lang: tuple(
            opt.voice_id for opt in SUPPORTED_TTS_VOICE_CATALOG if opt.language == lang
        )
        for lang in ("en", "hi", "bn")
    })
)

_VOICE_LOOKUP: Mapping[str, TTSVoiceOption] = MappingProxyType({
    opt.voice_id: opt for opt in SUPPORTED_TTS_VOICE_CATALOG
})

_MARKDOWN_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_DECORATION_RE = re.compile(r"[`*_~>#]+")
_MULTISPACE_RE = re.compile(r"\s+")

_HARD_SECRET_DISCLOSURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-=/+]{8,}\b", re.IGNORECASE),
    re.compile(r"-----BEGIN\s+[A-Z ]*PRIVATE KEY-----"),
    re.compile(
        r"\b(?:access_token|refresh_token|id_token|client_secret|api_key|oauth_token|bearer_token|private_key|session_token|auth_token|secret_key|secret_token|secret_code|vault_secret|webhook_secret|signing_secret)\s*(?:=|:|is)\s*[^\s,;]{4,}",
        re.IGNORECASE,
    ),
    re.compile(r"\bsecret\s*[:=]\s*[^\s,;]{3,}", re.IGNORECASE),
    re.compile(r"\[Sensitive content withheld for privacy\.\]", re.IGNORECASE),
    re.compile(
        unicodedata.normalize(
            "NFC",
            r"(?<![A-Za-z0-9_\u0900-\u0963\u0966-\u096F\u0971-\u097F\u0980-\u09F1])"
            r"(?:otp|pin|mpin|tpin|cvv|password|passcode|पासवर्ड|ओटीपी|पिन|गुप्त\s*कोड|পাসওয়ার্ড|ওটিপি|পিন|গোপন\s*কোড)"
            r"(?![A-Za-z0-9_\u0900-\u0963\u0966-\u096F\u0971-\u097F\u0980-\u09F1])"
            r"(?:\s+(?:code|number|no\.?|कोड|नंबर|नम्बर|কোড|নম্বর))?"
            r"(?:"
            r"\s*(?:[:=\-]+|\b(?:is|are|was|hai)\b|हैं|है|হলো|হল)\s*[:=\-]*\s*[A-Za-z0-9@#$%!*_-]{3,}"
            r"|\s+\d{3,}"
            r")",
        ),
        re.IGNORECASE,
    ),
)


class TTSServiceError(RuntimeError):
    """Sanitized runtime error raised when text-to-speech synthesis fails safely."""


class SensitiveSpeechBlockedError(TTSServiceError):
    """Raised when spoken synthesis is blocked due to sensitive content protection."""


def _validate_clean_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} contains invalid null characters.")
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in value):
        raise ValueError(f"{field_name} contains invalid control characters.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank.")
    return cleaned


def _validate_speed(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("speed must be a numeric value.")
    speed = float(value)
    if not math.isfinite(speed):
        raise ValueError("speed must be a finite number.")
    if speed < MIN_TTS_SPEED or speed > MAX_TTS_SPEED:
        raise ValueError(
            f"speed must be between {MIN_TTS_SPEED} and {MAX_TTS_SPEED}."
        )
    return round(speed, 2)


def _format_edge_rate(speed: float) -> str:
    pct = round((speed - 1.0) * 100)
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def _resolve_timeout_seconds(timeout_seconds: float | None) -> float:
    if timeout_seconds is None:
        env_raw = os.getenv("TASKVERA_TTS_TIMEOUT_SECONDS", "").strip()
        if env_raw:
            try:
                parsed = float(env_raw)
            except ValueError as exc:
                raise TTSServiceError("Invalid TASKVERA_TTS_TIMEOUT_SECONDS setting.") from exc
        else:
            parsed = DEFAULT_TTS_TIMEOUT_SECONDS
    else:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise ValueError("timeout_seconds must be a positive finite number.")
        parsed = float(timeout_seconds)

    if not math.isfinite(parsed) or parsed <= 0 or parsed > MAX_TTS_TIMEOUT_SECONDS:
        raise ValueError(
            f"timeout_seconds must be greater than 0 and at most {MAX_TTS_TIMEOUT_SECONDS}."
        )
    return parsed


def _is_valid_mp3_bytes(audio_bytes: bytes) -> bool:
    if len(audio_bytes) < 4 or len(audio_bytes) > MAX_TTS_AUDIO_BYTES:
        return False
    if audio_bytes.startswith(b"ID3"):
        return True
    # MPEG Audio frame sync (11 set bits: 0xFF followed by top 3 bits 111)
    if audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0:
        return True
    return False


def _prepare_spoken_text(raw_text: str) -> str:
    text = _MARKDOWN_INLINE_LINK_RE.sub(r"\1", raw_text)
    text = _MARKDOWN_DECORATION_RE.sub(" ", text)
    return _MULTISPACE_RE.sub(" ", text).strip()


def _detect_sensitive_speech_issue(
    text: str,
    *,
    protected_secrets: tuple[str, ...] = (),
    contains_sensitive_data: bool = False,
    allow_sensitive_speech: bool = False,
) -> str | None:
    if not isinstance(contains_sensitive_data, bool) or not isinstance(
        allow_sensitive_speech, bool
    ):
        raise ValueError(
            "contains_sensitive_data and allow_sensitive_speech must be strict booleans."
        )

    normalized = unicodedata.normalize("NFC", text)
    compact_text = _MARKDOWN_DECORATION_RE.sub("", normalized)
    candidates = (normalized, compact_text)

    # Hard secrets (protected Vault values, API keys, tokens, JWTs, PEM private keys,
    # OTP/PIN/CVV/password/passcode disclosures, and withheld-privacy markers)
    # are ALWAYS blocked regardless of allow_sensitive_speech.
    for secret_val in protected_secrets:
        if isinstance(secret_val, str):
            stripped_secret = unicodedata.normalize("NFC", secret_val).strip()
            if len(stripped_secret) >= 4:
                folded_secret = stripped_secret.casefold()
                if any(folded_secret in candidate.casefold() for candidate in candidates):
                    return "Protected credential or Vault secret cannot be spoken aloud."

    for pattern in _HARD_SECRET_DISCLOSURE_PATTERNS:
        if any(pattern.search(candidate) for candidate in candidates):
            return "Sensitive credential, token, or withheld privacy content cannot be spoken aloud."

    # Only ordinary caller-flagged sensitive summaries respect allow_sensitive_speech.
    if contains_sensitive_data and not allow_sensitive_speech:
        return "Sensitive content playback requires explicit user permission."

    return None


def list_supported_tts_voices(
    language: str | None = None,
) -> tuple[TTSVoiceOption, ...]:
    """Return immutable catalog entries for allowlisted TTS voices."""

    if language is None:
        return SUPPORTED_TTS_VOICE_CATALOG
    norm_lang = validate_supported_language(language, field_name="language")
    return tuple(opt for opt in SUPPORTED_TTS_VOICE_CATALOG if opt.language == norm_lang)


def resolve_tts_voice(
    language: str = "en",
    voice: str | None = None,
) -> tuple[SupportedLanguage, str]:
    """Validate `(language, voice)` and return canonical supported voice selection."""

    norm_lang = validate_supported_language(language, field_name="language")
    if voice is None:
        return norm_lang, DEFAULT_TTS_VOICES[norm_lang]

    cleaned_voice = _validate_clean_text(voice, "voice")
    option = _VOICE_LOOKUP.get(cleaned_voice)
    if option is None:
        raise ValueError("Requested TTS voice is not supported.")
    if option.language != norm_lang:
        raise ValueError(
            f"Requested TTS voice '{cleaned_voice}' is for language '{option.language}', not '{norm_lang}'."
        )
    return norm_lang, option.voice_id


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
                merged[key] = val
        return type(self).model_validate(merged)


class TTSRequest(_StrictFrozenModel):
    """Validated single-turn text-to-speech synthesis request."""

    text: str = Field(min_length=1, max_length=MAX_TTS_TEXT_LENGTH)
    language: SupportedLanguage = "en"
    voice: str | None = Field(default=None, max_length=80)
    speed: float = 1.0

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: Any) -> str:
        cleaned = _validate_clean_text(value, "text")
        if len(cleaned) > MAX_TTS_TEXT_LENGTH:
            raise ValueError(
                f"text cannot exceed {MAX_TTS_TEXT_LENGTH} characters."
            )
        return cleaned

    @field_validator("language", mode="before")
    @classmethod
    def validate_lang(cls, value: Any) -> SupportedLanguage:
        return validate_supported_language(value, field_name="language")

    @field_validator("voice", mode="before")
    @classmethod
    def validate_voice(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_clean_text(value, "voice")

    @field_validator("speed", mode="before")
    @classmethod
    def validate_speed_field(cls, value: Any) -> float:
        return _validate_speed(value)

    @model_validator(mode="after")
    def resolve_and_validate_voice(self) -> TTSRequest:
        _, resolved_voice = resolve_tts_voice(self.language, self.voice)
        object.__setattr__(self, "voice", resolved_voice)
        return self


class TTSResult(_StrictFrozenModel):
    """Strictly validated in-memory audio synthesis result (no permanent storage)."""

    provider: str = Field(min_length=1, max_length=60)
    language: SupportedLanguage
    voice: str = Field(min_length=1, max_length=80)
    speed: float
    audio_bytes: bytes
    audio_format: Literal["mp3"] = "mp3"
    mime_type: Literal["audio/mpeg"] = "audio/mpeg"
    audio_size_bytes: int = Field(ge=4, le=MAX_TTS_AUDIO_BYTES)
    character_count: int = Field(ge=1, le=MAX_TTS_TEXT_LENGTH)
    stored_on_disk: Literal[False] = False

    @field_validator("audio_bytes")
    @classmethod
    def validate_audio_payload(cls, value: bytes) -> bytes:
        if not _is_valid_mp3_bytes(value):
            raise ValueError("Synthesized TTS output is not a valid MP3 payload.")
        return value

    @model_validator(mode="after")
    def validate_size_match(self) -> TTSResult:
        if self.audio_size_bytes != len(self.audio_bytes):
            raise ValueError("audio_size_bytes must match audio_bytes length.")
        return self


class TTSPlaybackOutcome(_StrictFrozenModel):
    """Safe user-facing TTS playback outcome guaranteeing text-first fallback."""

    status: TTSStatus
    speaking_enabled: bool = True
    muted: bool = False
    text_fallback_available: Literal[True] = True
    language: SupportedLanguage
    voice: str = Field(min_length=1, max_length=80)
    provider: str = Field(min_length=1, max_length=60)
    audio_bytes: bytes | None = None
    audio_format: Literal["mp3"] | None = None
    mime_type: Literal["audio/mpeg"] | None = None
    audio_size_bytes: int | None = Field(default=None, ge=0, le=MAX_TTS_AUDIO_BYTES)
    warning: str | None = Field(default=None, max_length=500)
    stored_on_disk: Literal[False] = False

    @model_validator(mode="after")
    def validate_outcome_consistency(self) -> TTSPlaybackOutcome:
        if self.status == "synthesized":
            if self.audio_bytes is None or not _is_valid_mp3_bytes(self.audio_bytes):
                raise ValueError(
                    "synthesized TTSPlaybackOutcome must include valid audio_bytes."
                )
            if self.audio_format != "mp3" or self.mime_type != "audio/mpeg":
                raise ValueError("synthesized outcome must specify mp3/audio/mpeg.")
            if self.audio_size_bytes != len(self.audio_bytes):
                raise ValueError("audio_size_bytes must match audio_bytes length.")
        else:
            if self.audio_bytes is not None:
                raise ValueError("Non-synthesized TTSPlaybackOutcome cannot include audio_bytes.")
        return self


@runtime_checkable
class TTSProvider(Protocol):
    """Protocol for swappable TTS backends (sync + async)."""

    provider_name: str

    def synthesize(
        self,
        *,
        text: str,
        language: SupportedLanguage,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        """Synchronously synthesize spoken MP3 bytes in memory within timeout_seconds."""

    async def synthesize_async(
        self,
        *,
        text: str,
        language: SupportedLanguage,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        """Asynchronously synthesize spoken MP3 bytes in memory within timeout_seconds."""


class EdgeTTSProvider:
    """Free Microsoft Edge online neural TTS provider (`edge-tts`) supporting en, hi, bn."""

    provider_name = DEFAULT_TTS_PROVIDER_NAME

    @staticmethod
    def _build_communicate(
        *,
        text: str,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> edge_tts.Communicate:
        rate_str = _format_edge_rate(speed)
        int_timeout = max(1, math.ceil(timeout_seconds))
        return edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate_str,
            connect_timeout=min(int_timeout, 10),
            receive_timeout=int_timeout,
            max_retries=0,
        )

    @staticmethod
    def _append_audio_chunk(chunks: bytearray, chunk: Any) -> None:
        if isinstance(chunk, Mapping) and chunk.get("type") == "audio":
            data = chunk.get("data")
            if isinstance(data, (bytes, bytearray)):
                if len(chunks) + len(data) > MAX_TTS_AUDIO_BYTES:
                    raise TTSServiceError(
                        "Text-to-speech audio output exceeded safe size limit."
                    )
                chunks.extend(data)

    def synthesize(
        self,
        *,
        text: str,
        language: SupportedLanguage,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        communicate = self._build_communicate(
            text=text,
            voice=voice,
            speed=speed,
            timeout_seconds=timeout_seconds,
        )
        deadline = time.monotonic() + timeout_seconds
        chunks = bytearray()
        try:
            for chunk in communicate.stream_sync():
                if time.monotonic() > deadline:
                    logger.warning(
                        "Edge TTS synchronous synthesis timed out after %.1fs.",
                        timeout_seconds,
                    )
                    raise TTSServiceError("Text-to-speech request timed out safely.")
                self._append_audio_chunk(chunks, chunk)
        except TimeoutError as exc:
            logger.warning("Edge TTS synthesis timed out after %.1fs.", timeout_seconds)
            raise TTSServiceError("Text-to-speech request timed out safely.") from exc
        except TTSServiceError:
            raise
        except EdgeTTSException as exc:
            logger.warning("Edge TTS synthesis failed: %s", type(exc).__name__)
            raise TTSServiceError("Text-to-speech provider failed safely.") from exc
        except Exception as exc:
            logger.warning("Unexpected Edge TTS failure: %s", type(exc).__name__)
            raise TTSServiceError("Text-to-speech service is unavailable safely.") from exc

        audio = bytes(chunks)
        if not _is_valid_mp3_bytes(audio):
            raise TTSServiceError("Text-to-speech provider returned empty or invalid audio.")
        return audio

    async def synthesize_async(
        self,
        *,
        text: str,
        language: SupportedLanguage,
        voice: str,
        speed: float,
        timeout_seconds: float,
    ) -> bytes:
        communicate = self._build_communicate(
            text=text,
            voice=voice,
            speed=speed,
            timeout_seconds=timeout_seconds,
        )

        async def _collect_mp3() -> bytes:
            chunks = bytearray()
            async for chunk in communicate.stream():
                self._append_audio_chunk(chunks, chunk)
            return bytes(chunks)

        try:
            audio = await asyncio.wait_for(_collect_mp3(), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            logger.warning("Edge TTS synthesis timed out after %.1fs.", timeout_seconds)
            raise TTSServiceError("Text-to-speech request timed out safely.") from exc
        except TTSServiceError:
            raise
        except EdgeTTSException as exc:
            logger.warning("Edge TTS synthesis failed: %s", type(exc).__name__)
            raise TTSServiceError("Text-to-speech provider failed safely.") from exc
        except Exception as exc:
            logger.warning("Unexpected Edge TTS failure: %s", type(exc).__name__)
            raise TTSServiceError("Text-to-speech service is unavailable safely.") from exc

        if not _is_valid_mp3_bytes(audio):
            raise TTSServiceError("Text-to-speech provider returned empty or invalid audio.")
        return audio


def get_default_tts_provider() -> TTSProvider:
    """Resolve the active swappable TTS provider."""

    configured = os.getenv("TASKVERA_TTS_PROVIDER", DEFAULT_TTS_PROVIDER_NAME).strip().lower()
    if configured in ("", DEFAULT_TTS_PROVIDER_NAME, "edge-tts"):
        return EdgeTTSProvider()
    raise TTSServiceError(f"Unsupported TTS provider configured: {configured}")


def _validate_and_prepare_synthesis(
    text: str,
    *,
    language: str,
    voice: str | None,
    speed: float,
    timeout_seconds: float | None,
    allow_sensitive_speech: bool,
    protected_secrets: tuple[str, ...],
    contains_sensitive_data: bool,
    provider: TTSProvider | None,
) -> tuple[TTSRequest, str, str, float, TTSProvider]:
    req = TTSRequest(text=text, language=language, voice=voice, speed=speed)
    spoken_text = _prepare_spoken_text(req.text)
    if not spoken_text:
        raise ValueError("text contains no speakable content.")

    for text_variant in (req.text, spoken_text):
        sensitive_reason = _detect_sensitive_speech_issue(
            text_variant,
            protected_secrets=protected_secrets,
            contains_sensitive_data=contains_sensitive_data,
            allow_sensitive_speech=allow_sensitive_speech,
        )
        if sensitive_reason is not None:
            raise SensitiveSpeechBlockedError(sensitive_reason)

    resolved_timeout = _resolve_timeout_seconds(timeout_seconds)
    active_provider = provider if provider is not None else get_default_tts_provider()
    resolved_voice = req.voice or DEFAULT_TTS_VOICES[req.language]
    return req, spoken_text, resolved_voice, resolved_timeout, active_provider


def _build_tts_result(
    *,
    req: TTSRequest,
    spoken_text: str,
    resolved_voice: str,
    active_provider: TTSProvider,
    raw_audio: bytes,
) -> TTSResult:
    try:
        return TTSResult(
            provider=active_provider.provider_name,
            language=req.language,
            voice=resolved_voice,
            speed=req.speed,
            audio_bytes=raw_audio,
            audio_size_bytes=len(raw_audio),
            character_count=len(spoken_text),
        )
    except ValidationError as exc:
        logger.warning("Invalid synthesized TTS payload: %s", type(exc).__name__)
        raise TTSServiceError("Text-to-speech provider returned invalid audio output.") from exc


async def synthesize_speech_async(
    text: str,
    *,
    language: str = "en",
    voice: str | None = None,
    speed: float = 1.0,
    timeout_seconds: float | None = None,
    allow_sensitive_speech: bool = False,
    protected_secrets: tuple[str, ...] = (),
    contains_sensitive_data: bool = False,
    provider: TTSProvider | None = None,
) -> TTSResult:
    """
    Strictly validate and synthesize spoken MP3 audio asynchronously in memory for `en`, `hi`, or `bn`.

    Never stores audio files permanently on disk, never retries automatically,
    and refuses to vocalize protected secrets or withheld sensitive disclosures.
    """

    req, spoken_text, resolved_voice, resolved_timeout, active_provider = (
        _validate_and_prepare_synthesis(
            text,
            language=language,
            voice=voice,
            speed=speed,
            timeout_seconds=timeout_seconds,
            allow_sensitive_speech=allow_sensitive_speech,
            protected_secrets=protected_secrets,
            contains_sensitive_data=contains_sensitive_data,
            provider=provider,
        )
    )
    raw_audio = await active_provider.synthesize_async(
        text=spoken_text,
        language=req.language,
        voice=resolved_voice,
        speed=req.speed,
        timeout_seconds=resolved_timeout,
    )
    return _build_tts_result(
        req=req,
        spoken_text=spoken_text,
        resolved_voice=resolved_voice,
        active_provider=active_provider,
        raw_audio=raw_audio,
    )


def synthesize_speech(
    text: str,
    *,
    language: str = "en",
    voice: str | None = None,
    speed: float = 1.0,
    timeout_seconds: float | None = None,
    allow_sensitive_speech: bool = False,
    protected_secrets: tuple[str, ...] = (),
    contains_sensitive_data: bool = False,
    provider: TTSProvider | None = None,
) -> TTSResult:
    """Synchronously validate and synthesize single-turn in-memory speech."""

    req, spoken_text, resolved_voice, resolved_timeout, active_provider = (
        _validate_and_prepare_synthesis(
            text,
            language=language,
            voice=voice,
            speed=speed,
            timeout_seconds=timeout_seconds,
            allow_sensitive_speech=allow_sensitive_speech,
            protected_secrets=protected_secrets,
            contains_sensitive_data=contains_sensitive_data,
            provider=provider,
        )
    )
    raw_audio = active_provider.synthesize(
        text=spoken_text,
        language=req.language,
        voice=resolved_voice,
        speed=req.speed,
        timeout_seconds=resolved_timeout,
    )
    return _build_tts_result(
        req=req,
        spoken_text=spoken_text,
        resolved_voice=resolved_voice,
        active_provider=active_provider,
        raw_audio=raw_audio,
    )


def _prepare_safe_tts_precheck(
    text: str,
    *,
    language: str,
    voice: str | None,
    speed: float,
    speaking_enabled: bool,
    muted: bool,
    allow_sensitive_speech: bool,
    contains_sensitive_data: bool,
    provider: TTSProvider | None,
) -> tuple[str, SupportedLanguage, str, float, str] | TTSPlaybackOutcome:
    if not isinstance(speaking_enabled, bool) or not isinstance(muted, bool):
        raise ValueError("speaking_enabled and muted must be booleans.")
    if not isinstance(allow_sensitive_speech, bool) or not isinstance(
        contains_sensitive_data, bool
    ):
        raise ValueError(
            "allow_sensitive_speech and contains_sensitive_data must be booleans."
        )

    cleaned_text = _validate_clean_text(text, "text")
    norm_lang, resolved_voice = resolve_tts_voice(language, voice)
    validated_speed = _validate_speed(speed)
    provider_name = (
        provider.provider_name if provider is not None else DEFAULT_TTS_PROVIDER_NAME
    )

    if muted:
        return TTSPlaybackOutcome(
            status="skipped_muted",
            speaking_enabled=speaking_enabled,
            muted=True,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning="Spoken playback is muted; text response remains available.",
        )

    if not speaking_enabled:
        return TTSPlaybackOutcome(
            status="skipped_disabled",
            speaking_enabled=False,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning="Spoken playback is disabled; text response remains available.",
        )

    if len(cleaned_text) > MAX_TTS_TEXT_LENGTH:
        return TTSPlaybackOutcome(
            status="skipped_text_too_long",
            speaking_enabled=True,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning=(
                f"Response exceeds {MAX_TTS_TEXT_LENGTH}-character spoken limit; "
                "text response remains available."
            ),
        )

    return cleaned_text, norm_lang, resolved_voice, validated_speed, provider_name


async def synthesize_speech_safe_async(
    text: str,
    *,
    language: str = "en",
    voice: str | None = None,
    speed: float = 1.0,
    speaking_enabled: bool = True,
    muted: bool = False,
    timeout_seconds: float | None = None,
    allow_sensitive_speech: bool = False,
    protected_secrets: tuple[str, ...] = (),
    contains_sensitive_data: bool = False,
    provider: TTSProvider | None = None,
) -> TTSPlaybackOutcome:
    """
    Async variant of optional spoken playback with guaranteed safe text-only fallback.
    """

    precheck = _prepare_safe_tts_precheck(
        text,
        language=language,
        voice=voice,
        speed=speed,
        speaking_enabled=speaking_enabled,
        muted=muted,
        allow_sensitive_speech=allow_sensitive_speech,
        contains_sensitive_data=contains_sensitive_data,
        provider=provider,
    )
    if isinstance(precheck, TTSPlaybackOutcome):
        return precheck

    cleaned_text, norm_lang, resolved_voice, validated_speed, provider_name = precheck
    try:
        result = await synthesize_speech_async(
            cleaned_text,
            language=norm_lang,
            voice=resolved_voice,
            speed=validated_speed,
            timeout_seconds=timeout_seconds,
            allow_sensitive_speech=allow_sensitive_speech,
            protected_secrets=protected_secrets,
            contains_sensitive_data=contains_sensitive_data,
            provider=provider,
        )
    except SensitiveSpeechBlockedError as exc:
        return TTSPlaybackOutcome(
            status="skipped_sensitive_content",
            speaking_enabled=True,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning=str(exc),
        )
    except TTSServiceError as exc:
        return TTSPlaybackOutcome(
            status="unavailable_fallback",
            speaking_enabled=True,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning=f"{exc} Showing text response only.",
        )

    return TTSPlaybackOutcome(
        status="synthesized",
        speaking_enabled=True,
        muted=False,
        language=result.language,
        voice=result.voice,
        provider=result.provider,
        audio_bytes=result.audio_bytes,
        audio_format=result.audio_format,
        mime_type=result.mime_type,
        audio_size_bytes=result.audio_size_bytes,
    )


def synthesize_speech_safe(
    text: str,
    *,
    language: str = "en",
    voice: str | None = None,
    speed: float = 1.0,
    speaking_enabled: bool = True,
    muted: bool = False,
    timeout_seconds: float | None = None,
    allow_sensitive_speech: bool = False,
    protected_secrets: tuple[str, ...] = (),
    contains_sensitive_data: bool = False,
    provider: TTSProvider | None = None,
) -> TTSPlaybackOutcome:
    """Synchronous optional spoken playback with guaranteed safe text-only fallback."""

    precheck = _prepare_safe_tts_precheck(
        text,
        language=language,
        voice=voice,
        speed=speed,
        speaking_enabled=speaking_enabled,
        muted=muted,
        allow_sensitive_speech=allow_sensitive_speech,
        contains_sensitive_data=contains_sensitive_data,
        provider=provider,
    )
    if isinstance(precheck, TTSPlaybackOutcome):
        return precheck

    cleaned_text, norm_lang, resolved_voice, validated_speed, provider_name = precheck
    try:
        result = synthesize_speech(
            cleaned_text,
            language=norm_lang,
            voice=resolved_voice,
            speed=validated_speed,
            timeout_seconds=timeout_seconds,
            allow_sensitive_speech=allow_sensitive_speech,
            protected_secrets=protected_secrets,
            contains_sensitive_data=contains_sensitive_data,
            provider=provider,
        )
    except SensitiveSpeechBlockedError as exc:
        return TTSPlaybackOutcome(
            status="skipped_sensitive_content",
            speaking_enabled=True,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning=str(exc),
        )
    except TTSServiceError as exc:
        return TTSPlaybackOutcome(
            status="unavailable_fallback",
            speaking_enabled=True,
            muted=False,
            language=norm_lang,
            voice=resolved_voice,
            provider=provider_name,
            warning=f"{exc} Showing text response only.",
        )

    return TTSPlaybackOutcome(
        status="synthesized",
        speaking_enabled=True,
        muted=False,
        language=result.language,
        voice=result.voice,
        provider=result.provider,
        audio_bytes=result.audio_bytes,
        audio_format=result.audio_format,
        mime_type=result.mime_type,
        audio_size_bytes=result.audio_size_bytes,
    )
