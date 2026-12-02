from collections.abc import Mapping
import logging
import math
import os
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from unittest.mock import NonCallableMock

import httpx
from groq import APITimeoutError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.services import groq_service
from app.services.groq_service import GroqServiceError


logger = logging.getLogger(__name__)

DEFAULT_STT_MODEL = "whisper-large-v3-turbo"
_INITIAL_ENV_STT_MODEL = (os.getenv("GROQ_STT_MODEL") or "").strip()
GROQ_STT_MODEL = _INITIAL_ENV_STT_MODEL or DEFAULT_STT_MODEL
_DEFAULT_RESOLVED_STT_MODEL = GROQ_STT_MODEL

MAX_AUDIO_FILE_SIZE = 10 * 1024 * 1024  # 10 MB initial limit
MAX_FILENAME_LENGTH = 500
MAX_MODEL_NAME_LENGTH = 200
MAX_TRANSCRIPT_LENGTH = 20000
MAX_AUDIO_SIGNATURE_SCAN_BYTES = 4096

SupportedSTTLanguage = Literal["en", "hi", "bn"]
SupportedAudioFormat = Literal[
    "wav",
    "mp3",
    "m4a",
    "ogg",
    "flac",
    "webm",
    "mp4",
    "mpeg",
    "mpga",
]

SUPPORTED_STT_LANGUAGES: frozenset[str] = frozenset({"en", "hi", "bn"})

SUPPORTED_AUDIO_EXTENSIONS: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
}

_WHISPER_LANGUAGE_ALIASES: dict[str, str] = {
    "english": "en",
    "en": "en",
    "hindi": "hi",
    "hi": "hi",
    "bengali": "bn",
    "bangla": "bn",
    "bn": "bn",
    "arabic": "ar",
    "chinese": "zh",
    "french": "fr",
    "german": "de",
    "gujarati": "gu",
    "italian": "it",
    "japanese": "ja",
    "kannada": "kn",
    "korean": "ko",
    "malayalam": "ml",
    "marathi": "mr",
    "nepali": "ne",
    "oriya": "or",
    "odia": "or",
    "portuguese": "pt",
    "punjabi": "pa",
    "russian": "ru",
    "spanish": "es",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}


class SpeechToTextProviderMetadata(BaseModel):
    """
    Sanitized metadata returned by the upstream Groq Whisper provider.

    Groq Whisper does not return a reliable overall transcription confidence
    field, so `confidence` remains `None` and is never invented.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["groq"] = "groq"
    response_format: Literal["verbose_json"] = "verbose_json"
    task: str | None = Field(default=None, max_length=50)
    provider_language: str | None = Field(default=None, max_length=100)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    segment_count: int | None = Field(default=None, ge=0)
    confidence: Literal[None] = None
    request_id: str | None = Field(default=None, max_length=200)


class SpeechToTextResult(BaseModel):
    """
    Validated Speech-to-Text result returned by TaskVera's STT foundation.

    Voice transcription produces text data only. It is never treated as user
    approval and never authorizes an external action.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_LENGTH)
    requested_language: SupportedSTTLanguage | None = None
    detected_language: str | None = Field(default=None, max_length=50)
    language_detection_mode: Literal["explicit", "auto"]
    model: str = Field(min_length=1, max_length=MAX_MODEL_NAME_LENGTH)
    filename: str = Field(min_length=1, max_length=MAX_FILENAME_LENGTH)
    audio_format: SupportedAudioFormat
    audio_size_bytes: int = Field(ge=1, le=MAX_AUDIO_FILE_SIZE)
    translated: Literal[False] = False
    provider_metadata: SpeechToTextProviderMetadata
    transcript_only: Literal[True] = True
    requires_user_review: Literal[True] = True
    is_user_approval: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    action_authorized: Literal[False] = False


_NON_AUDIO_BINARY_MAGICS: tuple[bytes, ...] = (
    b"%PDF-",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
)

_NON_AUDIO_TEXT_PREFIXES: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<script",
    b"<?xml",
    b"<svg",
    b"#!/",
)

_ISO_BMFF_BOXES: frozenset[bytes] = frozenset({
    b"ftyp",
    b"moov",
    b"mdat",
    b"free",
    b"wide",
    b"skip",
})


def _is_wav_signature(header: bytes) -> bool:
    return (
        len(header) >= 12
        and header[:4] in (b"RIFF", b"RF64")
        and header[8:12] == b"WAVE"
    )


def _is_ogg_signature(header: bytes) -> bool:
    return header.startswith(b"OggS")


def _is_flac_native_signature(header: bytes) -> bool:
    return header.startswith(b"fLaC")


def _is_webm_signature(header: bytes) -> bool:
    return header.startswith(b"\x1a\x45\xdf\xa3")


def _is_mp4_family_signature(header: bytes) -> bool:
    return len(header) >= 12 and header[4:8] in _ISO_BMFF_BOXES


def _has_mpeg_audio_sync(header: bytes) -> bool:
    limit = len(header) - 3
    for idx in range(max(0, limit)):
        b0 = header[idx]
        if b0 != 0xFF:
            continue
        b1 = header[idx + 1]
        b2 = header[idx + 2]
        if (
            (b1 & 0xE0) == 0xE0
            and (b1 & 0x18) != 0x08
            and (b1 & 0x06) != 0x00
            and (b2 & 0xF0) != 0xF0
            and (b2 & 0x0C) != 0x0C
        ):
            return True
    return False


def _has_mpeg_system_header(header: bytes) -> bool:
    if header.startswith((b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3", b"\x00\x00\x01\xbb")):
        return True
    return (
        len(header) >= 377
        and header[0] == 0x47
        and header[188] == 0x47
        and header[376] == 0x47
    )


def _validate_audio_signature(
    audio_bytes: bytes,
    audio_format: SupportedAudioFormat,
) -> None:
    """
    Perform conservative container/frame header checks without full codec decoding.

    This blocks disguised non-audio files and container/extension mismatches, while
    avoiding false rejections of valid format variants. Passing signature checks
    does not guarantee that the entire audio stream is uncorrupted or decodable.
    """

    header = audio_bytes[:MAX_AUDIO_SIGNATURE_SCAN_BYTES]
    stripped_lower = header.lstrip().lower()

    if any(header.startswith(sig) for sig in _NON_AUDIO_BINARY_MAGICS) or any(
        stripped_lower.startswith(prefix) for prefix in _NON_AUDIO_TEXT_PREFIXES
    ):
        raise ValueError("Audio file signature indicates non-audio content.")

    is_wav = _is_wav_signature(header)
    is_ogg = _is_ogg_signature(header)
    is_flac_native = _is_flac_native_signature(header)
    is_webm = _is_webm_signature(header)
    is_mp4 = _is_mp4_family_signature(header)
    has_id3 = header.startswith(b"ID3")

    if audio_format == "wav":
        if not is_wav:
            raise ValueError("Invalid audio file signature for '.wav' format.")
        return

    if audio_format == "ogg":
        if not is_ogg:
            raise ValueError("Invalid audio file signature for '.ogg' format.")
        return

    if audio_format == "flac":
        if not (is_flac_native or is_ogg):
            raise ValueError("Invalid audio file signature for '.flac' format.")
        return

    if audio_format == "webm":
        if not is_webm:
            raise ValueError("Invalid audio file signature for '.webm' format.")
        return

    if audio_format in ("m4a", "mp4"):
        if not is_mp4:
            raise ValueError(f"Invalid audio file signature for '.{audio_format}' format.")
        return

    if is_wav or is_ogg or is_flac_native or is_webm or is_mp4:
        raise ValueError(
            f"Audio file content signature does not match '.{audio_format}' format."
        )

    if audio_format in ("mp3", "mpga"):
        if not (has_id3 or _has_mpeg_audio_sync(header)):
            raise ValueError(f"Invalid audio file signature for '.{audio_format}' format.")
        return

    if audio_format == "mpeg":
        if not (
            has_id3
            or _has_mpeg_system_header(header)
            or _has_mpeg_audio_sync(header)
        ):
            raise ValueError("Invalid audio file signature for '.mpeg' format.")


def _sanitize_audio_filename(filename: str) -> str:
    """Validate filename against control chars/path traversal and return safe basename."""

    if not isinstance(filename, str):
        raise ValueError("A valid audio filename is required.")

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in filename):
        raise ValueError("Audio filename contains invalid control characters.")

    cleaned = filename.strip()
    if not cleaned or len(cleaned) > MAX_FILENAME_LENGTH:
        raise ValueError("A valid audio filename is required.")

    normalized = cleaned.replace("\\", "/")
    if normalized.endswith("/"):
        raise ValueError("A valid audio filename is required.")

    raw_parts = [part for part in normalized.split("/") if part]
    if ".." in raw_parts:
        raise ValueError("Audio filename cannot contain path traversal sequences.")

    safe_name = PurePosixPath(normalized).name
    if not safe_name or safe_name in {".", ".."} or safe_name.startswith("."):
        raise ValueError("A valid audio filename is required.")

    if "/" in safe_name or "\\" in safe_name:
        raise ValueError("Audio filename cannot contain directory separators.")

    return safe_name


def _validate_audio_input(
    audio_bytes: bytes,
    filename: str,
) -> tuple[str, SupportedAudioFormat, str]:
    """Validate audio payload bytes, size bounds, filename, extension, and header signature."""

    if not isinstance(audio_bytes, bytes):
        raise ValueError("Audio input must be provided as bytes.")

    if not audio_bytes:
        raise ValueError("Audio file is empty and cannot be transcribed.")

    if len(audio_bytes) > MAX_AUDIO_FILE_SIZE:
        raise ValueError("Audio file exceeds the 10 MB size limit.")

    safe_name = _sanitize_audio_filename(filename)

    extension = Path(safe_name).suffix.lower()
    mime_type = SUPPORTED_AUDIO_EXTENSIONS.get(extension)
    if mime_type is None:
        supported_list = ", ".join(sorted(ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format. Supported formats: {supported_list}."
        )

    audio_format: SupportedAudioFormat = extension.lstrip(".")  # type: ignore[assignment]
    _validate_audio_signature(audio_bytes, audio_format)
    return safe_name, audio_format, mime_type


def _validate_requested_language(
    language: str | None,
) -> SupportedSTTLanguage | None:
    """Validate optional ISO-639-1 language selection against supported languages."""

    if language is None:
        return None

    if not isinstance(language, str):
        raise ValueError("Language must be a supported ISO-639-1 code string or None.")

    normalized = language.strip().lower()
    if not normalized:
        raise ValueError(
            "Language cannot be blank. Omit language for automatic detection, or use 'en', 'hi', or 'bn'."
        )

    if normalized not in SUPPORTED_STT_LANGUAGES:
        raise ValueError(
            "Unsupported language selection. Supported languages are: 'en' (English), 'hi' (Hindi), and 'bn' (Bengali)."
        )

    return normalized  # type: ignore[return-value]


def _resolve_stt_model() -> str:
    """Resolve the active Groq STT model from module config or GROQ_STT_MODEL env var."""

    if GROQ_STT_MODEL != _DEFAULT_RESOLVED_STT_MODEL:
        candidate = GROQ_STT_MODEL
    else:
        env_model = os.getenv("GROQ_STT_MODEL")
        candidate = env_model.strip() if isinstance(env_model, str) and env_model.strip() else GROQ_STT_MODEL

    if not isinstance(candidate, str) or any(ch in candidate for ch in ("\x00", "\r", "\n")):
        raise GroqServiceError("Invalid Groq speech-to-text model configuration.")

    cleaned = candidate.strip()
    if not cleaned or len(cleaned) > MAX_MODEL_NAME_LENGTH:
        raise GroqServiceError("Invalid Groq speech-to-text model configuration.")

    return cleaned


def _get_groq_client() -> Any:
    """Verify shared Groq configuration and return the configured SDK client."""

    api_key = getattr(groq_service, "GROQ_API_KEY", None)
    if not isinstance(api_key, str) or not api_key.strip():
        raise GroqServiceError(
            "Groq API key is missing or not configured. Check GROQ_API_KEY."
        )

    if "GROQ_API_KEY" in os.environ:
        env_key = os.environ.get("GROQ_API_KEY")
        if not isinstance(env_key, str) or not env_key.strip():
            raise GroqServiceError(
                "Groq API key is missing or not configured. Check GROQ_API_KEY."
            )

    client = getattr(groq_service, "client", None)
    if client is None or getattr(client, "audio", None) is None:
        raise GroqServiceError("Groq speech recognition client is unavailable.")

    return client


def _normalize_provider_language(raw_language: str | None) -> tuple[str | None, str | None]:
    """Normalize provider-reported language without inventing values."""

    if raw_language is None:
        return None, None

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_language):
        raise GroqServiceError(
            "The speech recognition service returned malformed language metadata."
        )

    cleaned = raw_language.strip()
    if not cleaned:
        return None, None

    if len(cleaned) > 100:
        raise GroqServiceError(
            "The speech recognition service returned malformed language metadata."
        )

    lowered = cleaned.lower()
    normalized = _WHISPER_LANGUAGE_ALIASES.get(lowered, lowered)
    if len(normalized) > 50:
        raise GroqServiceError(
            "The speech recognition service returned malformed language metadata."
        )

    return normalized, cleaned


def _extract_response_mapping(response: Any) -> dict[str, Any]:
    """Extract a uniform mapping from a Groq SDK model, mapping, or mock response."""

    if response is None or isinstance(
        response,
        (str, bytes, bytearray, int, float, bool, list, tuple, set),
    ):
        raise GroqServiceError(
            "The speech recognition service returned a malformed response."
        )

    if isinstance(response, Mapping):
        return dict(response)

    if isinstance(response, BaseModel):
        return response.model_dump()

    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump) and not isinstance(response, NonCallableMock):
        dumped = model_dump()
        if not isinstance(dumped, Mapping):
            raise GroqServiceError(
                "The speech recognition service returned a malformed response."
            )
        return dict(dumped)

    extracted: dict[str, Any] = {}
    for attr in ("text", "language", "duration", "task", "segments", "confidence", "x_groq"):
        val = getattr(response, attr, None)
        if isinstance(val, NonCallableMock):
            # Ignore unconfigured child Mock attributes while keeping explicit attributes.
            if attr in getattr(response, "__dict__", {}):
                extracted[attr] = val
            continue
        if val is not None or attr == "text":
            extracted[attr] = val

    extra = getattr(response, "model_extra", None)
    if isinstance(extra, Mapping):
        for key, val in extra.items():
            if key not in extracted:
                extracted[key] = val

    return extracted


def _parse_provider_response(
    response: Any,
) -> tuple[str, str | None, SpeechToTextProviderMetadata]:
    """Strictly validate Groq Whisper output and ensure no translation or truncation occurred."""

    data = _extract_response_mapping(response)

    raw_text = data.get("text")
    if not isinstance(raw_text, str) or "\x00" in raw_text or not raw_text.strip():
        raise GroqServiceError(
            "The speech recognition service returned an empty or invalid transcript."
        )
    if len(raw_text) > MAX_TRANSCRIPT_LENGTH * 2:
        raise GroqServiceError(
            "Transcribed audio exceeds the maximum supported transcript length."
        )
    cleaned_text = raw_text.strip()
    if len(cleaned_text) > MAX_TRANSCRIPT_LENGTH:
        raise GroqServiceError(
            "Transcribed audio exceeds the maximum supported transcript length."
        )

    raw_task = data.get("task")
    task_str: str | None = None
    if raw_task is not None:
        if not isinstance(raw_task, str) or not raw_task.strip() or len(raw_task.strip()) > 50:
            raise GroqServiceError(
                "The speech recognition service returned malformed task metadata."
            )
        task_str = raw_task.strip().lower()
        if task_str != "transcribe":
            raise GroqServiceError(
                "Speech recognition returned translated or unsupported task output."
            )

    raw_language = data.get("language")
    if raw_language is not None and not isinstance(raw_language, str):
        raise GroqServiceError(
            "The speech recognition service returned malformed language metadata."
        )
    detected_language, provider_language = _normalize_provider_language(raw_language)

    raw_duration = data.get("duration")
    duration_seconds: float | None = None
    if raw_duration is not None:
        if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            raise GroqServiceError(
                "The speech recognition service returned malformed duration metadata."
            )
        if not math.isfinite(float(raw_duration)) or float(raw_duration) < 0:
            raise GroqServiceError(
                "The speech recognition service returned malformed duration metadata."
            )
        duration_seconds = float(raw_duration)

    raw_segments = data.get("segments")
    segment_count: int | None = None
    if raw_segments is not None:
        if not isinstance(raw_segments, (list, tuple)):
            raise GroqServiceError(
                "The speech recognition service returned malformed segment metadata."
            )
        segment_count = len(raw_segments)

    request_id: str | None = None
    raw_x_groq = data.get("x_groq")
    if raw_x_groq is not None:
        if not isinstance(raw_x_groq, Mapping):
            raise GroqServiceError(
                "The speech recognition service returned malformed provider metadata."
            )
        req_id = raw_x_groq.get("id")
        if req_id is not None:
            if (
                not isinstance(req_id, str)
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in req_id)
                or len(req_id.strip()) > 200
            ):
                raise GroqServiceError(
                    "The speech recognition service returned malformed request metadata."
                )
            if req_id.strip():
                request_id = req_id.strip()

    try:
        metadata = SpeechToTextProviderMetadata(
            task=task_str,
            provider_language=provider_language,
            duration_seconds=duration_seconds,
            segment_count=segment_count,
            confidence=None,
            request_id=request_id,
        )
    except ValidationError:
        raise GroqServiceError(
            "The speech recognition service returned a malformed response."
        ) from None

    return cleaned_text, detected_language, metadata


def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    language: str | None = None,
) -> dict[str, Any]:
    """
    Transcribe in-memory audio into original-language text using Groq Whisper.

    Supports English ('en'), Hindi ('hi'), and Bengali ('bn'), or automatic
    language detection when language=None. Performs extension and basic container/
    frame signature checks (which do not guarantee full audio decodability),
    never persists audio to disk, never translates speech forcibly into English,
    and never treats voice recordings as user approval or action authorization.
    """

    safe_filename, audio_format, mime_type = _validate_audio_input(audio_bytes, filename)
    requested_language = _validate_requested_language(language)
    model_name = _resolve_stt_model()
    client = _get_groq_client()

    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "file": (safe_filename, audio_bytes, mime_type),
        "response_format": "verbose_json",
    }
    if requested_language is not None:
        request_kwargs["language"] = requested_language

    try:
        raw_response = client.audio.transcriptions.create(**request_kwargs)
    except (APITimeoutError, TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("Groq STT request timed out: %s", type(exc).__name__)
        raise GroqServiceError(
            "Speech recognition timed out. Please try again."
        ) from None
    except GroqServiceError:
        raise
    except Exception as exc:
        logger.error("Groq STT request failed: %s", type(exc).__name__)
        raise GroqServiceError(
            "The speech recognition service is temporarily unavailable. Please try again."
        ) from None

    transcript_text, detected_language, provider_metadata = _parse_provider_response(
        raw_response
    )

    logger.info(
        "Groq STT completed: model=%s audio_format=%s size_bytes=%d detected_language=%s",
        model_name,
        audio_format,
        len(audio_bytes),
        detected_language or "unknown",
    )

    try:
        result = SpeechToTextResult(
            text=transcript_text,
            requested_language=requested_language,
            detected_language=detected_language,
            language_detection_mode="explicit" if requested_language is not None else "auto",
            model=model_name,
            filename=safe_filename,
            audio_format=audio_format,
            audio_size_bytes=len(audio_bytes),
            provider_metadata=provider_metadata,
        )
    except ValidationError:
        raise GroqServiceError(
            "The speech recognition service returned a malformed response."
        ) from None

    return result.model_dump()
