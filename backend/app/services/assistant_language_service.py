from collections.abc import Mapping
import re
from typing import Any, Literal, Self
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator


SupportedLanguage = Literal["en", "hi", "bn"]
SUPPORTED_LANGUAGES: tuple[SupportedLanguage, ...] = ("en", "hi", "bn")
_SUPPORTED_LANGUAGE_SET: frozenset[str] = frozenset(SUPPORTED_LANGUAGES)
DEFAULT_RESPONSE_LANGUAGE: SupportedLanguage = "en"

# Conservative Unicode script thresholds (alphabetic letters only; digits,
# punctuation, whitespace, and combining marks are excluded).
MIN_PURE_INDIC_ALPHA_CHARS = 2
MIN_MIXED_INDIC_ALPHA_CHARS = 5
MIN_MIXED_INDIC_RATIO = 0.30
_MIN_MIXED_INDIC_PERCENT = 30

# Max STT language-tag length matches the regex budget exactly:
# 2-16 char primary subtag + up to 3 subtags of 2-8 chars (capped at 32 total).
MAX_STT_LANGUAGE_TAG_LENGTH = 32
_LANGUAGE_TAG_PATTERN = re.compile(
    r"^[A-Za-z]{2,16}(?:[-_][A-Za-z0-9]{2,8}){0,3}$"
)

ScriptType = Literal["latin", "devanagari", "bengali", "mixed", "other", "none"]
MixedScriptPair = Literal["devanagari_latin", "bengali_latin", "multi_script"]
InputResolutionSource = Literal[
    "stt_metadata",
    "explicit_input_language",
    "unicode_script",
    "unknown",
]
ResponseLanguageSource = Literal[
    "preferred_response_language",
    "resolved_input_language",
    "default_fallback",
]

_STT_SUPPORTED_ALIASES: dict[str, SupportedLanguage] = {
    "en": "en",
    "english": "en",
    "hi": "hi",
    "hindi": "hi",
    "bn": "bn",
    "bengali": "bn",
    "bangla": "bn",
}

_STT_SUPPORTED_PRIMARY_SUBTAGS: dict[str, SupportedLanguage] = {
    "en": "en",
    "hi": "hi",
    "bn": "bn",
}


def _clean_language_string(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string language code.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field_name} contains invalid control characters.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank.")
    return cleaned


def validate_supported_language(
    language: str | None,
    *,
    field_name: str = "language",
) -> SupportedLanguage | None:
    """
    Strictly validate an explicit TaskVera language code ('en', 'hi', or 'bn').

    Returns None when omitted; raises ValueError for invalid or unsupported codes.
    """

    cleaned = _clean_language_string(language, field_name)
    if cleaned is None:
        return None

    normalized = cleaned.lower()
    if normalized not in _SUPPORTED_LANGUAGE_SET:
        raise ValueError(
            f"Unsupported {field_name}: '{cleaned}'. Supported languages are 'en', 'hi', and 'bn'."
        )
    return normalized  # type: ignore[return-value]


def validate_stt_detected_language_tag(
    language: str | None,
    *,
    field_name: str = "stt_detected_language",
) -> str | None:
    """
    Validate compact non-sensitive STT detected language metadata (e.g., 'en',
    'hi-IN', 'bn-BD', 'fr', 'hindi').

    Accepts valid compact tags within MAX_STT_LANGUAGE_TAG_LENGTH (32) so
    unsupported upstream languages trigger safe fallback downstream, while
    rejecting malformed tags, whitespace, control characters, and prose.
    """

    cleaned = _clean_language_string(language, field_name)
    if cleaned is None:
        return None
    if len(cleaned) > MAX_STT_LANGUAGE_TAG_LENGTH:
        raise ValueError(
            f"{field_name} exceeds maximum length ({MAX_STT_LANGUAGE_TAG_LENGTH})."
        )
    if not _LANGUAGE_TAG_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"{field_name} must be a valid compact language code or tag."
        )
    return cleaned.lower()


def _normalize_validated_stt_tag(tag: str | None) -> SupportedLanguage | None:
    """Map an already-validated lowercase STT tag or regional subtag to en/hi/bn or None."""

    if tag is None:
        return None
    if tag in _STT_SUPPORTED_ALIASES:
        return _STT_SUPPORTED_ALIASES[tag]
    primary_subtag = re.split(r"[-_]", tag, maxsplit=1)[0]
    return _STT_SUPPORTED_PRIMARY_SUBTAGS.get(primary_subtag)


def normalize_stt_detected_language(
    language: str | None,
) -> SupportedLanguage | None:
    """
    Validate and normalize an STT-detected language or regional tag ('hi-IN',
    'bn-BD', 'en-US', 'hindi', etc.) into a supported TaskVera code.

    Returns None safely when STT metadata is absent or reports an unsupported language.
    """

    cleaned_tag = validate_stt_detected_language_tag(
        language, field_name="stt_detected_language"
    )
    return _normalize_validated_stt_tag(cleaned_tag)


class _StrictFrozenLanguageModel(BaseModel):
    """
    Frozen Pydantic base that re-runs full field and model invariant validation
    when `model_copy(update=...)` or `model_copy(deep=True)` is called.
    """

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
                if isinstance(val, BaseModel):
                    merged[key] = val.model_dump()
                elif isinstance(val, (list, tuple)):
                    merged[key] = [
                        item.model_dump() if isinstance(item, BaseModel) else item
                        for item in val
                    ]
                else:
                    merged[key] = val
        return type(self).model_validate(merged)


def _indic_mixed_passes_threshold(indic_count: int, latin_count: int) -> bool:
    total = indic_count + latin_count
    if total <= 0 or indic_count < MIN_MIXED_INDIC_ALPHA_CHARS:
        return False
    return (indic_count * 100) >= (_MIN_MIXED_INDIC_PERCENT * total)


class ScriptDetectionResult(_StrictFrozenLanguageModel):
    """
    Deterministic Unicode alphabetic-script analysis result.

    Counts only Unicode alphabetic characters (`category` starting with `L`);
    punctuation, whitespace, digits, and combining marks are excluded.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    primary_script: ScriptType
    scripts_present: tuple[str, ...] = ()
    is_mixed_script: bool = False
    mixed_script_pair: MixedScriptPair | None = None
    devanagari_char_count: int = Field(default=0, ge=0)
    bengali_char_count: int = Field(default=0, ge=0)
    latin_char_count: int = Field(default=0, ge=0)
    other_script_char_count: int = Field(default=0, ge=0)
    reliable_language: SupportedLanguage | None = None
    is_uncertain: bool = True

    @model_validator(mode="after")
    def validate_script_invariants(self) -> "ScriptDetectionResult":
        expected_present: list[str] = []
        if self.devanagari_char_count > 0:
            expected_present.append("devanagari")
        if self.bengali_char_count > 0:
            expected_present.append("bengali")
        if self.latin_char_count > 0:
            expected_present.append("latin")
        if self.other_script_char_count > 0:
            expected_present.append("other")

        if set(self.scripts_present) != set(expected_present) or len(self.scripts_present) != len(expected_present):
            raise ValueError("scripts_present must match non-zero script alphabetic character counts.")

        expected_mixed = len(expected_present) > 1
        if self.is_mixed_script != expected_mixed:
            raise ValueError("is_mixed_script is inconsistent with detected scripts.")

        if not expected_present:
            if (
                self.primary_script != "none"
                or self.mixed_script_pair is not None
                or self.reliable_language is not None
                or not self.is_uncertain
            ):
                raise ValueError("Empty script state has inconsistent metadata.")
            return self

        if not expected_mixed:
            only_script = expected_present[0]
            if self.primary_script != only_script or self.mixed_script_pair is not None:
                raise ValueError("Single-script primary_script or mixed_script_pair is inconsistent.")
            if only_script == "devanagari":
                expected_reliable = (
                    "hi" if self.devanagari_char_count >= MIN_PURE_INDIC_ALPHA_CHARS else None
                )
            elif only_script == "bengali":
                expected_reliable = (
                    "bn" if self.bengali_char_count >= MIN_PURE_INDIC_ALPHA_CHARS else None
                )
            else:
                expected_reliable = None
        else:
            if self.primary_script != "mixed":
                raise ValueError("Mixed-script result must use primary_script='mixed'.")
            present_set = set(expected_present)
            if present_set == {"devanagari", "latin"}:
                if self.mixed_script_pair != "devanagari_latin":
                    raise ValueError("mixed_script_pair must be 'devanagari_latin'.")
                expected_reliable = (
                    "hi"
                    if _indic_mixed_passes_threshold(
                        self.devanagari_char_count, self.latin_char_count
                    )
                    else None
                )
            elif present_set == {"bengali", "latin"}:
                if self.mixed_script_pair != "bengali_latin":
                    raise ValueError("mixed_script_pair must be 'bengali_latin'.")
                expected_reliable = (
                    "bn"
                    if _indic_mixed_passes_threshold(
                        self.bengali_char_count, self.latin_char_count
                    )
                    else None
                )
            else:
                if self.mixed_script_pair != "multi_script":
                    raise ValueError("mixed_script_pair must be 'multi_script'.")
                expected_reliable = None

        if self.reliable_language != expected_reliable:
            raise ValueError("reliable_language does not match script detection thresholds.")
        if self.is_uncertain != (expected_reliable is None):
            raise ValueError("is_uncertain must match whether reliable_language is None.")

        return self


class InputLanguageResolution(_StrictFrozenLanguageModel):
    """Structured resolution of input language with source and uncertainty tracking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resolved_language: SupportedLanguage | None = None
    resolution_source: InputResolutionSource
    is_uncertain: bool
    stt_detected_language_raw: str | None = None
    stt_normalized_language: SupportedLanguage | None = None
    explicit_input_language: SupportedLanguage | None = None
    script_detection: ScriptDetectionResult
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_resolution_invariants(self) -> "InputLanguageResolution":
        if self.resolution_source == "unknown":
            if self.resolved_language is not None or not self.is_uncertain:
                raise ValueError("unknown resolution_source must have resolved_language=None and is_uncertain=True.")
            if (
                self.stt_normalized_language is not None
                or self.explicit_input_language is not None
                or self.script_detection.reliable_language is not None
            ):
                raise ValueError("unknown resolution_source cannot coexist with a reliable language signal.")
        else:
            if self.resolved_language is None or self.is_uncertain:
                raise ValueError("Resolved input language must be non-None and have is_uncertain=False.")
            if (
                self.resolution_source == "stt_metadata"
                and self.stt_normalized_language != self.resolved_language
            ):
                raise ValueError("stt_metadata resolution must match stt_normalized_language.")
            if (
                self.resolution_source == "explicit_input_language"
                and self.explicit_input_language != self.resolved_language
            ):
                raise ValueError("explicit_input_language resolution must match explicit_input_language.")
            if (
                self.resolution_source == "unicode_script"
                and self.script_detection.reliable_language != self.resolved_language
            ):
                raise ValueError("unicode_script resolution must match script_detection.reliable_language.")
        return self


class LanguagePreferencesResolution(_StrictFrozenLanguageModel):
    """Combined resolved input and response language metadata (kept strictly separate)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_language: SupportedLanguage | None = None
    input_resolution_source: InputResolutionSource
    input_is_uncertain: bool
    is_mixed_script: bool
    response_language: SupportedLanguage
    response_language_source: ResponseLanguageSource
    preferred_response_language: SupportedLanguage | None = None
    script_detection: ScriptDetectionResult
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_preferences_invariants(self) -> "LanguagePreferencesResolution":
        if self.is_mixed_script != self.script_detection.is_mixed_script:
            raise ValueError("is_mixed_script must match script_detection.is_mixed_script.")

        if self.input_resolution_source == "unknown":
            if self.input_language is not None or not self.input_is_uncertain:
                raise ValueError("unknown input resolution must have input_language=None and input_is_uncertain=True.")
        else:
            if self.input_language is None or self.input_is_uncertain:
                raise ValueError("Resolved input language must have input_is_uncertain=False.")

        if self.response_language_source == "preferred_response_language":
            if self.preferred_response_language != self.response_language:
                raise ValueError("preferred_response_language source must match preferred_response_language.")
        elif self.response_language_source == "resolved_input_language":
            if (
                self.preferred_response_language is not None
                or self.input_language is None
                or self.response_language != self.input_language
            ):
                raise ValueError("resolved_input_language source must match input_language with no preferred override.")
        elif self.response_language_source == "default_fallback":
            if (
                self.preferred_response_language is not None
                or self.input_language is not None
                or self.response_language != DEFAULT_RESPONSE_LANGUAGE
            ):
                raise ValueError("default_fallback response_language must be 'en' with no resolved input or preference.")
        return self


def _classify_char_script(ch: str) -> str | None:
    """
    Classify one character into its Unicode script ONLY when it is an alphabetic
    letter (`category` prefix `L`). Punctuation, whitespace, digits, and
    combining marks (`M*`) are ignored.
    """

    cat = unicodedata.category(ch)
    if not cat or not cat.startswith("L"):
        return None

    code = ord(ch)
    if (0x0900 <= code <= 0x097F) or (0xA8E0 <= code <= 0xA8FF):
        return "devanagari"
    if 0x0980 <= code <= 0x09FF:
        return "bengali"
    if (
        (0x0041 <= code <= 0x005A)
        or (0x0061 <= code <= 0x007A)
        or (0x00C0 <= code <= 0x024F)
        or (0x1E00 <= code <= 0x1EFF)
    ):
        return "latin"
    return "other"


def detect_unicode_script(text: str | None) -> ScriptDetectionResult:
    """
    Deterministically inspect Unicode alphabetic script composition in user text.

    Conservative heuristic thresholds:
    - Pure Devanagari/Bengali requires >= MIN_PURE_INDIC_ALPHA_CHARS (2) alphabetic chars.
    - Mixed Indic + Latin requires >= MIN_MIXED_INDIC_ALPHA_CHARS (5) Indic alphabetic chars
      AND >= 30% Indic share among Indic+Latin alphabetic chars.
    - Below threshold or Latin-only returns reliable_language=None, is_uncertain=True.
    - Never claims that Latin script alone distinguishes English from Romanized Hinglish/Banglish.
    """

    if text is None:
        return ScriptDetectionResult(primary_script="none", is_uncertain=True)

    if not isinstance(text, str):
        raise ValueError("text must be a string or None.")
    if "\x00" in text:
        raise ValueError("text contains invalid null characters.")

    dev_count = 0
    ben_count = 0
    lat_count = 0
    other_count = 0

    for ch in text:
        script = _classify_char_script(ch)
        if script == "devanagari":
            dev_count += 1
        elif script == "bengali":
            ben_count += 1
        elif script == "latin":
            lat_count += 1
        elif script == "other":
            other_count += 1

    scripts_present: list[str] = []
    if dev_count > 0:
        scripts_present.append("devanagari")
    if ben_count > 0:
        scripts_present.append("bengali")
    if lat_count > 0:
        scripts_present.append("latin")
    if other_count > 0:
        scripts_present.append("other")

    if not scripts_present:
        return ScriptDetectionResult(
            primary_script="none",
            scripts_present=(),
            is_mixed_script=False,
            is_uncertain=True,
        )

    is_mixed = len(scripts_present) > 1
    mixed_pair: MixedScriptPair | None = None
    reliable_lang: SupportedLanguage | None = None

    if scripts_present == ["devanagari"]:
        primary_script: ScriptType = "devanagari"
        if dev_count >= MIN_PURE_INDIC_ALPHA_CHARS:
            reliable_lang = "hi"
    elif scripts_present == ["bengali"]:
        primary_script = "bengali"
        if ben_count >= MIN_PURE_INDIC_ALPHA_CHARS:
            reliable_lang = "bn"
    elif scripts_present == ["latin"]:
        primary_script = "latin"
    elif scripts_present == ["other"]:
        primary_script = "other"
    elif set(scripts_present) == {"devanagari", "latin"}:
        primary_script = "mixed"
        mixed_pair = "devanagari_latin"
        if _indic_mixed_passes_threshold(dev_count, lat_count):
            reliable_lang = "hi"
    elif set(scripts_present) == {"bengali", "latin"}:
        primary_script = "mixed"
        mixed_pair = "bengali_latin"
        if _indic_mixed_passes_threshold(ben_count, lat_count):
            reliable_lang = "bn"
    else:
        primary_script = "mixed"
        mixed_pair = "multi_script"

    return ScriptDetectionResult(
        primary_script=primary_script,
        scripts_present=tuple(scripts_present),
        is_mixed_script=is_mixed,
        mixed_script_pair=mixed_pair,
        devanagari_char_count=dev_count,
        bengali_char_count=ben_count,
        latin_char_count=lat_count,
        other_script_char_count=other_count,
        reliable_language=reliable_lang,
        is_uncertain=(reliable_lang is None),
    )


def resolve_input_language(
    text: str | None = None,
    *,
    stt_detected_language: str | None = None,
    input_language: str | None = None,
) -> InputLanguageResolution:
    """
    Resolve input language using deterministic precedence:
    1. Valid supported trusted STT detected-language metadata.
    2. Valid explicitly supplied input_language metadata.
    3. Reliable Unicode script detection meeting minimum count/ratio thresholds.
    4. Otherwise unknown (None) with uncertainty marked True.
    """

    explicit_lang = validate_supported_language(
        input_language,
        field_name="input_language",
    )
    stt_tag = validate_stt_detected_language_tag(stt_detected_language)
    stt_norm = _normalize_validated_stt_tag(stt_tag)
    script_info = detect_unicode_script(text)

    notes: list[str] = []
    if stt_tag is not None and stt_norm is None:
        notes.append(
            f"STT detected unsupported language '{stt_tag}'; falling back safely."
        )

    if stt_norm is not None:
        return InputLanguageResolution(
            resolved_language=stt_norm,
            resolution_source="stt_metadata",
            is_uncertain=False,
            stt_detected_language_raw=stt_tag,
            stt_normalized_language=stt_norm,
            explicit_input_language=explicit_lang,
            script_detection=script_info,
            notes=tuple(notes),
        )

    if explicit_lang is not None:
        return InputLanguageResolution(
            resolved_language=explicit_lang,
            resolution_source="explicit_input_language",
            is_uncertain=False,
            stt_detected_language_raw=stt_tag,
            stt_normalized_language=None,
            explicit_input_language=explicit_lang,
            script_detection=script_info,
            notes=tuple(notes),
        )

    if script_info.reliable_language is not None:
        return InputLanguageResolution(
            resolved_language=script_info.reliable_language,
            resolution_source="unicode_script",
            is_uncertain=False,
            stt_detected_language_raw=stt_tag,
            stt_normalized_language=None,
            explicit_input_language=None,
            script_detection=script_info,
            notes=tuple(notes),
        )

    if script_info.primary_script == "latin":
        notes.append(
            "Latin script alone cannot reliably distinguish English from Romanized Hinglish or Banglish."
        )
    elif script_info.mixed_script_pair in ("devanagari_latin", "bengali_latin"):
        notes.append(
            "Mixed Indic/Latin text did not meet conservative threshold for reliable language identification."
        )
    elif script_info.primary_script == "mixed":
        notes.append("Conflicting Unicode scripts detected; input language is uncertain.")
    else:
        notes.append("No reliable input language signal detected.")

    return InputLanguageResolution(
        resolved_language=None,
        resolution_source="unknown",
        is_uncertain=True,
        stt_detected_language_raw=stt_tag,
        stt_normalized_language=None,
        explicit_input_language=None,
        script_detection=script_info,
        notes=tuple(notes),
    )


def resolve_response_language(
    *,
    preferred_response_language: str | None = None,
    resolved_input_language: str | None = None,
    fallback: SupportedLanguage = DEFAULT_RESPONSE_LANGUAGE,
) -> tuple[SupportedLanguage, ResponseLanguageSource]:
    """
    Resolve response language independently from input language:
    1. Explicit user-selected preferred_response_language.
    2. Reliably resolved input language.
    3. English fallback ('en').
    """

    validated_fallback = validate_supported_language(fallback, field_name="fallback")
    if validated_fallback is None:
        raise ValueError("fallback language cannot be None.")

    preferred = validate_supported_language(
        preferred_response_language,
        field_name="preferred_response_language",
    )
    if preferred is not None:
        return preferred, "preferred_response_language"

    input_lang = validate_supported_language(
        resolved_input_language,
        field_name="resolved_input_language",
    )
    if input_lang is not None:
        return input_lang, "resolved_input_language"

    return validated_fallback, "default_fallback"


def resolve_language_context(
    *,
    user_message: str | None = None,
    stt_detected_language: str | None = None,
    input_language: str | None = None,
    preferred_response_language: str | None = None,
) -> LanguagePreferencesResolution:
    """
    Resolve both input language and response language cleanly for one assistant turn.

    Keeps input language and response language strictly separate and never grants
    approvals, permissions, or action authorization.
    """

    input_res = resolve_input_language(
        user_message,
        stt_detected_language=stt_detected_language,
        input_language=input_language,
    )
    preferred = validate_supported_language(
        preferred_response_language,
        field_name="preferred_response_language",
    )
    resp_lang, resp_source = resolve_response_language(
        preferred_response_language=preferred,
        resolved_input_language=input_res.resolved_language,
    )

    return LanguagePreferencesResolution(
        input_language=input_res.resolved_language,
        input_resolution_source=input_res.resolution_source,
        input_is_uncertain=input_res.is_uncertain,
        is_mixed_script=input_res.script_detection.is_mixed_script,
        response_language=resp_lang,
        response_language_source=resp_source,
        preferred_response_language=preferred,
        script_detection=input_res.script_detection,
        notes=input_res.notes,
    )
