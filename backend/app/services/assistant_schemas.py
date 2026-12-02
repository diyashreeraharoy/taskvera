from collections.abc import Mapping
from datetime import date, datetime, time
import math
import re
from types import MappingProxyType
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from app.services.assistant_language_service import (
    LanguagePreferencesResolution,
    SupportedLanguage,
    resolve_language_context,
    validate_supported_language,
)
from app.services.calendar_schemas import resolve_timezone


MAX_ASSISTANT_MESSAGE_LENGTH = 5000
MAX_PROPOSED_ACTIONS = 20
MAX_CLARIFICATION_QUESTIONS = 10
MAX_MODULE_RESULTS = 10
MAX_NESTED_DEPTH = 12
MAX_COLLECTION_ITEMS = 500
MAX_TOTAL_NESTED_NODES = 5000

AssistantModule = Literal[
    "mail",
    "calendar",
    "smart_forms",
    "bills",
    "todo",
]

AssistantIntentCategory = Literal[
    "mail",
    "calendar",
    "smart_forms",
    "bills",
    "todo",
    "multi_module",
    "general_qna",
    "ambiguous",
]

AssistantActionExecutionState = Literal[
    "proposed_only",
    "awaiting_user_review",
    "needs_clarification",
]

AssistantResponseStatus = Literal[
    "completed_for_review",
    "partially_completed",
    "needs_clarification",
    "no_action_needed",
    "failed",
]

ModuleWorkflowStatus = Literal[
    "completed",
    "awaiting_user_review",
    "needs_clarification",
    "skipped",
    "failed",
]

# Normalized snake_case keys that AI outputs or proposal wrappers must never set
# to a truthy approval/execution value.
_FORBIDDEN_TRUE_EXECUTION_KEYS = frozenset({
    "approved",
    "is_approved",
    "auto_approved",
    "auto_execute_allowed",
    "auto_save_allowed",
    "auto_merge_allowed",
    "auto_create_allowed",
    "auto_schedule_allowed",
    "automatic_submission_allowed",
    "submission_allowed",
    "send_allowed",
    "email_send_allowed",
    "calendar_write_allowed",
    "rsvp_allowed",
    "payment_execution_allowed",
    "link_click_allowed",
    "form_submission_allowed",
    "notification_dispatch_allowed",
    "executed",
    "is_executed",
})

# Normalized snake_case keys for sensitive credentials/raw private payloads that
# must never appear inside general assistant metadata or proposal wrappers.
_FORBIDDEN_SENSITIVE_KEYS = frozenset({
    "oauth_token",
    "access_token",
    "refresh_token",
    "id_token",
    "password",
    "password_hash",
    "passcode",
    "api_key",
    "secret",
    "client_secret",
    "bearer_token",
    "private_key",
    "vault_values",
    "vault_data",
    "private_vault_data",
    "raw_email_body",
})

_TRUTHY_FLAG_STRINGS = frozenset({
    "true",
    "1",
    "yes",
    "y",
    "on",
    "enabled",
    "granted",
})

_ISO_DATETIME_STRING_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?$",
    re.IGNORECASE,
)


def _clean_non_blank(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} contains invalid null characters.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank.")
    return cleaned


def _deduplicate_tuple(values: list[Any] | tuple[Any, ...]) -> tuple[Any, ...]:
    deduped: list[Any] = []
    for item in values:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _clean_string_tuple(
    values: list[str] | tuple[str, ...], field_name: str
) -> tuple[str, ...]:
    cleaned = [_clean_non_blank(item, field_name) for item in values]
    return _deduplicate_tuple(cleaned)


def _reject_bool_for_number(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    return value


def _validate_strict_datetime_input(value: Any, field_name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        cleaned = _clean_non_blank(value, field_name)
        if not _ISO_DATETIME_STRING_PATTERN.fullmatch(cleaned):
            raise ValueError(
                f"{field_name} must be a datetime or ISO-8601 datetime string."
            )
        return cleaned
    raise ValueError(f"{field_name} must be a datetime or ISO-8601 datetime string.")


_FORBIDDEN_TRUE_EXECUTION_COLLAPSED = frozenset(
    k.replace("_", "") for k in _FORBIDDEN_TRUE_EXECUTION_KEYS
)
_FORBIDDEN_SENSITIVE_COLLAPSED = frozenset(
    k.replace("_", "") for k in _FORBIDDEN_SENSITIVE_KEYS
)


def _normalize_nested_key(raw_key: Any) -> tuple[str, str]:
    """
    Normalize camelCase, PascalCase, hyphenated, and spaced keys to
    (snake_case, collapsed_alnum) forms for consistent checking.
    """

    if not isinstance(raw_key, str):
        raise ValueError("Nested dictionary keys must be strings.")
    cleaned = raw_key.strip()
    if not cleaned:
        raise ValueError("Nested dictionary keys cannot be blank.")
    if "\x00" in cleaned:
        raise ValueError("Nested dictionary keys contain invalid null characters.")

    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", cleaned)
    step2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1)
    step3 = re.sub(r"[^a-zA-Z0-9]+", "_", step2)
    snake = step3.strip("_").lower()
    collapsed = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
    return snake, collapsed


def _is_truthy_forged_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value is True
    if isinstance(value, (int, float)):
        return math.isnan(value) or value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_FLAG_STRINGS
    return False


def _validate_and_freeze_nested_value(
    value: Any,
    field_name: str,
    *,
    depth: int = 0,
    active_containers: set[int] | None = None,
    node_counter: list[int] | None = None,
) -> Any:
    """
    Recursively validate nested dicts/collections and convert them to immutable
    MappingProxyType / tuple snapshots so post-construction mutation is blocked.
    """

    if active_containers is None:
        active_containers = set()
    if node_counter is None:
        node_counter = [0]

    node_counter[0] += 1
    if node_counter[0] > MAX_TOTAL_NESTED_NODES:
        raise ValueError(
            f"{field_name} exceeds maximum allowed nested item count ({MAX_TOTAL_NESTED_NODES})."
        )

    if isinstance(value, (dict, MappingProxyType)):
        if depth > MAX_NESTED_DEPTH:
            raise ValueError(
                f"{field_name} exceeds maximum nesting depth ({MAX_NESTED_DEPTH})."
            )
        obj_id = id(value)
        if obj_id in active_containers:
            raise ValueError(f"{field_name} contains cyclic references.")
        if len(value) > MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{field_name} dictionary exceeds maximum item count ({MAX_COLLECTION_ITEMS})."
            )

        active_containers.add(obj_id)
        try:
            frozen_items: dict[str, Any] = {}
            for raw_key, item_val in value.items():
                norm_key, collapsed_key = _normalize_nested_key(raw_key)
                if (
                    norm_key in _FORBIDDEN_SENSITIVE_KEYS
                    or collapsed_key in _FORBIDDEN_SENSITIVE_COLLAPSED
                ):
                    raise ValueError(
                        f"{field_name} cannot include sensitive key '{raw_key}'."
                    )
                if (
                    norm_key in _FORBIDDEN_TRUE_EXECUTION_KEYS
                    or collapsed_key in _FORBIDDEN_TRUE_EXECUTION_COLLAPSED
                ) and _is_truthy_forged_flag(item_val):
                    raise ValueError(
                        f"{field_name} cannot set '{raw_key}' to a truthy value."
                    )
                frozen_items[str(raw_key)] = _validate_and_freeze_nested_value(
                    item_val,
                    field_name,
                    depth=depth + 1,
                    active_containers=active_containers,
                    node_counter=node_counter,
                )
            return MappingProxyType(frozen_items)
        finally:
            active_containers.remove(obj_id)

    if isinstance(value, (list, tuple, set, frozenset)):
        if depth > MAX_NESTED_DEPTH:
            raise ValueError(
                f"{field_name} exceeds maximum nesting depth ({MAX_NESTED_DEPTH})."
            )
        obj_id = id(value)
        if obj_id in active_containers:
            raise ValueError(f"{field_name} contains cyclic references.")
        if len(value) > MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{field_name} collection exceeds maximum item count ({MAX_COLLECTION_ITEMS})."
            )

        active_containers.add(obj_id)
        try:
            return tuple(
                _validate_and_freeze_nested_value(
                    item,
                    field_name,
                    depth=depth + 1,
                    active_containers=active_containers,
                    node_counter=node_counter,
                )
                for item in value
            )
        finally:
            active_containers.remove(obj_id)

    if value is None or isinstance(value, (str, bool, int, float, datetime, date, time)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} cannot contain non-finite floats.")
        return value

    raise ValueError(
        f"{field_name} contains unsupported value type '{type(value).__name__}'."
    )


def _freeze_nested_snapshot(value: Any) -> Any:
    """Wrap validated nested dicts/lists into immutable MappingProxyType/tuple."""

    if isinstance(value, (dict, MappingProxyType)):
        return MappingProxyType({k: _freeze_nested_snapshot(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_nested_snapshot(item) for item in value)
    return value


def _unfreeze_nested_value(value: Any) -> Any:
    """Convert frozen MappingProxyType/tuple snapshots back into plain JSON-safe types."""

    if isinstance(value, (dict, MappingProxyType)):
        return {k: _unfreeze_nested_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unfreeze_nested_value(item) for item in value]
    return value


class _StrictFrozenModel(BaseModel):
    """
    Frozen Pydantic base that re-runs full validation when `model_copy(update=...)`
    or `model_copy(deep=True)` is called, preventing invariant or payload bypasses.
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
                elif isinstance(val, MappingProxyType):
                    merged[key] = _unfreeze_nested_value(val)
                elif isinstance(val, (list, tuple)):
                    merged[key] = [
                        item.model_dump() if isinstance(item, BaseModel) else item
                        for item in val
                    ]
                else:
                    merged[key] = val
        return type(self).model_validate(merged)


class AssistantContextMetadata(_StrictFrozenModel):
    """
    Non-sensitive authorization and capability metadata supplied by Person 1's backend.

    Excludes private Vault values, full email bodies, passwords, and OAuth tokens.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_timezone: str | None = Field(default=None, max_length=100)
    current_datetime: datetime | None = None
    connected_modules: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    has_gmail_access: bool = False
    has_calendar_access: bool = False
    has_vault_profile: bool = False
    existing_todo_count: int = Field(default=0, ge=0, le=100000)
    existing_bill_count: int = Field(default=0, ge=0, le=100000)
    upcoming_event_count: int = Field(default=0, ge=0, le=100000)
    vault_field_count: int = Field(default=0, ge=0, le=10000)
    conversation_turn_count: int = Field(default=0, ge=0, le=100)
    recent_module_hints: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )

    @field_validator(
        "existing_todo_count",
        "existing_bill_count",
        "upcoming_event_count",
        "vault_field_count",
        "conversation_turn_count",
        mode="before",
    )
    @classmethod
    def reject_bool_counts(cls, value: Any) -> Any:
        return _reject_bool_for_number(value, "count field")

    @field_validator("current_datetime", mode="before")
    @classmethod
    def validate_context_datetime(cls, value: Any) -> Any:
        return _validate_strict_datetime_input(value, "current_datetime")

    @field_validator("user_timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _clean_non_blank(value, "user_timezone")
        resolve_timezone(cleaned)
        return cleaned

    @field_validator("connected_modules", "recent_module_hints")
    @classmethod
    def deduplicate_modules(
        cls, values: tuple[AssistantModule, ...]
    ) -> tuple[AssistantModule, ...]:
        return _deduplicate_tuple(values)

    @field_serializer("connected_modules", "recent_module_hints")
    def serialize_module_tuples(
        self, value: tuple[AssistantModule, ...]
    ) -> list[AssistantModule]:
        return list(value)


class AssistantUserRequest(_StrictFrozenModel):
    """
    Validated user request entering the Central AI Assistant.

    Timezone precedence:
    1. Explicit `user_timezone` on the request, if provided.
    2. Otherwise `context_metadata.user_timezone`, if provided.
    3. Otherwise `"UTC"`.

    User-selectable language fields (`input_language` and
    `preferred_response_language`) are optional and non-authorizing.
    Trusted STT detected-language metadata is never accepted on this
    client-facing schema; it must come only from `AssistantExecutionContext`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str | None = Field(default=None, max_length=100)
    user_message: str = Field(min_length=1, max_length=MAX_ASSISTANT_MESSAGE_LENGTH)
    current_datetime: datetime | None = None
    user_timezone: str | None = Field(default=None, max_length=100)
    input_language: SupportedLanguage | None = None
    preferred_response_language: SupportedLanguage | None = None
    context_metadata: AssistantContextMetadata = Field(
        default_factory=AssistantContextMetadata
    )
    preferred_modules: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    allow_multi_module: bool = True

    @field_validator("current_datetime", mode="before")
    @classmethod
    def validate_request_datetime(cls, value: Any) -> Any:
        return _validate_strict_datetime_input(value, "current_datetime")

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_non_blank(value, "request_id")

    @field_validator("user_message")
    @classmethod
    def validate_user_message(cls, value: str) -> str:
        return _clean_non_blank(value, "user_message")

    @field_validator("user_timezone")
    @classmethod
    def validate_user_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _clean_non_blank(value, "user_timezone")
        resolve_timezone(cleaned)
        return cleaned

    @field_validator("input_language", mode="before")
    @classmethod
    def validate_input_language_field(cls, value: Any) -> SupportedLanguage | None:
        return validate_supported_language(value, field_name="input_language")

    @field_validator("preferred_response_language", mode="before")
    @classmethod
    def validate_preferred_response_language_field(
        cls, value: Any
    ) -> SupportedLanguage | None:
        return validate_supported_language(
            value, field_name="preferred_response_language"
        )

    @field_validator("preferred_modules")
    @classmethod
    def deduplicate_preferred(
        cls, values: tuple[AssistantModule, ...]
    ) -> tuple[AssistantModule, ...]:
        return _deduplicate_tuple(values)

    @field_serializer("preferred_modules")
    def serialize_preferred_modules(
        self, value: tuple[AssistantModule, ...]
    ) -> list[AssistantModule]:
        return list(value)

    def resolve_effective_timezone(self) -> str:
        """
        Return the deterministic effective timezone using precedence:
        request.user_timezone > context_metadata.user_timezone > 'UTC'.
        """

        return (
            self.user_timezone
            or self.context_metadata.user_timezone
            or "UTC"
        )

    def resolve_language_preferences(
        self,
        *,
        execution_context: Any | None = None,
    ) -> LanguagePreferencesResolution:
        """
        Resolve input language and response language cleanly without altering
        approval, routing, or permission boundaries.

        STT detected-language metadata is accepted ONLY via a validated trusted
        server `AssistantExecutionContext` instance (never a dict or client field).
        """

        trusted_stt_lang: str | None = None
        if execution_context is not None:
            ctx_cls = type(execution_context)
            if not (
                isinstance(execution_context, BaseModel)
                and ctx_cls.__module__ == "app.services.central_assistant_service"
                and ctx_cls.__name__ == "AssistantExecutionContext"
                and getattr(execution_context, "trusted_backend_context", None) is True
            ):
                raise ValueError(
                    "execution_context must be an explicitly constructed trusted AssistantExecutionContext instance; plain dictionaries or untrusted objects are not allowed."
                )
            assert_unmodified = getattr(execution_context, "assert_unmodified", None)
            if not callable(assert_unmodified):
                raise ValueError("Invalid trusted AssistantExecutionContext instance.")
            assert_unmodified()
            trusted_stt_lang = getattr(execution_context, "stt_detected_language", None)

        return resolve_language_context(
            user_message=self.user_message,
            stt_detected_language=trusted_stt_lang,
            input_language=self.input_language,
            preferred_response_language=self.preferred_response_language,
        )


class ModuleIntentTarget(_StrictFrozenModel):
    """One module-specific intent identified within a user request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    module: AssistantModule
    sub_intent: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=400)
    missing_parameters: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=15,
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_bool_confidence(cls, value: Any) -> Any:
        return _reject_bool_for_number(value, "confidence")

    @field_validator("sub_intent", "reason")
    @classmethod
    def clean_required_text(cls, value: str) -> str:
        return _clean_non_blank(value, "module intent text")

    @field_validator("missing_parameters")
    @classmethod
    def clean_missing_params(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "missing_parameter")

    @field_serializer("missing_parameters")
    def serialize_missing_parameters(self, value: tuple[str, ...]) -> list[str]:
        return list(value)


class AssistantIntentClassification(_StrictFrozenModel):
    """Structured single-module or multi-module intent classification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    primary_intent: AssistantIntentCategory
    target_modules: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    module_intents: tuple[ModuleIntentTarget, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    is_multi_module: bool = False
    requires_clarification: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1, max_length=500)
    safety_notes: tuple[str, ...] = Field(default_factory=tuple, max_length=10)
    auto_execute_allowed: Literal[False] = False

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_bool_confidence(cls, value: Any) -> Any:
        return _reject_bool_for_number(value, "confidence")

    @field_validator("reasoning")
    @classmethod
    def validate_reasoning(cls, value: str) -> str:
        return _clean_non_blank(value, "reasoning")

    @field_validator("safety_notes")
    @classmethod
    def clean_safety_notes(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "safety_note")

    @field_validator("target_modules")
    @classmethod
    def deduplicate_targets(
        cls, values: tuple[AssistantModule, ...]
    ) -> tuple[AssistantModule, ...]:
        return _deduplicate_tuple(values)

    @field_serializer("target_modules", "safety_notes")
    def serialize_string_tuples(self, value: tuple[Any, ...]) -> list[Any]:
        return list(value)

    @field_serializer("module_intents")
    def serialize_module_intents(
        self, value: tuple[ModuleIntentTarget, ...]
    ) -> list[dict[str, Any]]:
        return [item.model_dump() for item in value]

    @model_validator(mode="after")
    def validate_intent_consistency(self) -> "AssistantIntentClassification":
        single_modules = {"mail", "calendar", "smart_forms", "bills", "todo"}

        if self.primary_intent == "multi_module":
            if len(self.target_modules) < 2:
                raise ValueError(
                    "multi_module intent requires at least two target_modules."
                )
            if not self.is_multi_module:
                raise ValueError(
                    "is_multi_module must be True when primary_intent is 'multi_module'."
                )

        elif self.primary_intent in single_modules:
            if not self.target_modules:
                object.__setattr__(
                    self,
                    "target_modules",
                    (self.primary_intent,),
                )
            elif self.target_modules != (self.primary_intent,):
                raise ValueError(
                    "Single-module primary_intent must match target_modules."
                )
            if self.is_multi_module:
                raise ValueError(
                    "is_multi_module must be False for single-module primary_intent."
                )

        elif self.primary_intent == "general_qna":
            if self.target_modules or self.is_multi_module or self.module_intents:
                raise ValueError(
                    "general_qna intent cannot target action modules or module_intents."
                )

        elif self.primary_intent == "ambiguous":
            if not self.requires_clarification:
                raise ValueError(
                    "ambiguous intent must set requires_clarification=True."
                )
            expected_multi = len(self.target_modules) >= 2
            if self.is_multi_module != expected_multi:
                raise ValueError(
                    "is_multi_module must match whether at least two target_modules exist."
                )

        if self.module_intents:
            if not self.target_modules:
                raise ValueError(
                    "module_intents cannot be populated when target_modules is empty."
                )
            allowed = set(self.target_modules)
            for item in self.module_intents:
                if item.module not in allowed:
                    raise ValueError(
                        f"module_intents entry '{item.module}' is not in target_modules."
                    )

        return self


class ClarificationItem(_StrictFrozenModel):
    """A focused clarification question for missing or ambiguous user details."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_name: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=500)
    target_module: AssistantModule | None = None
    reason: str | None = Field(default=None, max_length=300)
    suggested_options: tuple[str, ...] = Field(default_factory=tuple, max_length=10)

    @field_validator("field_name", "question")
    @classmethod
    def validate_required_fields(cls, value: str) -> str:
        return _clean_non_blank(value, "clarification field")

    @field_validator("reason")
    @classmethod
    def clean_optional_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_non_blank(value, "clarification reason")

    @field_validator("suggested_options")
    @classmethod
    def clean_options(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "suggested_option")

    @field_serializer("suggested_options")
    def serialize_suggested_options(self, value: tuple[str, ...]) -> list[str]:
        return list(value)


class ClarificationRequest(_StrictFrozenModel):
    """Structured clarification payload returned when an action cannot be prepared yet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clarification_id: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=500)
    missing_fields: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    ambiguities: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    questions: tuple[ClarificationItem, ...] = Field(
        min_length=1,
        max_length=MAX_CLARIFICATION_QUESTIONS,
    )
    blocked_modules: tuple[AssistantModule, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )

    @field_validator("clarification_id", "reason")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        return _clean_non_blank(value, "clarification")

    @field_validator("missing_fields")
    @classmethod
    def clean_missing_fields(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "missing_field")

    @field_validator("ambiguities")
    @classmethod
    def clean_ambiguities(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "ambiguity")

    @field_validator("blocked_modules")
    @classmethod
    def deduplicate_blocked(
        cls, values: tuple[AssistantModule, ...]
    ) -> tuple[AssistantModule, ...]:
        return _deduplicate_tuple(values)

    @field_serializer("missing_fields", "ambiguities", "blocked_modules")
    def serialize_string_tuples(self, value: tuple[Any, ...]) -> list[Any]:
        return list(value)

    @field_serializer("questions")
    def serialize_questions(
        self, value: tuple[ClarificationItem, ...]
    ) -> list[dict[str, Any]]:
        return [item.model_dump() for item in value]


class ProposedActionDescription(_StrictFrozenModel):
    """
    A non-executable, reviewable action proposal generated by a TaskVera module.

    Models are frozen and nested payloads are deep-copied into MappingProxyType /
    tuple snapshots to block casual in-memory mutation. Person 1's authenticated
    backend must still persist and verify explicit approval server-side before
    executing any external action.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
    )

    action_id: str = Field(min_length=1, max_length=120)
    module: AssistantModule
    action_type: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=600)
    target_resource_id: str | None = Field(default=None, max_length=200)
    target_summary: str | None = Field(default=None, max_length=300)
    execution_state: AssistantActionExecutionState = "awaiting_user_review"
    requires_explicit_approval: Literal[True] = True
    approved: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    executed: Literal[False] = False
    integrity_fingerprint: str | None = Field(default=None, max_length=128)
    fingerprint_is_authorization: Literal[False] = False
    payload: Mapping[str, Any] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("action_id", "action_type", "title", "summary")
    @classmethod
    def validate_action_strings(cls, value: str) -> str:
        return _clean_non_blank(value, "proposed_action field")

    @field_validator("integrity_fingerprint")
    @classmethod
    def validate_fingerprint_format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _clean_non_blank(value, "integrity_fingerprint")
        if not re.fullmatch(r"[0-9a-fA-F]{32,128}", cleaned):
            raise ValueError(
                "integrity_fingerprint must be a valid hex digest string."
            )
        return cleaned.lower()

    @field_validator("payload", mode="before")
    @classmethod
    def validate_safe_payload(cls, value: Any) -> MappingProxyType:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, (dict, MappingProxyType)):
            raise ValueError("payload must be a dictionary.")
        return _validate_and_freeze_nested_value(value, "payload")

    @field_validator("payload", mode="after")
    @classmethod
    def freeze_payload_after(cls, value: Mapping[str, Any]) -> MappingProxyType:
        return _freeze_nested_snapshot(value)

    @field_serializer("payload")
    def serialize_payload(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return _unfreeze_nested_value(value)


class ModuleWorkflowResult(_StrictFrozenModel):
    """Standardized result produced by one module invoked via the Central Assistant."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
    )

    module: AssistantModule
    workflow_status: ModuleWorkflowStatus
    summary: str = Field(min_length=1, max_length=1000)
    proposed_actions: tuple[ProposedActionDescription, ...] = Field(
        default_factory=tuple,
        max_length=MAX_PROPOSED_ACTIONS,
    )
    clarification: ClarificationRequest | None = None
    output_data: Mapping[str, Any] = Field(default_factory=lambda: MappingProxyType({}))
    warnings: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    requires_user_approval: Literal[True] = True
    auto_execute_allowed: Literal[False] = False

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        return _clean_non_blank(value, "module workflow summary")

    @field_validator("warnings")
    @classmethod
    def clean_warnings(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "warning")

    @field_serializer("warnings")
    def serialize_warnings(self, value: tuple[str, ...]) -> list[str]:
        return list(value)

    @field_serializer("proposed_actions")
    def serialize_proposed_actions(
        self, value: tuple[ProposedActionDescription, ...]
    ) -> list[dict[str, Any]]:
        return [item.model_dump() for item in value]

    @field_validator("output_data", mode="before")
    @classmethod
    def validate_safe_output_data(cls, value: Any) -> MappingProxyType:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, (dict, MappingProxyType)):
            raise ValueError("output_data must be a dictionary.")
        return _validate_and_freeze_nested_value(value, "output_data")

    @field_validator("output_data", mode="after")
    @classmethod
    def freeze_output_data_after(cls, value: Mapping[str, Any]) -> MappingProxyType:
        return _freeze_nested_snapshot(value)

    @field_serializer("output_data")
    def serialize_output_data(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return _unfreeze_nested_value(value)

    @model_validator(mode="after")
    def validate_module_consistency(self) -> "ModuleWorkflowResult":
        if self.workflow_status == "needs_clarification" and self.clarification is None:
            raise ValueError(
                "clarification is required when module workflow_status is 'needs_clarification'."
            )

        if self.workflow_status in ("skipped", "failed") and self.proposed_actions:
            raise ValueError(
                f"Module workflow with status '{self.workflow_status}' cannot contain proposed_actions."
            )

        for action in self.proposed_actions:
            if action.module != self.module:
                raise ValueError(
                    f"Proposed action module '{action.module}' does not match enclosing module '{self.module}'."
                )

        return self


class AssistantResponse(_StrictFrozenModel):
    """
    Top-level Central AI Assistant response returned for user review.

    Enforces non-execution and explicit backend-verified approval boundaries.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    response_id: str = Field(min_length=1, max_length=100)
    request_id: str | None = Field(default=None, max_length=100)
    response_status: AssistantResponseStatus
    intent_classification: AssistantIntentClassification
    assistant_message: str = Field(min_length=1, max_length=4000)
    module_results: tuple[ModuleWorkflowResult, ...] = Field(
        default_factory=tuple,
        max_length=MAX_MODULE_RESULTS,
    )
    proposed_actions: tuple[ProposedActionDescription, ...] = Field(
        default_factory=tuple,
        max_length=MAX_PROPOSED_ACTIONS,
    )
    clarification_request: ClarificationRequest | None = None
    response_language: SupportedLanguage | None = None
    warnings: tuple[str, ...] = Field(default_factory=tuple, max_length=30)
    requires_user_approval: Literal[True] = True
    approved: Literal[False] = False
    auto_execute_allowed: Literal[False] = False
    executed: Literal[False] = False
    backend_approval_required_for_execution: Literal[True] = True

    @field_validator("response_language", mode="before")
    @classmethod
    def validate_response_language_field(
        cls, value: Any
    ) -> SupportedLanguage | None:
        return validate_supported_language(value, field_name="response_language")

    @field_validator("response_id", "assistant_message")
    @classmethod
    def validate_required_strings(cls, value: str) -> str:
        return _clean_non_blank(value, "assistant response")

    @field_validator("warnings")
    @classmethod
    def clean_warnings(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_string_tuple(values, "warning")

    @field_serializer("warnings")
    def serialize_warnings(self, value: tuple[str, ...]) -> list[str]:
        return list(value)

    @field_serializer("module_results", "proposed_actions")
    def serialize_nested_models(
        self, value: tuple[BaseModel, ...]
    ) -> list[dict[str, Any]]:
        return [item.model_dump() for item in value]

    @model_validator(mode="after")
    def validate_response_consistency(self) -> "AssistantResponse":
        if (
            self.response_status == "needs_clarification"
            and self.clarification_request is None
        ):
            raise ValueError(
                "clarification_request is required when response_status is 'needs_clarification'."
            )

        if self.response_status == "no_action_needed":
            if self.proposed_actions:
                raise ValueError(
                    "no_action_needed response cannot contain proposed_actions."
                )
            if self.clarification_request is not None:
                raise ValueError(
                    "no_action_needed response cannot contain clarification_request."
                )

        if self.response_status == "completed_for_review":
            if self.clarification_request is not None:
                raise ValueError(
                    "completed_for_review response cannot contain clarification_request."
                )
            if self.intent_classification.requires_clarification:
                raise ValueError(
                    "completed_for_review response cannot have intent_classification.requires_clarification=True."
                )
            if any(
                mod.workflow_status == "needs_clarification"
                for mod in self.module_results
            ):
                raise ValueError(
                    "completed_for_review response cannot include a module awaiting clarification."
                )
            if any(
                act.execution_state == "needs_clarification"
                for act in self.proposed_actions
            ):
                raise ValueError(
                    "completed_for_review response cannot include actions in 'needs_clarification' state."
                )

        top_action_ids = [action.action_id for action in self.proposed_actions]
        if len(top_action_ids) != len(set(top_action_ids)):
            raise ValueError(
                "Duplicate action_id values in proposed_actions are not allowed."
            )

        module_action_ids: list[str] = []
        for mod in self.module_results:
            for act in mod.proposed_actions:
                module_action_ids.append(act.action_id)
        if len(module_action_ids) != len(set(module_action_ids)):
            raise ValueError(
                "Duplicate action_id values across module_results are not allowed."
            )

        return self


def revalidate_proposed_action(
    action: ProposedActionDescription | dict[str, Any],
) -> ProposedActionDescription:
    """
    Re-run full schema and nested payload safety validation at trust boundaries.
    """

    raw = (
        action.model_dump()
        if isinstance(action, ProposedActionDescription)
        else action
    )
    return ProposedActionDescription.model_validate(raw)


def revalidate_assistant_response(
    response: AssistantResponse | dict[str, Any],
) -> AssistantResponse:
    """
    Re-run full schema, consistency, and nested payload validation at trust boundaries.
    """

    raw = (
        response.model_dump()
        if isinstance(response, AssistantResponse)
        else response
    )
    return AssistantResponse.model_validate(raw)
