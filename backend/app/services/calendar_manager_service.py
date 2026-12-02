from collections.abc import Callable
from datetime import datetime
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.calendar_extraction_service import (
    extract_calendar_event_from_email,
    understand_calendar_event,
)
from app.services.calendar_proposal_service import prepare_calendar_event_proposal
from app.services.calendar_schemas import (
    AvailabilityWindow,
    CalendarActionType,
    CalendarEventExtractionResult,
    CalendarEventProposal,
    ExistingCalendarEvent,
)
from app.services.mail_schemas import MailMessageInput


logger = logging.getLogger(__name__)


class CalendarWorkflowResult(BaseModel):
    """Unified Calendar AI workflow output ready for user review."""

    model_config = ConfigDict(extra="forbid")

    workflow_status: Literal[
        "proposal_ready",
        "needs_clarification",
        "conflict_detected",
        "no_event_detected",
    ]
    extraction: CalendarEventExtractionResult
    proposal: CalendarEventProposal | None = None
    warnings: list[str] = Field(default_factory=list)
    requires_user_approval: Literal[True] = True
    calendar_write_allowed: Literal[False] = False
    rsvp_allowed: Literal[False] = False


def _fetch_backend_context(
    *,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None,
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None,
    events_fetcher: Callable[[], list[ExistingCalendarEvent | dict[str, Any]]] | None,
    availability_fetcher: Callable[[], list[AvailabilityWindow | dict[str, Any]]] | None,
) -> tuple[
    list[ExistingCalendarEvent | dict[str, Any]],
    list[AvailabilityWindow | dict[str, Any]] | None,
]:
    if existing_events is None and events_fetcher is not None:
        try:
            existing_events = events_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized calendar events_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Existing calendar events could not be retrieved from the authorized backend."
            ) from None

    if availability_windows is None and availability_fetcher is not None:
        try:
            availability_windows = availability_fetcher()
        except Exception as exc:
            logger.warning(
                "Authorized calendar availability_fetcher failed: %s",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Availability windows could not be retrieved from the authorized backend."
            ) from None

    return list(existing_events or []), availability_windows


def _finalize_workflow(
    extraction_dict: dict[str, Any],
    *,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]],
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None,
    action_type: CalendarActionType,
    target_event_id: str | None,
    current_datetime: datetime | None,
    user_timezone: str | None,
    default_duration_minutes: int,
    buffer_minutes: int,
    use_ai_ranking: bool,
) -> dict[str, Any]:
    extraction = CalendarEventExtractionResult.model_validate(extraction_dict)

    if not extraction.has_calendar_event:
        return CalendarWorkflowResult(
            workflow_status="no_event_detected",
            extraction=extraction,
            proposal=None,
            warnings=list(extraction.warnings),
        ).model_dump()

    proposal_dict = prepare_calendar_event_proposal(
        extraction,
        existing_events=existing_events,
        action_type=action_type,
        target_event_id=target_event_id,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
        availability_windows=availability_windows,
        default_duration_minutes=default_duration_minutes,
        buffer_minutes=buffer_minutes,
        use_ai_ranking=use_ai_ranking,
    )
    proposal = CalendarEventProposal.model_validate(proposal_dict)

    if proposal.needs_clarification:
        status: Literal[
            "proposal_ready",
            "needs_clarification",
            "conflict_detected",
            "no_event_detected",
        ] = "needs_clarification"
    elif proposal.conflict_report and proposal.conflict_report.has_conflicts:
        status = "conflict_detected"
    else:
        status = "proposal_ready"

    return CalendarWorkflowResult(
        workflow_status=status,
        extraction=extraction,
        proposal=proposal,
        warnings=list(proposal.warnings),
    ).model_dump()


def prepare_calendar_proposal_from_text(
    user_message: str,
    current_datetime: datetime,
    *,
    user_timezone: str | None = None,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None = None,
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None = None,
    events_fetcher: Callable[[], list[ExistingCalendarEvent | dict[str, Any]]] | None = None,
    availability_fetcher: Callable[[], list[AvailabilityWindow | dict[str, Any]]] | None = None,
    action_type: CalendarActionType = "create_event",
    target_event_id: str | None = None,
    default_duration_minutes: int = 60,
    buffer_minutes: int = 0,
    use_ai_ranking: bool = False,
) -> dict[str, Any]:
    """
    End-to-end Calendar AI workflow from natural-language text to a
    validated, conflict-checked event proposal awaiting user approval.
    """

    events_list, windows_list = _fetch_backend_context(
        existing_events=existing_events,
        availability_windows=availability_windows,
        events_fetcher=events_fetcher,
        availability_fetcher=availability_fetcher,
    )

    extraction_dict = understand_calendar_event(
        user_message=user_message,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
    )

    return _finalize_workflow(
        extraction_dict,
        existing_events=events_list,
        availability_windows=windows_list,
        action_type=action_type,
        target_event_id=target_event_id,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
        default_duration_minutes=default_duration_minutes,
        buffer_minutes=buffer_minutes,
        use_ai_ranking=use_ai_ranking,
    )


def prepare_calendar_proposal_from_email(
    email: MailMessageInput | dict[str, Any],
    *,
    current_datetime: datetime | None = None,
    user_timezone: str | None = None,
    existing_events: list[ExistingCalendarEvent | dict[str, Any]] | None = None,
    availability_windows: list[AvailabilityWindow | dict[str, Any]] | None = None,
    events_fetcher: Callable[[], list[ExistingCalendarEvent | dict[str, Any]]] | None = None,
    availability_fetcher: Callable[[], list[AvailabilityWindow | dict[str, Any]]] | None = None,
    action_type: CalendarActionType = "create_event",
    target_event_id: str | None = None,
    default_duration_minutes: int = 60,
    buffer_minutes: int = 0,
    use_ai_ranking: bool = False,
) -> dict[str, Any]:
    """
    End-to-end Calendar AI workflow from a normalized, authorized email to a
    validated, conflict-checked event proposal awaiting user approval.
    """

    events_list, windows_list = _fetch_backend_context(
        existing_events=existing_events,
        availability_windows=availability_windows,
        events_fetcher=events_fetcher,
        availability_fetcher=availability_fetcher,
    )

    extraction_dict = extract_calendar_event_from_email(
        email=email,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
    )

    return _finalize_workflow(
        extraction_dict,
        existing_events=events_list,
        availability_windows=windows_list,
        action_type=action_type,
        target_event_id=target_event_id,
        current_datetime=current_datetime,
        user_timezone=user_timezone,
        default_duration_minutes=default_duration_minutes,
        buffer_minutes=buffer_minutes,
        use_ai_ranking=use_ai_ranking,
    )
