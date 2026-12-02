from datetime import datetime, timezone

from pydantic import ValidationError
import pytest

from app.services.assistant_schemas import (
    MAX_COLLECTION_ITEMS,
    AssistantContextMetadata,
    AssistantIntentClassification,
    AssistantResponse,
    AssistantUserRequest,
    ClarificationItem,
    ClarificationRequest,
    ModuleIntentTarget,
    ModuleWorkflowResult,
    ProposedActionDescription,
    revalidate_assistant_response,
    revalidate_proposed_action,
)


def make_single_intent(**overrides):
    data = {
        "primary_intent": "calendar",
        "target_modules": ["calendar"],
        "module_intents": [
            {
                "module": "calendar",
                "sub_intent": "schedule_event",
                "confidence": 0.95,
                "reason": "User asked to schedule a meeting tomorrow.",
                "missing_parameters": [],
            }
        ],
        "is_multi_module": False,
        "requires_clarification": False,
        "confidence": 0.95,
        "reasoning": "Single-module calendar scheduling request.",
        "safety_notes": [],
    }
    data.update(overrides)
    return data


def make_proposed_action(**overrides):
    data = {
        "action_id": "act_001",
        "module": "calendar",
        "action_type": "create_calendar_event",
        "title": "Team Sync",
        "summary": "Proposed Team Sync tomorrow from 10:00 to 11:00 UTC.",
        "target_resource_id": "prop_001",
        "target_summary": "2026-12-02 10:00-11:00 UTC",
        "execution_state": "awaiting_user_review",
        "integrity_fingerprint": "a" * 64,
        "payload": {
            "proposal_id": "prop_001",
            "approved": False,
            "calendar_write_allowed": False,
        },
    }
    data.update(overrides)
    return data


def test_valid_user_request_and_context_metadata():
    req = AssistantUserRequest(
        request_id="req_123",
        user_message="Check my electricity bill and remind me tomorrow morning.",
        current_datetime=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
        user_timezone="Asia/Kolkata",
        context_metadata=AssistantContextMetadata(
            user_timezone="Asia/Kolkata",
            connected_modules=["mail", "bills", "calendar", "bills"],
            has_gmail_access=True,
            has_calendar_access=True,
            existing_bill_count=3,
        ),
        preferred_modules=["bills", "calendar", "bills"],
    )

    assert req.user_timezone == "Asia/Kolkata"
    assert req.resolve_effective_timezone() == "Asia/Kolkata"
    assert req.context_metadata.connected_modules == ("mail", "bills", "calendar")
    assert req.preferred_modules == ("bills", "calendar")


def test_reject_unexpected_fields_and_sensitive_context_keys():
    with pytest.raises(ValidationError):
        AssistantContextMetadata.model_validate({
            "user_timezone": "UTC",
            "oauth_token": "ya29.secret",
        })

    with pytest.raises(ValidationError):
        AssistantContextMetadata.model_validate({
            "user_timezone": "UTC",
            "vault_values": {"ssn": "123-45-6789"},
        })

    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "Hello",
            "unexpected_field": "nope",
        })

    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "   ",
        })


def test_single_and_multi_module_intent_classification():
    single = AssistantIntentClassification.model_validate(make_single_intent())
    assert single.primary_intent == "calendar"
    assert single.is_multi_module is False
    assert single.auto_execute_allowed is False

    multi = AssistantIntentClassification.model_validate({
        "primary_intent": "multi_module",
        "target_modules": ["bills", "calendar"],
        "module_intents": [
            {
                "module": "bills",
                "sub_intent": "extract_bill",
                "confidence": 0.92,
                "reason": "Extract electricity bill details.",
            },
            {
                "module": "calendar",
                "sub_intent": "create_bill_reminder",
                "confidence": 0.89,
                "reason": "Prepare reminder proposal for due date.",
            },
        ],
        "is_multi_module": True,
        "requires_clarification": False,
        "confidence": 0.91,
        "reasoning": "Request involves both bill extraction and calendar reminder proposal.",
    })
    assert multi.is_multi_module is True
    assert multi.target_modules == ("bills", "calendar")


def test_invalid_intent_categories_and_inconsistent_routing_rejected():
    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate(
            make_single_intent(primary_intent="payments_auto")
        )

    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate({
            "primary_intent": "multi_module",
            "target_modules": ["bills"],
            "is_multi_module": True,
            "confidence": 0.8,
            "reasoning": "Only one module given.",
        })

    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate({
            "primary_intent": "general_qna",
            "target_modules": ["mail"],
            "is_multi_module": False,
            "confidence": 0.9,
            "reasoning": "Invalid general_qna target.",
        })

    # general_qna containing module_intents must be rejected
    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate({
            "primary_intent": "general_qna",
            "target_modules": [],
            "module_intents": [
                {
                    "module": "bills",
                    "sub_intent": "pay_bill",
                    "confidence": 0.9,
                    "reason": "Should not exist for general_qna.",
                }
            ],
            "is_multi_module": False,
            "confidence": 0.9,
            "reasoning": "General Q&A.",
        })

    # ambiguous intent with inconsistent multi_module flag must be rejected
    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate({
            "primary_intent": "ambiguous",
            "target_modules": ["calendar"],
            "is_multi_module": True,
            "requires_clarification": True,
            "confidence": 0.5,
            "reasoning": "Ambiguous request.",
        })

    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate(
            make_single_intent(
                module_intents=[
                    ModuleIntentTarget(
                        module="bills",
                        sub_intent="pay_bill",
                        confidence=0.9,
                        reason="Mismatch.",
                    ).model_dump()
                ]
            )
        )


def test_clarification_request_and_response():
    clarification = ClarificationRequest(
        clarification_id="clar_001",
        reason="Missing event date and time.",
        missing_fields=["event_date", "start_time", "event_date"],
        ambiguities=["'next week' is ambiguous."],
        questions=[
            ClarificationItem(
                field_name="event_date",
                question="Which date should I propose for the meeting?",
                target_module="calendar",
                suggested_options=["2026-12-07", "2026-12-08"],
            )
        ],
        blocked_modules=["calendar"],
    )
    assert clarification.missing_fields == ("event_date", "start_time")

    resp = AssistantResponse(
        response_id="resp_001",
        request_id="req_001",
        response_status="needs_clarification",
        intent_classification=AssistantIntentClassification.model_validate({
            "primary_intent": "ambiguous",
            "target_modules": ["calendar"],
            "is_multi_module": False,
            "requires_clarification": True,
            "confidence": 0.6,
            "reasoning": "User did not specify date or time.",
        }),
        assistant_message="Could you confirm which date and time you prefer?",
        clarification_request=clarification,
    )

    assert resp.response_status == "needs_clarification"
    assert resp.clarification_request is not None
    assert resp.approved is False
    assert resp.executed is False
    assert resp.auto_execute_allowed is False
    assert resp.backend_approval_required_for_execution is True


def test_contradictory_clarification_and_workflow_states_rejected():
    clarification = ClarificationRequest(
        clarification_id="clar_001",
        reason="Missing details.",
        questions=[
            ClarificationItem(field_name="date", question="Which date?")
        ],
    )

    with pytest.raises(ValidationError):
        AssistantResponse(
            response_id="resp_002",
            response_status="needs_clarification",
            intent_classification=AssistantIntentClassification.model_validate(
                make_single_intent()
            ),
            assistant_message="Need more info.",
            clarification_request=None,
        )

    # no_action_needed cannot carry proposed_actions or clarification_request
    with pytest.raises(ValidationError):
        AssistantResponse(
            response_id="resp_003",
            response_status="no_action_needed",
            intent_classification=AssistantIntentClassification.model_validate(
                make_single_intent()
            ),
            assistant_message="Nothing to do.",
            proposed_actions=[ProposedActionDescription.model_validate(make_proposed_action())],
        )

    with pytest.raises(ValidationError):
        AssistantResponse(
            response_id="resp_004",
            response_status="no_action_needed",
            intent_classification=AssistantIntentClassification.model_validate(
                make_single_intent()
            ),
            assistant_message="Nothing to do.",
            clarification_request=clarification,
        )

    # completed_for_review cannot require clarification
    with pytest.raises(ValidationError):
        AssistantResponse(
            response_id="resp_005",
            response_status="completed_for_review",
            intent_classification=AssistantIntentClassification.model_validate(
                make_single_intent(requires_clarification=True)
            ),
            assistant_message="Ready.",
        )

    # ModuleWorkflowResult consistency checks
    with pytest.raises(ValidationError):
        ModuleWorkflowResult(
            module="calendar",
            workflow_status="needs_clarification",
            summary="Missing date.",
            clarification=None,
        )

    with pytest.raises(ValidationError):
        ModuleWorkflowResult(
            module="calendar",
            workflow_status="skipped",
            summary="Skipped.",
            proposed_actions=[ProposedActionDescription.model_validate(make_proposed_action())],
        )

    with pytest.raises(ValidationError):
        ModuleWorkflowResult(
            module="mail",
            workflow_status="awaiting_user_review",
            summary="Mismatched module action.",
            proposed_actions=[ProposedActionDescription.model_validate(make_proposed_action(module="calendar"))],
        )


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"matrix": [[{"approved": True}]]},
        {"tup": ({"calendar_write_allowed": True},)},
        {"deep": {"a": {"b": [{"c": {"send_allowed": True}}]}}},
        {"approved": 1},
        {"approved": "true"},
        {"send_allowed": "YES"},
        {"autoExecuteAllowed": True},
        {"oauthToken": "ya29.secret"},
        {"accessToken": "tok"},
        {"apiKey": "key"},
        {"oauth-token": "tok"},
        {"OAuth Token": "tok"},
        {"client_secret": "sec"},
        {"bearer_token": "tok"},
        {"private_key": "pem"},
        {"password_hash": "hash"},
        {"vault_data": {"ssn": "123"}},
        {"raw_email_body": "body"},
    ],
)
def test_nested_list_tuple_camelcase_and_truthy_forged_payloads_rejected(bad_payload):
    with pytest.raises(ValidationError):
        ProposedActionDescription.model_validate(
            make_proposed_action(payload=bad_payload)
        )


def test_legitimate_email_fields_and_deep_existing_module_outputs_supported():
    # Legitimate email fields like body, body_text, snippet are allowed
    mail_output = {
        "message_id": "msg_1",
        "subject": "Electricity Bill",
        "body": "Please pay your bill.",
        "body_text": "Plain text body_text content.",
        "snippet": "Snippet preview.",
        "reply_draft": {
            "recipient": "support@power.example",
            "subject": "Re: Electricity Bill",
            "body": "Thanks, I will review this.",
            "approved": False,
            "send_allowed": False,
        },
        "form_pipeline_result": {
            "discovery_id": "disc_1",
            "attachments": [
                {
                    "attachment_id": "att_1",
                    "form_understanding": {
                        "sections": [
                            {
                                "section_title": "Details",
                                "fields": [
                                    {
                                        "field_label": "Full Name",
                                        "validation": {"min_length": 2},
                                    }
                                ],
                            }
                        ]
                    },
                }
            ],
        },
    }

    wrapped_pipeline = {
        "pipeline": {
            "pipeline_status": "completed",
            "candidates": [
                {
                    "discovery_id": "disc_1",
                    "understood_forms": [
                        {
                            "attachment_id": "att_1",
                            "form_understanding": {
                                "sections": [
                                    {
                                        "fields": [
                                            {
                                                "field_label": "Name",
                                                "validation": {"min_length": 1},
                                            }
                                        ]
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
    }

    mod_mail = ModuleWorkflowResult(
        module="mail",
        workflow_status="awaiting_user_review",
        summary="Mail package ready.",
        output_data=mail_output,
    )
    mod_forms = ModuleWorkflowResult(
        module="smart_forms",
        workflow_status="awaiting_user_review",
        summary="Gmail form pipeline ready.",
        output_data=wrapped_pipeline,
    )

    assert mod_mail.output_data["body_text"] == "Plain text body_text content."
    assert mod_forms.model_dump()["output_data"] == wrapped_pipeline


def test_post_construction_mutation_and_external_dict_mutation_blocked():
    raw_payload = {"nested": {"approved": False}}
    action = ProposedActionDescription.model_validate(
        make_proposed_action(payload=raw_payload)
    )

    # Mutating caller's dict after construction does not affect frozen snapshot
    raw_payload["nested"]["approved"] = True
    assert action.payload["nested"]["approved"] is False

    # Direct field assignment is blocked by frozen=True
    with pytest.raises(ValidationError):
        action.approved = True  # type: ignore[misc]

    # Nested dict / list mutation is blocked by MappingProxyType / tuple
    with pytest.raises(TypeError):
        action.payload["approved"] = True  # type: ignore[index]

    with pytest.raises(TypeError):
        action.payload["nested"]["approved"] = True  # type: ignore[index]

    revalidated = revalidate_proposed_action(action)
    assert revalidated.approved is False


def test_numeric_coercions_and_conflicting_timezones():
    # Booleans rejected for counts and confidence
    with pytest.raises(ValidationError):
        AssistantContextMetadata.model_validate({"existing_todo_count": True})

    with pytest.raises(ValidationError):
        AssistantIntentClassification.model_validate(
            make_single_intent(confidence=True)
        )

    # Numeric timestamps rejected for current_datetime
    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "Schedule meeting",
            "current_datetime": 0,
        })

    # Conflicting request vs context timezone deterministically prefers request
    req = AssistantUserRequest(
        user_message="Schedule meeting tomorrow",
        user_timezone="Asia/Kolkata",
        context_metadata=AssistantContextMetadata(user_timezone="America/New_York"),
    )
    assert req.resolve_effective_timezone() == "Asia/Kolkata"

    req_fallback = AssistantUserRequest(
        user_message="Schedule meeting tomorrow",
        user_timezone=None,
        context_metadata=AssistantContextMetadata(user_timezone="America/New_York"),
    )
    assert req_fallback.resolve_effective_timezone() == "America/New_York"


def test_duplicate_action_ids_across_module_results_rejected():
    act1 = ProposedActionDescription.model_validate(make_proposed_action(action_id="dup_id", module="calendar"))
    act2 = ProposedActionDescription.model_validate(make_proposed_action(action_id="dup_id", module="bills"))

    mod1 = ModuleWorkflowResult(
        module="calendar",
        workflow_status="awaiting_user_review",
        summary="Cal action.",
        proposed_actions=[act1],
    )
    mod2 = ModuleWorkflowResult(
        module="bills",
        workflow_status="awaiting_user_review",
        summary="Bill action.",
        proposed_actions=[act2],
    )

    with pytest.raises(ValidationError, match="Duplicate action_id"):
        AssistantResponse(
            response_id="resp_dup",
            response_status="completed_for_review",
            intent_classification=AssistantIntentClassification.model_validate({
                "primary_intent": "multi_module",
                "target_modules": ["calendar", "bills"],
                "is_multi_module": True,
                "confidence": 0.9,
                "reasoning": "Multi-module.",
            }),
            assistant_message="Prepared actions.",
            module_results=[mod1, mod2],
            proposed_actions=[act1],
        )


def test_cyclic_and_excessively_large_nested_structures_rejected():
    cyclic_dict: dict = {}
    cyclic_dict["self"] = cyclic_dict

    with pytest.raises(ValidationError, match="cyclic"):
        ProposedActionDescription.model_validate(
            make_proposed_action(payload=cyclic_dict)
        )

    oversized = {f"k_{i}": i for i in range(MAX_COLLECTION_ITEMS + 1)}
    with pytest.raises(ValidationError, match="exceeds maximum"):
        ProposedActionDescription.model_validate(
            make_proposed_action(payload=oversized)
        )

    # Excessively deep (> 12) structure rejected
    deep: dict = {"leaf": 1}
    for _ in range(15):
        deep = {"wrap": deep}
    with pytest.raises(ValidationError, match="nesting depth"):
        ProposedActionDescription.model_validate(
            make_proposed_action(payload=deep)
        )


def test_full_assistant_response_and_revalidation():
    action = ProposedActionDescription.model_validate(make_proposed_action())
    mod_res = ModuleWorkflowResult(
        module="calendar",
        workflow_status="awaiting_user_review",
        summary="Prepared calendar event proposal for user review.",
        proposed_actions=[action],
        output_data={"proposal_id": "prop_001", "approved": False},
        warnings=["Minor warning", "Minor warning"],
    )
    assert mod_res.warnings == ("Minor warning",)

    resp = AssistantResponse(
        response_id="resp_ok",
        request_id="req_ok",
        response_status="completed_for_review",
        intent_classification=AssistantIntentClassification.model_validate(
            make_single_intent()
        ),
        assistant_message="I prepared a calendar event proposal for your review.",
        module_results=[mod_res],
        proposed_actions=[action],
    )

    revalidated = revalidate_assistant_response(resp)
    assert revalidated.proposed_actions[0].approved is False
    assert revalidated.proposed_actions[0].fingerprint_is_authorization is False
    assert revalidated.requires_user_approval is True
    assert revalidated.backend_approval_required_for_execution is True


def test_outer_collections_are_immutable_tuples_after_init_and_model_validate():
    action = ProposedActionDescription.model_validate(make_proposed_action())
    mod_res = ModuleWorkflowResult(
        module="calendar",
        workflow_status="awaiting_user_review",
        summary="Prepared calendar event proposal.",
        proposed_actions=[action],
        output_data={"proposal_id": "prop_001", "items": [{"name": "a"}]},
        warnings=["Careful"],
    )
    resp = AssistantResponse(
        response_id="resp_imm",
        response_status="completed_for_review",
        intent_classification=AssistantIntentClassification.model_validate(
            make_single_intent()
        ),
        assistant_message="Ready for review.",
        module_results=[mod_res],
        proposed_actions=[action],
        warnings=["Top warning"],
    )

    for instance in (resp, AssistantResponse.model_validate(resp.model_dump())):
        assert isinstance(instance.module_results, tuple)
        assert isinstance(instance.proposed_actions, tuple)
        assert isinstance(instance.warnings, tuple)
        assert isinstance(instance.module_results[0].proposed_actions, tuple)
        assert isinstance(instance.module_results[0].warnings, tuple)

        with pytest.raises(AttributeError):
            instance.proposed_actions.append(action)  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            instance.module_results.append(mod_res)  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            instance.warnings.append("forged")  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            instance.module_results[0].proposed_actions.append(action)  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            instance.module_results[0].warnings.append("forged")  # type: ignore[attr-defined]

        # Direct attribute replacement and nested output mutation remain blocked
        with pytest.raises(ValidationError):
            instance.proposed_actions = ()  # type: ignore[misc]
        with pytest.raises(ValidationError):
            instance.module_results[0].warnings = ()  # type: ignore[misc]
        with pytest.raises(TypeError):
            instance.module_results[0].output_data["approved"] = True  # type: ignore[index]
        with pytest.raises(TypeError):
            instance.proposed_actions[0].payload["approved"] = True  # type: ignore[index]


def test_model_copy_update_cannot_bypass_validation_or_invariants():
    action = ProposedActionDescription.model_validate(make_proposed_action())
    mod_res = ModuleWorkflowResult(
        module="calendar",
        workflow_status="awaiting_user_review",
        summary="Prepared calendar event proposal.",
        proposed_actions=[action],
        output_data={"proposal_id": "prop_001"},
    )
    resp = AssistantResponse(
        response_id="resp_copy",
        response_status="completed_for_review",
        intent_classification=AssistantIntentClassification.model_validate(
            make_single_intent()
        ),
        assistant_message="Ready for review.",
        module_results=[mod_res],
        proposed_actions=[action],
    )

    # Forging approval/execution flags via model_copy(update=...) is blocked
    with pytest.raises(ValidationError):
        action.model_copy(update={"approved": True})
    with pytest.raises(ValidationError):
        action.model_copy(update={"executed": True})
    with pytest.raises(ValidationError):
        action.model_copy(update={"fingerprint_is_authorization": True})
    with pytest.raises(ValidationError):
        resp.model_copy(update={"approved": True})
    with pytest.raises(ValidationError):
        resp.model_copy(update={"executed": True})
    with pytest.raises(ValidationError):
        resp.model_copy(update={"auto_execute_allowed": True})

    # Injecting unsafe nested payload/output_data via model_copy(update=...) is blocked
    with pytest.raises(ValidationError, match="truthy value"):
        action.model_copy(update={"payload": {"nested": {"approved": True}}})
    with pytest.raises(ValidationError, match="sensitive key"):
        mod_res.model_copy(update={"output_data": {"oauthToken": "secret"}})

    # Replacing collections with inconsistent/duplicate values via model_copy(update=...) is blocked
    with pytest.raises(ValidationError, match="Duplicate action_id"):
        resp.model_copy(update={"proposed_actions": [action, action]})
    with pytest.raises(ValidationError, match="does not match enclosing module"):
        bills_action = ProposedActionDescription.model_validate(
            make_proposed_action(action_id="act_bill", module="bills")
        )
        mod_res.model_copy(update={"proposed_actions": [bills_action]})
    with pytest.raises(ValidationError, match="clarification_request"):
        resp.model_copy(update={"response_status": "needs_clarification"})

    # deep=True copy succeeds cleanly without MappingProxyType deepcopy error and keeps immutability
    copied = resp.model_copy(deep=True)
    assert isinstance(copied.proposed_actions, tuple)
    assert isinstance(copied.module_results[0].output_data["proposal_id"], str)
    with pytest.raises(TypeError):
        copied.proposed_actions[0].payload["approved"] = True  # type: ignore[index]


def test_tuple_collections_serialize_as_json_lists_and_round_trip():
    import json

    action = ProposedActionDescription.model_validate(make_proposed_action())
    mod_res = ModuleWorkflowResult(
        module="calendar",
        workflow_status="awaiting_user_review",
        summary="Prepared calendar event proposal.",
        proposed_actions=[action],
        output_data={"proposal_id": "prop_001", "tags": ["meeting", "team"]},
        warnings=["Check timezone"],
    )
    resp = AssistantResponse(
        response_id="resp_json",
        response_status="completed_for_review",
        intent_classification=AssistantIntentClassification.model_validate(
            make_single_intent()
        ),
        assistant_message="Ready for review.",
        module_results=[mod_res],
        proposed_actions=[action],
        warnings=["Review before confirming"],
    )

    dumped = resp.model_dump()
    assert isinstance(dumped["module_results"], list)
    assert isinstance(dumped["proposed_actions"], list)
    assert isinstance(dumped["warnings"], list)
    assert isinstance(dumped["module_results"][0]["proposed_actions"], list)
    assert isinstance(dumped["module_results"][0]["warnings"], list)
    assert isinstance(dumped["module_results"][0]["output_data"], dict)
    assert isinstance(dumped["module_results"][0]["output_data"]["tags"], list)
    assert isinstance(dumped["intent_classification"]["target_modules"], list)

    parsed_json = json.loads(resp.model_dump_json())
    assert isinstance(parsed_json["proposed_actions"], list)
    assert isinstance(parsed_json["module_results"], list)

    round_tripped = AssistantResponse.model_validate(parsed_json)
    assert round_tripped.proposed_actions == resp.proposed_actions
    assert isinstance(round_tripped.proposed_actions, tuple)
    assert isinstance(round_tripped.module_results, tuple)
    assert isinstance(round_tripped.warnings, tuple)
    assert round_tripped.response_language is None


def test_language_metadata_fields_backward_compatibility_and_safety():
    from types import SimpleNamespace

    from app.services.assistant_schemas import AssistantContextMetadata
    from app.services.central_assistant_service import AssistantExecutionContext

    # Backward compatibility: existing payloads without language metadata work cleanly
    legacy_req = AssistantUserRequest.model_validate({
        "user_message": "Check my calendar tomorrow.",
    })
    assert legacy_req.input_language is None
    assert legacy_req.preferred_response_language is None
    assert not hasattr(legacy_req, "stt_detected_language")
    legacy_lang = legacy_req.resolve_language_preferences()
    assert legacy_lang.input_language is None
    assert legacy_lang.response_language == "en"

    # Spoofing stt_detected_language on client-facing AssistantUserRequest is rejected.
    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "Check my calendar tomorrow.",
            "stt_detected_language": "hi",
        })

    # Valid normalized client language metadata + trusted server STT execution context.
    req_bn = AssistantUserRequest.model_validate({
        "user_message": "আগামীকাল 10 AM এ meeting schedule করুন।",
        "input_language": " BN ",
        "preferred_response_language": " EN ",
    })
    assert req_bn.input_language == "bn"
    assert req_bn.preferred_response_language == "en"

    # Without trusted STT context, explicit input_language resolves "bn".
    resolved_no_stt = req_bn.resolve_language_preferences()
    assert resolved_no_stt.input_language == "bn"
    assert resolved_no_stt.input_resolution_source == "explicit_input_language"
    assert resolved_no_stt.response_language == "en"
    assert resolved_no_stt.response_language_source == "preferred_response_language"

    # Trusted AssistantExecutionContext provides STT metadata with highest input precedence.
    trusted_stt_ctx = AssistantExecutionContext.from_trusted_backend(
        stt_detected_language="hi-IN",
    )
    resolved_with_stt = req_bn.resolve_language_preferences(
        execution_context=trusted_stt_ctx,
    )
    assert resolved_with_stt.input_language == "hi"
    assert resolved_with_stt.input_resolution_source == "stt_metadata"
    assert resolved_with_stt.response_language == "en"
    assert resolved_with_stt.response_language_source == "preferred_response_language"

    # Untrusted execution_context objects (dicts, metadata models, duck-typed objects) are rejected.
    with pytest.raises((TypeError, ValueError)):
        req_bn.resolve_language_preferences(
            execution_context={"stt_detected_language": "hi", "trusted_backend_context": True},
        )
    with pytest.raises((TypeError, ValueError)):
        req_bn.resolve_language_preferences(
            execution_context=AssistantContextMetadata(),
        )
    fake_ctx = SimpleNamespace(
        trusted_backend_context=True,
        stt_detected_language="hi",
        assert_unmodified=lambda: None,
    )
    with pytest.raises((TypeError, ValueError)):
        req_bn.resolve_language_preferences(execution_context=fake_ctx)

    # Explicit input_language="en" overrides Devanagari text when STT metadata is absent.
    req_explicit_en_over_hi = AssistantUserRequest.model_validate({
        "user_message": "कल 10 AM को project sync schedule करें।",
        "input_language": "en",
    })
    resolved_override = req_explicit_en_over_hi.resolve_language_preferences(
        execution_context=AssistantExecutionContext.from_trusted_backend(),
    )
    assert resolved_override.input_language == "en"
    assert resolved_override.input_resolution_source == "explicit_input_language"

    # Invalid codes, wrong types, control chars, voice dicts, and approval flag bypasses remain blocked.
    for bad_val in ("fr", "hi\n", 123, True, {"code": "hi"}):
        with pytest.raises(ValidationError):
            AssistantUserRequest.model_validate({
                "user_message": "Hello",
                "input_language": bad_val,
            })
        with pytest.raises(ValidationError):
            AssistantUserRequest.model_validate({
                "user_message": "Hello",
                "preferred_response_language": bad_val,
            })

    with pytest.raises(ValidationError):
        AssistantUserRequest.model_validate({
            "user_message": "Hello",
            "voice_metadata": {"approved": True},
        })
    with pytest.raises(ValidationError):
        req_bn.model_copy(update={"input_language": "fr"})

    # AssistantResponse optional response_language stays immutable and never weakens locks.
    resp_hi = AssistantResponse(
        response_id="resp_lang_01",
        response_status="no_action_needed",
        intent_classification=AssistantIntentClassification.model_validate({
            "primary_intent": "general_qna",
            "target_modules": [],
            "module_intents": [],
            "is_multi_module": False,
            "requires_clarification": False,
            "confidence": 0.95,
            "reasoning": "General informational question.",
        }),
        assistant_message="All external actions require approval.",
        response_language=" HI ",
    )
    assert resp_hi.response_language == "hi"
    assert resp_hi.approved is False
    assert resp_hi.auto_execute_allowed is False
    assert resp_hi.executed is False
    parsed = AssistantResponse.model_validate_json(resp_hi.model_dump_json())
    assert parsed.response_language == "hi"
    with pytest.raises(ValidationError):
        resp_hi.model_copy(update={"response_language": "xx"})
    with pytest.raises(ValidationError):
        resp_hi.model_copy(update={"response_language": "hi", "approved": True})
