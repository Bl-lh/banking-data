"""LangGraph workflow for Darija banking incident declarations.

The extraction and reply callbacks are deliberately injected so the workflow
does not assume a model provider or require API credentials.
"""
from __future__ import annotations

import datetime as dt
import mimetypes
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypedDict

import bank_tools
from banking_schema import (
    FIELDS,
    norm_name,
    norm_phone,
    normalize_field,
    required_fields,
    validate_fields,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict, total=False):
    user_message: str
    today: str
    fields: dict[str, Any]
    is_incident: bool
    missing: list[str]
    field_errors: dict[str, str]
    status: str
    customer_cin: str
    customer_record: dict[str, Any]
    identity_verified: bool
    card_verified: bool
    verification_failures: int
    verification_issue: str
    verification_field: str
    blocked_cards: list[str]
    ticket_id: str
    escalated: bool
    action_error: str
    actions: list[dict[str, Any]]
    reply: str
    reply_style: str
    image_references: list[str]
    new_image_references: list[str]
    output: dict[str, Any]


Extractor = Callable[
    [str, Mapping[str, object], str],
    Mapping[str, object],
]
ReplyWriter = Callable[[str, str, Mapping[str, object]], str]
ReplyStyleDetector = Callable[[str, str | None], str]
AudioTranscriber = Callable[[bytes, str | None], str]
ImageAnalyzer = Callable[[bytes, str], str]

_CARD_INCIDENTS = {
    "lost_card",
    "stolen_card",
    "card_swallowed_atm",
    "unrecognized_transaction",
}
_BLOCKING_INCIDENTS = {"lost_card", "stolen_card", "unrecognized_transaction"}
_IDENTITY_FIELDS = {"cin", "full_name", "phone", "card_last4"}
_REPLY_STYLES = {"arabic", "arabizi", "french"}


def _empty_fields() -> dict[str, Any]:
    return {field: None for field in FIELDS}


def _normalized_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    normalized = _empty_fields()
    for field in FIELDS:
        value = fields.get(field)
        if value is None:
            continue
        # Names must retain the customer's original spelling and script.
        normalized[field] = (
            str(value).strip()
            if field == "full_name"
            else normalize_field(field, value)
        )
    return normalized


def _missing_fields(fields: Mapping[str, Any], errors: Mapping[str, str]) -> list[str]:
    required = required_fields(fields.get("incident_type"))
    return [field for field in required if fields.get(field) is None or field in errors]


def _append_action(state: AgentState, tool: str, result: Mapping[str, Any]) -> list[dict[str, Any]]:
    actions = list(state.get("actions", []))
    actions.append({"tool": tool, "result": dict(result)})
    return actions


def _escalate(state: AgentState, reason: str) -> dict[str, Any]:
    if state.get("escalated"):
        return {}
    result = bank_tools.escalate_to_human(reason, state.get("fields", {}).get("cin"))
    return {
        "escalated": True,
        "actions": _append_action(state, "escalate_to_human", result),
    }


def build_agent(
    extractor: Extractor,
    reply_writer: ReplyWriter,
    *,
    reply_style_detector: ReplyStyleDetector | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Build a checkpointed LangGraph agent.

    The extractor returns ``{"is_incident": bool, "fields": {...}}``. It may
    return only newly identified fields; ``None`` values never erase prior
    answers. The reply writer receives the latest customer message, a trusted
    response instruction, and the current state context. An optional style
    detector selects the reply style before validation or banking actions.
    """

    def extract(state: AgentState) -> dict[str, Any]:
        message = state.get("user_message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("user_message must be a non-empty string")
        today = dt.date.fromisoformat(state.get("today", dt.date.today().isoformat())).isoformat()
        previous_style = state.get("reply_style")
        reply_style = (
            reply_style_detector(message, previous_style)
            if reply_style_detector
            else previous_style or "french"
        )
        if not isinstance(reply_style, str) or reply_style not in _REPLY_STYLES:
            raise ValueError(
                "reply_style_detector must return arabic, arabizi, or french"
            )
        current = _normalized_fields(state.get("fields", {}))
        extracted = extractor(message, current, today)
        if not isinstance(extracted, Mapping):
            raise TypeError("extractor must return a mapping")
        is_incident = extracted.get("is_incident")
        if not isinstance(is_incident, bool):
            raise ValueError("extractor must return a boolean is_incident")
        patch = extracted.get("fields", {})
        if not isinstance(patch, Mapping):
            raise TypeError("extractor fields must be a mapping")
        unknown = set(patch) - set(FIELDS)
        if unknown:
            raise ValueError(f"extractor returned unknown fields: {sorted(unknown)}")

        updated = dict(current)
        for field, value in patch.items():
            if value is not None:
                updated[field] = (
                    str(value).strip()
                    if field == "full_name"
                    else normalize_field(field, value)
                )

        changed_identity = [
            field
            for field in _IDENTITY_FIELDS
            if current.get(field) != updated.get(field)
        ]
        result: dict[str, Any] = {
            "fields": updated,
            "is_incident": is_incident,
            "today": today,
            "reply_style": reply_style,
        }
        new_image_references = state.get("new_image_references", [])
        if new_image_references:
            result["image_references"] = list(
                dict.fromkeys(
                    [*state.get("image_references", []), *new_image_references]
                )
            )
            result["new_image_references"] = []
        if changed_identity:
            result.update(identity_verified=False, card_verified=False)
            if "cin" in changed_identity:
                result.update(
                    customer_cin="",
                    customer_record={},
                    verification_failures=0,
                )
            result["verification_issue"] = ""
            result["verification_field"] = ""
        errors = dict(state.get("field_errors", {}))
        for field in patch:
            errors.pop(field, None)
        result["field_errors"] = errors
        return result

    def validate(state: AgentState) -> dict[str, Any]:
        if not state.get("is_incident"):
            return {"missing": [], "status": "out_of_scope"}
        fields = _normalized_fields(state.get("fields", {}))
        errors = dict(state.get("field_errors", {}))
        errors.update(
            validate_fields(
                {field: value for field, value in fields.items() if value is not None},
                state["today"],
            )
        )
        for field in errors:
            if field in fields:
                fields[field] = None
        missing = _missing_fields(fields, errors)
        return {
            "fields": fields,
            "field_errors": errors,
            "missing": missing,
            "status": "needs_clarification" if missing else "complete",
        }

    def route_after_validation(state: AgentState) -> str:
        if not state.get("is_incident"):
            return "respond"
        if state.get("fields", {}).get("cin") and not state.get("identity_verified"):
            return "verify"
        return "act"

    def verify(state: AgentState) -> dict[str, Any]:
        fields = state["fields"]
        cin = fields.get("cin")
        if not cin:
            return {}

        record = state.get("customer_record", {})
        if state.get("customer_cin") != cin or not record:
            record = bank_tools.find_customer(cin)
            if not record.get("found"):
                failures = state.get("verification_failures", 0) + 1
                result: dict[str, Any] = {
                    "customer_cin": cin,
                    "customer_record": {},
                    "identity_verified": False,
                    "card_verified": False,
                    "verification_failures": failures,
                    "verification_issue": "customer_not_found",
                    "verification_field": "cin",
                }
                if failures >= 2:
                    result.update(_escalate(state, "Customer CIN could not be verified"))
                return result
            state_update: dict[str, Any] = {
                "customer_cin": cin,
                "customer_record": record,
            }
        else:
            state_update = {}

        name = fields.get("full_name")
        phone = fields.get("phone")
        candidates = [
            (name is not None, norm_name(name) == norm_name(record.get("full_name", "")), "full_name"),
            (phone is not None, norm_phone(phone) == norm_phone(record.get("phone", "")), "phone"),
        ]
        supplied = [candidate for candidate in candidates if candidate[0]]
        if not supplied:
            state_update.update(identity_verified=False, card_verified=False)
            return state_update

        if not any(candidate[1] for candidate in supplied):
            failures = state.get("verification_failures", 0) + 1
            failed_field = supplied[0][2]
            state_update.update(
                identity_verified=False,
                card_verified=False,
                verification_failures=failures,
                verification_issue="identity_mismatch",
                verification_field=failed_field,
            )
            if failures >= 2:
                state_update.update(_escalate(state, "Customer identity could not be verified"))
            return state_update

        state_update.update(
            identity_verified=True,
            verification_failures=0,
            verification_issue="",
            verification_field="",
        )
        incident_type = fields.get("incident_type")
        if incident_type not in _CARD_INCIDENTS or not fields.get("card_last4"):
            state_update["card_verified"] = incident_type not in _CARD_INCIDENTS
            return state_update

        owned_cards = {str(card.get("last4")) for card in record.get("cards", [])}
        if fields["card_last4"] not in owned_cards:
            updated_fields = dict(fields)
            updated_fields["card_last4"] = None
            errors = dict(state.get("field_errors", {}))
            errors["card_last4"] = "card does not belong to this customer"
            missing = _missing_fields(updated_fields, errors)
            failures = state.get("verification_failures", 0) + 1
            state_update.update(
                fields=updated_fields,
                field_errors=errors,
                missing=missing,
                status="needs_clarification" if missing else state.get("status"),
                card_verified=False,
                verification_failures=failures,
                verification_issue="card_mismatch",
                verification_field="card_last4",
            )
            if failures >= 2:
                state_update.update(_escalate(state, "Customer card could not be verified"))
            return state_update

        state_update["card_verified"] = True
        return state_update

    def act(state: AgentState) -> dict[str, Any]:
        if (
            not state.get("identity_verified")
            or state.get("verification_issue")
            or state.get("escalated")
        ):
            return {}

        fields = state["fields"]
        incident_type = fields.get("incident_type")
        actions = list(state.get("actions", []))
        updates: dict[str, Any] = {}

        if (
            incident_type in _BLOCKING_INCIDENTS
            and state.get("card_verified")
            and fields.get("card_last4")
            and fields["card_last4"] not in state.get("blocked_cards", [])
        ):
            result = bank_tools.block_card(fields["cin"], fields["card_last4"])
            actions = _append_action({**state, "actions": actions}, "block_card", result)
            updates["actions"] = actions
            if not result.get("ok"):
                updates["action_error"] = str(result.get("error", "card block failed"))
                updates.update(
                    _escalate({**state, **updates}, "Card could not be blocked")
                )
                return updates
            updates["blocked_cards"] = [
                *state.get("blocked_cards", []),
                fields["card_last4"],
            ]

        missing = state.get("missing", [])
        if missing or state.get("ticket_id"):
            return updates

        result = bank_tools.create_ticket(
            fields,
            today=state["today"],
            attachments=state.get("image_references", []),
        )
        actions = _append_action({**state, "actions": updates.get("actions", actions)}, "create_ticket", result)
        updates["actions"] = actions
        if not result.get("ok"):
            updates["action_error"] = str(result)
            updates.update(
                _escalate(
                    {**state, **updates},
                    "Incident ticket could not be created",
                )
            )
            return updates

        updates["ticket_id"] = result["ticket_id"]
        amount = fields.get("amount_mad")
        if amount is not None and amount > bank_tools.ESCALATION_THRESHOLD_MAD:
            updates.update(
                _escalate(
                    {**state, **updates},
                    "Incident amount exceeds 10,000 MAD",
                )
            )
        return updates

    def respond(state: AgentState) -> dict[str, Any]:
        reply_style = state.get("reply_style", "french")
        requested_field = ""
        if not state.get("is_incident"):
            instruction = "politely_redirect_out_of_scope"
            output_fields = _empty_fields()
            missing: list[str] = []
            status = "out_of_scope"
        else:
            output_fields = _normalized_fields(state.get("fields", {}))
            missing = list(state.get("missing", []))
            status = "needs_clarification" if missing else "complete"
            if state.get("escalated"):
                instruction = "explain_human_handoff"
            elif state.get("verification_issue"):
                requested_field = state.get("verification_field", "identity")
                instruction = (
                    f"ask_customer_to_check_{requested_field}"
                )
            elif state.get("action_error"):
                instruction = "explain_action_failure_and_handoff"
            elif missing:
                requested_field = missing[0]
                instruction = f"ask_only_for_{requested_field}"
            elif state.get("ticket_id"):
                instruction = "confirm_ticket_and_give_ticket_number"
            elif state.get("blocked_cards"):
                instruction = "confirm_card_blocked_and_ask_next_missing_field"
            else:
                instruction = "confirm_declaration"

        context = {
            "status": status,
            "reply_style": reply_style,
            "fields": output_fields,
            "missing": [requested_field] if requested_field else [],
            "requested_field": requested_field or None,
            "field_errors": state.get("field_errors", {}),
            "verification_issue": state.get("verification_issue", ""),
            "verification_field": state.get("verification_field", ""),
            "ticket_id": state.get("ticket_id", ""),
            "escalated": state.get("escalated", False),
            "action_error": state.get("action_error", ""),
        }
        reply = reply_writer(state.get("user_message", ""), instruction, context)
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("reply_writer must return a non-empty string")
        output = {
            "status": status,
            "fields": output_fields,
            "missing": missing,
            "reply": reply.strip(),
        }
        return {
            "status": status,
            "reply": reply.strip(),
            "reply_style": reply_style,
            "output": output,
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("extract", extract)
    workflow.add_node("validate", validate)
    workflow.add_node("verify", verify)
    workflow.add_node("act", act)
    workflow.add_node("respond", respond)
    workflow.add_edge(START, "extract")
    workflow.add_edge("extract", "validate")
    workflow.add_conditional_edges(
        "validate",
        route_after_validation,
        {"verify": "verify", "act": "act", "respond": "respond"},
    )
    workflow.add_edge("verify", "act")
    workflow.add_edge("act", "respond")
    workflow.add_edge("respond", END)
    return workflow.compile(checkpointer=checkpointer or MemorySaver())


def run_turn(
    agent: Any,
    thread_id: str,
    user_message: str,
    *,
    today: str | None = None,
    image_references: list[str] | None = None,
) -> AgentState:
    """Run one customer turn, retaining state for subsequent calls on this thread."""
    if not thread_id.strip():
        raise ValueError("thread_id must be non-empty")
    inputs: dict[str, Any] = {
        "user_message": user_message,
        "today": today or dt.date.today().isoformat(),
    }
    if image_references is not None:
        inputs["new_image_references"] = image_references
    return agent.invoke(inputs, config={"configurable": {"thread_id": thread_id}})


def run_audio_turn(
    agent: Any,
    thread_id: str,
    audio_data: bytes,
    transcriber: AudioTranscriber,
    *,
    mime_type: str | None = None,
    today: str | None = None,
) -> AgentState:
    """Transcribe one audio message, then process its text as a normal turn."""
    if not isinstance(audio_data, bytes):
        raise TypeError("audio_data must be bytes")
    if not audio_data:
        raise ValueError("audio_data must not be empty")

    transcript = transcriber(audio_data, mime_type)
    if not isinstance(transcript, str):
        raise TypeError("transcriber must return text")
    transcript = transcript.strip()
    if not transcript:
        raise ValueError("transcriber returned an empty transcript")

    return run_turn(agent, thread_id, transcript, today=today)


def run_image_turn(
    agent: Any,
    thread_id: str,
    image_path: str | Path,
    analyzer: ImageAnalyzer,
    *,
    user_message: str = "",
    today: str | None = None,
) -> AgentState:
    """Analyze an image, retain its source reference, and process its text."""
    path = Path(image_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("image_path must point to a file")
    mime_type = mimetypes.guess_type(path.name)[0]
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("image_path must use a supported image file extension")

    image_text = analyzer(path.read_bytes(), mime_type)
    if not isinstance(image_text, str):
        raise TypeError("image analyzer must return text")
    image_text = image_text.strip()
    if not image_text:
        raise ValueError("image analyzer returned no text")

    image_content = f"[Texte relevé de l’image]\n{image_text}"
    message = (
        f"{user_message.strip()}\n\n{image_content}"
        if user_message.strip()
        else image_content
    )
    return run_turn(
        agent,
        thread_id,
        message,
        today=today,
        image_references=[str(path)],
    )
