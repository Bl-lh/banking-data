"""Model-callable tools for classifying banking incident declarations."""
from __future__ import annotations

import unicodedata
from typing import Any

from banking_schema import INCIDENT_TYPES

_CLASSIFICATION_LABELS = [*INCIDENT_TYPES, "out_of_scope"]

CLASSIFY_INCIDENT_TOOL = {
    "type": "function",
    "function": {
        "name": "classify_incident",
        "description": (
            "Classify the customer's request as exactly one supported banking "
            "incident, or out_of_scope. lost_card means lost or misplaced; "
            "stolen_card means stolen; card_swallowed_atm means retained by an "
            "ATM; unrecognized_transaction means a transaction the customer "
            "does not recognize; failed_transfer means a transfer failed or "
            "did not arrive. Include an exact evidence quote for an incident."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "incident_type": {
                    "type": "string",
                    "enum": _CLASSIFICATION_LABELS,
                },
                "evidence": {
                    "type": ["string", "null"],
                    "description": (
                        "Exact text copied from the current customer message "
                        "that supports the selected incident; null for "
                        "out_of_scope or a continuation of the known incident."
                    ),
                },
            },
            "required": ["incident_type", "evidence"],
            "additionalProperties": False,
        },
    },
}


def classify_incident(
    incident_type: str,
    evidence: str | None,
    customer_message: str,
    known_incident_type: str | None = None,
) -> dict[str, Any]:
    """Validate a model-selected incident label against its evidence."""
    if incident_type not in _CLASSIFICATION_LABELS:
        return {"valid": False, "error": "Unsupported incident label"}
    if incident_type == "out_of_scope":
        return {
            "valid": True,
            "is_incident": False,
            "incident_type": None,
            "evidence": None,
        }

    if evidence:
        normalized_message = _normalize(evidence)
        if normalized_message not in _normalize(customer_message):
            return {"valid": False, "error": "Evidence is not in the customer message"}
    elif incident_type != known_incident_type:
        return {"valid": False, "error": "Incident classification requires evidence"}

    return {
        "valid": True,
        "is_incident": True,
        "incident_type": incident_type,
        "evidence": evidence,
    }


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
