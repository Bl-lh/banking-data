"""Fake bank back-office for Level 3 of the hackathon. Standard library only.

Your agent calls these functions as tools. Every call is written to
actions_log.jsonl, so the jury can see exactly what your agent did.

    from bank_tools import find_customer, block_card, create_ticket, escalate_to_human, TOOL_SPECS

The data lives in bank_customers.json (fake customers, one per CIN).
Blocked cards are kept in memory for the life of the process; call reset() to start over.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re

from banking_schema import FIELDS, normalize_field, required_fields, validate_fields

_HERE = os.path.dirname(os.path.abspath(__file__))
_DB_PATH = (
    os.path.join(_HERE, "data", "bank_customers.json")
    if os.path.exists(os.path.join(_HERE, "data", "bank_customers.json"))
    else os.path.join(_HERE, "bank_customers.json")
)
LOG_PATH = os.path.join(_HERE, "actions_log.jsonl")

ESCALATION_THRESHOLD_MAD = 10_000

_db: dict = {}
_tickets: list = []
_counter = {"ticket": 0, "escalation": 0}


def _load():
    _db.clear()
    with open(_DB_PATH, encoding="utf-8") as f:
        for c in json.load(f):
            _db[c["cin"]] = {**c, "cards": [dict(x) for x in c["cards"]]}


def reset():
    """Reload the customer base, unblock all cards, forget tickets. Does not clear the log file."""
    _load()
    _tickets.clear()
    _counter.update(ticket=0, escalation=0)


def _log(tool, args, result):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"),
                            "tool": tool, "args": args, "result": result}, ensure_ascii=False) + "\n")
    return result


def _norm_cin(cin):
    return re.sub(r"\s+", "", str(cin or "")).upper()


# ------------------------------------------------------------------------ tools
def find_customer(cin: str) -> dict:
    """Look up a customer by CIN. Returns name, phone and cards on file, or found=False."""
    c = _db.get(_norm_cin(cin))
    if not c:
        res = {"found": False}
    else:
        res = {"found": True, "cin": c["cin"], "full_name": c["full_name"], "phone": c["phone"],
               "cards": [dict(x) for x in c["cards"]]}
    return _log("find_customer", {"cin": cin}, res)


def block_card(cin: str, card_last4: str) -> dict:
    """Block one card of a customer. Fails if the card does not belong to this CIN."""
    c = _db.get(_norm_cin(cin))
    last4 = re.sub(r"\D", "", str(card_last4 or ""))
    if not c:
        res = {"ok": False, "error": "unknown CIN"}
    else:
        card = next((x for x in c["cards"] if x["last4"] == last4), None)
        if not card:
            res = {"ok": False, "error": "this card does not belong to this customer"}
        elif card["status"] == "blocked":
            res = {"ok": True, "already_blocked": True}
        else:
            card["status"] = "blocked"
            res = {"ok": True, "blocked": last4}
    return _log("block_card", {"cin": cin, "card_last4": card_last4}, res)


def create_ticket(
    declaration: dict,
    today: str | None = None,
    attachments: list[str] | None = None,
) -> dict:
    """Open an incident ticket. `declaration` uses the same 8 fields as the dataset.
    Refused if a required field is missing or a value breaks the format rules.
    Attachments are local source-file references retained with the ticket."""
    today = today or dt.date.today().isoformat()
    attachments = list(attachments or [])
    fields = {f: declaration.get(f) for f in FIELDS}
    itype = normalize_field("incident_type", fields.get("incident_type"))
    missing = [f for f in required_fields(itype) if fields.get(f) in (None, "")]
    errors = validate_fields({k: v for k, v in fields.items() if v is not None}, today)
    if missing or errors:
        res = {"ok": False, "missing": missing, "errors": errors}
    elif _norm_cin(fields["cin"]) not in _db:
        res = {"ok": False, "errors": {"cin": "unknown CIN"}}
    else:
        _counter["ticket"] += 1
        tid = f"INC-{_counter['ticket']:05d}"
        _tickets.append({"ticket_id": tid, **fields, "attachments": attachments})
        res = {"ok": True, "ticket_id": tid}
    return _log(
        "create_ticket",
        {"declaration": declaration, "today": today, "attachments": attachments},
        res,
    )


def escalate_to_human(reason: str, cin: str | None = None) -> dict:
    """Hand the conversation to a human advisor."""
    _counter["escalation"] += 1
    res = {"ok": True, "escalation_id": f"ESC-{_counter['escalation']:05d}",
           "message": "An advisor will call the customer back."}
    return _log("escalate_to_human", {"reason": reason, "cin": cin}, res)


# --------------------------------------------- tool specs for function calling
TOOL_SPECS = [
    {"name": "find_customer",
     "description": "Look up a bank customer by national ID (CIN). Returns full_name, phone and cards on file.",
     "parameters": {"type": "object", "properties": {"cin": {"type": "string"}}, "required": ["cin"]}},
    {"name": "block_card",
     "description": "Block a customer's card. Only after the identity was verified.",
     "parameters": {"type": "object",
                    "properties": {"cin": {"type": "string"}, "card_last4": {"type": "string"}},
                    "required": ["cin", "card_last4"]}},
    {"name": "create_ticket",
     "description": "Open a verified incident ticket and retain optional local attachment references.",
     "parameters": {"type": "object",
                    "properties": {"declaration": {"type": "object", "description": "the 8 fields"},
                                   "today": {"type": "string", "description": "YYYY-MM-DD"},
                                   "attachments": {"type": "array", "items": {"type": "string"}}},
                    "required": ["declaration"]}},
    {"name": "escalate_to_human",
     "description": "Hand the case to a human advisor (identity cannot be verified, large amount, etc.).",
     "parameters": {"type": "object",
                    "properties": {"reason": {"type": "string"}, "cin": {"type": "string"}},
                    "required": ["reason"]}},
]

TOOLS = {"find_customer": find_customer, "block_card": block_card,
         "create_ticket": create_ticket, "escalate_to_human": escalate_to_human}

_load()

if __name__ == "__main__":
    print(find_customer("bj 482910"))
    print(block_card("BJ482910", "9999"))
    print(block_card("BJ482910", "4821"))
    print(create_ticket({"full_name": "Yassine Alaoui", "cin": "BJ482910", "phone": "0661427385",
                         "incident_type": "stolen_card", "incident_date": "2026-12-04",
                         "card_last4": "4821", "city": "Casablanca"}, today="2026-12-05"))
    print(create_ticket({"cin": "BJ482910", "incident_type": "stolen_card"}, today="2026-12-05"))
    print(escalate_to_human("amount above threshold", "CD219874"))
