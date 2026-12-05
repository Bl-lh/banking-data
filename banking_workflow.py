"""Moteur de regles bancaires Niveau 2 & 3 (source unique de verite).

Partage entre l'interface Streamlit (app.py) et le CLI interactif (chat_agent.py)
pour eviter toute duplication des regles de verification, blocage, ticket et escalade.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from banking_schema import normalize_field
from bank_tools import (
    ESCALATION_THRESHOLD_MAD,
    block_card,
    create_ticket,
    escalate_to_human,
    find_customer,
)

BLOCK_TYPES = {"lost_card", "stolen_card", "unrecognized_transaction"}

FIELD_LABELS = {
    "full_name": "Nom complet",
    "cin": "CIN",
    "phone": "Téléphone",
    "incident_type": "Incident",
    "incident_date": "Date",
    "amount_mad": "Montant (MAD)",
    "card_last4": "Carte",
    "city": "Ville",
}


@dataclass
class BankSession:
    turns: list[str] = field(default_factory=list)
    verified: bool = False
    verify_attempts: int = 0
    blocked: bool = False
    ticket_id: str | None = None
    escalated: bool = False
    escalation_id: str | None = None
    cust: dict | None = None
    final_ticket_json: dict | None = None


def identity_matches(cust: dict, fields: dict) -> tuple[bool, str | None]:
    """Verifie nom OU telephone, ainsi que l'appartenance de la carte si fournie."""
    name_ok = bool(fields.get("full_name")) and (
        normalize_field("full_name", fields["full_name"]) == normalize_field("full_name", cust["full_name"])
    )
    phone_ok = bool(fields.get("phone")) and (
        normalize_field("phone", fields["phone"]) == normalize_field("phone", cust["phone"])
    )
    if not (name_ok or phone_ok):
        return False, "nom/téléphone différent du dossier"
    if fields.get("card_last4"):
        if not any(c["last4"] == fields["card_last4"] for c in cust["cards"]):
            return False, f"carte ****{fields['card_last4']} absente du dossier"
    return True, None


def apply_bank_rules(
    session: BankSession,
    res: dict,
    today: str,
    use_tools: bool = True,
) -> tuple[list[str], list[tuple[str, dict]]]:
    """Execute les regles bancaires deterministes et retourne (notes_client, actions_executees)."""
    notes: list[str] = []
    actions: list[tuple[str, dict]] = []
    if not use_tools or res["status"] == "out_of_scope" or session.escalated:
        return notes, actions

    fields = res["fields"]
    cin = fields.get("cin")

    # 1) Verification d'identite avant toute action
    if cin and not session.verified:
        if fields.get("full_name") or fields.get("phone") or session.cust is None:
            cust = find_customer(cin)
            actions.append(("find_customer", cust))
            if not cust.get("found"):
                session.verify_attempts += 1
                if session.verify_attempts >= 2:
                    esc = escalate_to_human("CIN not found after retry", cin)
                    actions.append(("escalate_to_human", esc))
                    session.escalated = True
                    session.escalation_id = esc["escalation_id"]
                    notes.append(f"Un conseiller va vous rappeler ({esc['escalation_id']}).")
                else:
                    notes.append("Ce numéro de CIN n'a pas été trouvé. Pouvez-vous le vérifier ?")
            elif fields.get("full_name") or fields.get("phone"):
                ok, reason = identity_matches(cust, fields)
                if ok:
                    session.verified = True
                    session.cust = cust
                else:
                    session.verify_attempts += 1
                    if session.verify_attempts >= 2:
                        esc = escalate_to_human(f"identity mismatch: {reason}", cin)
                        actions.append(("escalate_to_human", esc))
                        session.escalated = True
                        session.escalation_id = esc["escalation_id"]
                        notes.append(f"Un conseiller va vous rappeler ({esc['escalation_id']}).")
                    else:
                        notes.append(f"Vérification impossible ({reason}). Merci de revérifier vos informations.")

    # 2) Blocage immediat pour perte/vol/fraude des que identite + carte sont verifiees
    if (
        session.verified
        and not session.blocked
        and fields.get("incident_type") in BLOCK_TYPES
        and fields.get("card_last4")
    ):
        blk = block_card(cin, fields["card_last4"])
        actions.append(("block_card", blk))
        if blk.get("ok"):
            session.blocked = True
            notes.append(f"🔒 Carte `**** {fields['card_last4']}` bloquée immédiatement.")

    # 3) Creation du ticket une fois la declaration complete et verifiee (+ escalade si > 10 000 DH)
    if session.verified and res["status"] == "complete" and not session.ticket_id:
        tkt = create_ticket(fields, today=today)
        actions.append(("create_ticket", tkt))
        if tkt.get("ok"):
            session.ticket_id = tkt["ticket_id"]
            notes.append(f"✅ Déclaration enregistrée — Ticket **{tkt['ticket_id']}**.")
            if fields.get("amount_mad") and fields["amount_mad"] > ESCALATION_THRESHOLD_MAD:
                esc = escalate_to_human(f"amount {fields['amount_mad']} > {ESCALATION_THRESHOLD_MAD}", cin)
                actions.append(("escalate_to_human", esc))
                session.escalated = True
                session.escalation_id = esc["escalation_id"]
                notes.append(f"📞 Un conseiller humain vous rappellera ({esc['escalation_id']}).")

    return notes, actions


def build_final_reply(session: BankSession, res: dict, notes: list[str]) -> str:
    """Construit la reponse client en evitant d'annoncer 'enregistree' si la verif a echoue."""
    if notes and not session.verified:
        reply = "\n\n".join(notes)
    else:
        reply = res.get("reply") or ""
        if notes:
            reply = (reply + "\n\n" + "\n".join(notes)).strip()
        if not reply:
            reply = "Pouvez-vous préciser les informations manquantes ?"

    if session.ticket_id and session.final_ticket_json is None:
        session.final_ticket_json = {
            "ticket_id": session.ticket_id,
            "status": res["status"],
            "fields": res["fields"],
            "missing": res["missing"],
            "reply": reply,
            "actions": {
                "customer_verified": session.verified,
                "card_blocked": session.blocked,
                "escalated_to_human": session.escalated,
            },
        }
    return reply
