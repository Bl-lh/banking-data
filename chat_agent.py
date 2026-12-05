#!/usr/bin/env python3
"""Test interactif de gemini-3.5-flash-lite (Niveaux 1, 2 et 3).

Tu tapes un message client (Darija arabe, arabizi, français ou mix), le script :
  1. Extrait les 8 champs avec gemini-3.5-flash-lite + validation banking_schema.py
  2. Affiche l'etat complet (fields, status, missing)
  3. Applique les regles bancaires (bank_tools.py) si --tools est actif (defaut)
  4. Affiche la reponse de l'agent

Commandes dans le chat :
  /reset   nouvelle conversation
  /quit    quitter

Usage (sur la VM) :
  export GEMINI_API_KEY="ta_cle"
  python3 chat_agent.py
  python3 chat_agent.py --no-tools              # extraction pure (Niveau 1/2)
  python3 chat_agent.py --model gemini-3.8-flash
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

from banking_schema import normalize_field
from bank_tools import (ESCALATION_THRESHOLD_MAD, block_card, create_ticket,
                        escalate_to_human, find_customer, reset as reset_bank)
from benchmark import build_system, clean, load_base_system, make_backend, parse_json, pick_shots
from evaluate import read_jsonl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")

BLOCK_TYPES = {"lost_card", "stolen_card", "unrecognized_transaction"}


def identity_matches(cust: dict, fields: dict) -> tuple[bool, str | None]:
    """Verifie nom OU telephone, et l'appartenance de la carte si fournie."""
    name_ok = bool(fields["full_name"]) and (
        normalize_field("full_name", fields["full_name"]) == normalize_field("full_name", cust["full_name"])
    )
    phone_ok = bool(fields["phone"]) and (
        normalize_field("phone", fields["phone"]) == normalize_field("phone", cust["phone"])
    )
    if not (name_ok or phone_ok):
        return False, "nom/telephone ne correspond pas au CIN"
    if fields["card_last4"]:
        card_ok = any(c["last4"] == fields["card_last4"] for c in cust["cards"])
        if not card_ok:
            return False, f"carte {fields['card_last4']} absente pour ce client"
    return True, None


def run_chat(model: str, today: str, use_tools: bool, shots: int):
    if not os.environ.get("GEMINI_API_KEY"):
        print("ATTENTION: GEMINI_API_KEY n'est pas definie. Fais: export GEMINI_API_KEY=\"...\"")
        sys.exit(1)

    call = make_backend(f"gemini:{model}")
    base = load_base_system()
    shots_txt = pick_shots(read_jsonl(os.path.join(HERE, "train.jsonl")), shots) if shots else ""
    sys_p = build_system(base, shots_txt, today)

    def new_session():
        return {"turns": [], "verified": False, "attempts": 0, "blocked": False,
                "ticket_id": None, "escalated": False, "cust": None}

    sess = new_session()
    print(f"\n=== Agent Darija ({model}) | today={today} | tools={'ON' if use_tools else 'OFF'} ===")
    print("Tape un message client (ou /reset pour recommencer, /quit pour sortir).\n")

    while True:
        try:
            msg = input("Client > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFin.")
            break
        if not msg:
            continue
        if msg.lower() in ("/quit", "/exit", "quit"):
            break
        if msg.lower() == "/reset":
            sess = new_session()
            reset_bank()
            print("--- Nouvelle conversation ---\n")
            continue

        sess["turns"].append(msg)
        user_prompt = "<customer_message>\n" + "\n".join(sess["turns"]) + "\n</customer_message>"

        try:
            raw_text = call(sys_p, user_prompt, {})
        except Exception as e:
            print(f"[Erreur API] {e}\n")
            sess["turns"].pop()
            continue

        res = clean(parse_json(raw_text), today, "\n".join(sess["turns"]))
        fields = res["fields"]
        actions = []
        note = ""

        # ---- Niveau 3 : regles bancaires deterministes (code Python) ----
        if use_tools and res["status"] != "out_of_scope" and not sess["escalated"]:
            cin = fields["cin"]
            # 1) Verification identite des qu'on a CIN + (nom ou tel)
            if cin and not sess["verified"]:
                if fields["full_name"] or fields["phone"] or sess["cust"] is None:
                    cust = find_customer(cin)
                    actions.append(("find_customer", cust))
                    if not cust.get("found"):
                        sess["attempts"] += 1
                        if sess["attempts"] >= 2:
                            esc = escalate_to_human("CIN not found after retry", cin)
                            actions.append(("escalate_to_human", esc))
                            sess["escalated"] = True
                            note = f"[ESCALADE {esc['escalation_id']}] CIN introuvable, un conseiller va vous rappeler."
                        else:
                            note = "CIN introuvable dans nos dossiers. Pouvez-vous verifier votre CIN ?"
                    elif fields["full_name"] or fields["phone"]:
                        ok, reason = identity_matches(cust, fields)
                        if ok:
                            sess["verified"] = True
                            sess["cust"] = cust
                        else:
                            sess["attempts"] += 1
                            if sess["attempts"] >= 2:
                                esc = escalate_to_human(f"identity mismatch: {reason}", cin)
                                actions.append(("escalate_to_human", esc))
                                sess["escalated"] = True
                                note = f"[ESCALADE {esc['escalation_id']}] Verification impossible, un conseiller va vous rappeler."
                            else:
                                note = f"Verification echouee ({reason}). Pouvez-vous verifier vos informations ?"

            # 2) Blocage immediat carte perdue/volee/fraude des identite + carte verifiees
            if (sess["verified"] and not sess["blocked"]
                    and fields["incident_type"] in BLOCK_TYPES and fields["card_last4"]):
                blk = block_card(cin, fields["card_last4"])
                actions.append(("block_card", blk))
                if blk.get("ok"):
                    sess["blocked"] = True
                    note += f" [Carte ****{fields['card_last4']} bloquee]"

            # 3) Creation ticket quand tout est complet et verifie
            if sess["verified"] and res["status"] == "complete" and not sess["ticket_id"]:
                tkt = create_ticket(fields, today=today)
                actions.append(("create_ticket", tkt))
                if tkt.get("ok"):
                    sess["ticket_id"] = tkt["ticket_id"]
                    note += f" [Ticket {tkt['ticket_id']} cree]"
                    if fields["amount_mad"] and fields["amount_mad"] > ESCALATION_THRESHOLD_MAD:
                        esc = escalate_to_human(f"amount {fields['amount_mad']} > {ESCALATION_THRESHOLD_MAD}", cin)
                        actions.append(("escalate_to_human", esc))
                        sess["escalated"] = True
                        note += f" [ESCALADE {esc['escalation_id']} > 10 000 DH — un conseiller vous rappellera]"

        print("\n--- Extraction ---")
        print(f"status  : {res['status']}")
        print(f"missing : {res['missing']}")
        print(f"fields  : {json.dumps(fields, ensure_ascii=False)}")
        if actions:
            print("--- Outils banque ---")
            for name, out in actions:
                print(f"  {name} -> {json.dumps(out, ensure_ascii=False)}")
        reply = res.get("reply") or ""
        if note:
            reply = f"{reply} {note}".strip()
        print(f"\nAgent  > {reply}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--today", default=dt.date.today().isoformat())
    ap.add_argument("--no-tools", action="store_true", help="desactiver bank_tools (Niveau 1/2 seul)")
    ap.add_argument("--shots", type=int, default=8)
    a = ap.parse_args()
    run_chat(a.model, a.today, not a.no_tools, a.shots)
