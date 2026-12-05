#!/usr/bin/env python3
"""CLI interactif pour tester l'agent Gemini (Niveaux 1, 2 et 3).

Reutilise gemini_service.py et banking_workflow.py (aucune duplication).

Usage :
  python3 chat_agent.py
  python3 chat_agent.py --no-tools
  python3 chat_agent.py --model gemini-3.8-flash
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bank_tools import reset as reset_bank
from core.banking_workflow import BankSession, apply_bank_rules, build_final_reply
from core.gemini_service import (
    FALLBACK_MODELS,
    extract_incident,
    load_api_key,
    load_prompt_assets,
    make_gemini_client,
)

sys.stdout.reconfigure(encoding="utf-8")


def run_chat(model: str, today: str, use_tools: bool, shots: int):
    api_key = load_api_key()
    if not api_key:
        print("ATTENTION: GEMINI_API_KEY manquante (.env ou variable d'environnement).")
        sys.exit(1)

    client = make_gemini_client(api_key)
    base, shots_txt = load_prompt_assets(shots=shots)
    models = [model] + [m for m in FALLBACK_MODELS if m != model]
    sess = BankSession()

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
            sess = BankSession()
            reset_bank()
            print("--- Nouvelle conversation ---\n")
            continue

        sess.turns.append(msg)
        try:
            res = extract_incident(client, sess.turns, today, base, shots_txt, models=models)
        except Exception as e:
            print(f"[Erreur API] {e}\n")
            sess.turns.pop()
            continue

        notes, actions = apply_bank_rules(sess, res, today, use_tools=use_tools)
        reply = build_final_reply(sess, res, notes)

        print("\n--- Extraction ---")
        print(f"status  : {res['status']}")
        print(f"missing : {res['missing']}")
        print(f"fields  : {json.dumps(res['fields'], ensure_ascii=False)}")
        if actions:
            print("--- Outils banque ---")
            for name, out in actions:
                print(f"  {name} -> {json.dumps(out, ensure_ascii=False)}")
        print(f"\nAgent  > {reply}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--today", default=dt.date.today().isoformat())
    ap.add_argument("--no-tools", action="store_true", help="desactiver bank_tools (Niveau 1/2 seul)")
    ap.add_argument("--shots", type=int, default=8)
    a = ap.parse_args()
    run_chat(a.model, a.today, not a.no_tools, a.shots)
