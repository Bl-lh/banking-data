#!/usr/bin/env python3
"""Application Streamlit — Agent Bancaire Darija (Niveaux 1, 2, 3 + Voice + Scan CIN/Carte).

Lancement :
  pip install -q streamlit google-genai
  export GEMINI_API_KEY="ta_cle"
  streamlit run app.py --server.port 8501 --server.address 0.0.0.0
"""
from __future__ import annotations

import datetime as dt
import json
import os

import streamlit as st
from google import genai
from google.genai import types

from banking_schema import FIELDS, normalize_field, validate_fields
from bank_tools import (
    ESCALATION_THRESHOLD_MAD,
    LOG_PATH,
    block_card,
    create_ticket,
    escalate_to_human,
    find_customer,
    reset as reset_bank,
)
from benchmark import build_system, load_base_system, parse_json, pick_shots
from evaluate import read_jsonl
from postprocess import postprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK_TYPES = {"lost_card", "stolen_card", "unrecognized_transaction"}

SCAN_PROMPT = """
You are a secure banking document reader for a Moroccan bank.
Read the image or PDF document (Moroccan CIN/CNIE, bank card, ATM receipt, bank statement, or transfer receipt)
and return ONE JSON object with ONLY these keys:
{"full_name": null, "cin": null, "card_last4": null, "amount_mad": null, "incident_date": null, "city": null}

Strict security & extraction rules:
- NEVER output the full 16-digit card number, CVV, or expiration date. Only output the LAST 4 digits in "card_last4".
- cin: uppercase letters + digits, no spaces (e.g. "BK123456").
- Copy full_name as written on the document.
- incident_date: YYYY-MM-DD ONLY if it is a transaction/receipt date (IGNORE CIN birth date or expiry date!).
- If a field is not clearly visible, set it to null. Never guess.
"""

FIELD_LABELS = {
    "full_name": "Nom complet",
    "cin": "CIN",
    "phone": "Téléphone",
    "incident_type": "Type d'incident",
    "incident_date": "Date incident",
    "amount_mad": "Montant (MAD)",
    "card_last4": "4 derniers chiffres carte",
    "city": "Ville",
}


# ------------------------------------------------------------------ cache & helpers
@st.cache_resource
def get_prompt_assets(shots: int = 6):
    base = load_base_system()
    shots_txt = pick_shots(read_jsonl(os.path.join(HERE, "train.jsonl")), shots) if shots else ""
    return base, shots_txt


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
]


def call_with_fallback(client: genai.Client, preferred_models: list[str], contents, config):
    last_err = None
    for m in preferred_models:
        try:
            r = client.models.generate_content(model=m, contents=contents, config=config)
            if r.text and r.text.strip():
                return r.text, m
        except Exception as e:
            last_err = e
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "404" in str(e):
                continue
            raise
    raise RuntimeError(f"Tous les modèles ont atteint leur quota (429). Utilise une clé de secours dans la barre latérale. Détail: {last_err}")


def transcribe_audio(client: genai.Client, audio_bytes: bytes, mime_type: str) -> str:
    prompt = (
        "Transcris fidèlement ce message vocal d'un client d'une banque marocaine "
        "(Darija arabe, arabizi, français ou mix). Ne traduis pas, renvoie uniquement la transcription exacte."
    )
    text, _ = call_with_fallback(
        client,
        ["gemini-3.5-transcribe"] + FALLBACK_MODELS,
        [types.Part.from_bytes(data=audio_bytes, mime_type=mime_type), prompt],
        types.GenerateContentConfig(temperature=0),
    )
    return text.strip()


def scan_document(client: genai.Client, img_bytes: bytes, mime_type: str, today: str) -> dict:
    text, _ = call_with_fallback(
        client,
        FALLBACK_MODELS,
        [types.Part.from_bytes(data=img_bytes, mime_type=mime_type), SCAN_PROMPT],
        types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    parsed = parse_json(text) or {}
    allowed_keys = ("full_name", "cin", "card_last4", "amount_mad", "incident_date", "city")
    cleaned = {}
    for k in allowed_keys:
        v = parsed.get(k)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")):
            continue
        cleaned[k] = str(v).strip() if k == "full_name" else normalize_field(k, v)
    errs = validate_fields(cleaned, today)
    for bad in errs:
        cleaned.pop(bad, None)
    return cleaned


def identity_matches(cust: dict, fields: dict) -> tuple[bool, str | None]:
    name_ok = bool(fields["full_name"]) and (
        normalize_field("full_name", fields["full_name"]) == normalize_field("full_name", cust["full_name"])
    )
    phone_ok = bool(fields["phone"]) and (
        normalize_field("phone", fields["phone"]) == normalize_field("phone", cust["phone"])
    )
    if not (name_ok or phone_ok):
        return False, "le nom ou le téléphone ne correspond pas au CIN"
    if fields["card_last4"]:
        card_ok = any(c["last4"] == fields["card_last4"] for c in cust["cards"])
        if not card_ok:
            return False, f"la carte ****{fields['card_last4']} n'appartient pas à ce client"
    return True, None


def init_state():
    defaults = {
        "messages": [],
        "user_turns": [],
        "state": {"status": "needs_clarification", "fields": {f: None for f in FIELDS}, "missing": list(FIELDS)},
        "verified": False,
        "verify_attempts": 0,
        "blocked": False,
        "ticket_id": None,
        "escalated": False,
        "escalation_id": None,
        "cust": None,
        "last_audio_hash": None,
        "last_scan_hash": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_conversation():
    for k in ("messages", "user_turns", "state", "verified", "verify_attempts", "blocked",
              "ticket_id", "escalated", "escalation_id", "cust", "last_audio_hash", "last_scan_hash"):
        if k in st.session_state:
            del st.session_state[k]
    reset_bank()
    init_state()


def apply_bank_rules(res: dict, today: str, use_tools: bool) -> list[str]:
    """Applique les regles bancaires deterministes (Niveau 3) et retourne des notes pour la reponse."""
    notes = []
    if not use_tools or res["status"] == "out_of_scope" or st.session_state.escalated:
        return notes

    fields = res["fields"]
    cin = fields["cin"]

    # 1) Vérification identité
    if cin and not st.session_state.verified:
        if fields["full_name"] or fields["phone"] or st.session_state.cust is None:
            cust = find_customer(cin)
            if not cust.get("found"):
                st.session_state.verify_attempts += 1
                if st.session_state.verify_attempts >= 2:
                    esc = escalate_to_human("CIN not found after retry", cin)
                    st.session_state.escalated = True
                    st.session_state.escalation_id = esc["escalation_id"]
                    notes.append(f"⚠️ CIN introuvable après vérification — dossier transféré à un conseiller ({esc['escalation_id']}).")
                else:
                    notes.append("⚠️ Ce numéro de CIN est introuvable dans nos dossiers. Pouvez-vous le vérifier ?")
            elif fields["full_name"] or fields["phone"]:
                ok, reason = identity_matches(cust, fields)
                if ok:
                    st.session_state.verified = True
                    st.session_state.cust = cust
                else:
                    st.session_state.verify_attempts += 1
                    if st.session_state.verify_attempts >= 2:
                        esc = escalate_to_human(f"identity mismatch: {reason}", cin)
                        st.session_state.escalated = True
                        st.session_state.escalation_id = esc["escalation_id"]
                        notes.append(f"⚠️ Vérification impossible ({reason}) — un conseiller va vous rappeler ({esc['escalation_id']}).")
                    else:
                        notes.append(f"⚠️ Vérification échouée ({reason}). Pouvez-vous vérifier vos informations ?")

    # 2) Blocage immédiat dès identité + carte vérifiées (même si d'autres champs manquent)
    if (st.session_state.verified and not st.session_state.blocked
            and fields["incident_type"] in BLOCK_TYPES and fields["card_last4"]):
        blk = block_card(cin, fields["card_last4"])
        if blk.get("ok"):
            st.session_state.blocked = True
            notes.append(f"🔒 Votre carte ****{fields['card_last4']} a été bloquée immédiatement.")

    # 3) Création ticket une fois complet et vérifié (+ escalade si > 10 000 DH)
    if st.session_state.verified and res["status"] == "complete" and not st.session_state.ticket_id:
        tkt = create_ticket(fields, today=today)
        if tkt.get("ok"):
            st.session_state.ticket_id = tkt["ticket_id"]
            notes.append(f"✅ Ticket créé : **{tkt['ticket_id']}**.")
            if fields["amount_mad"] and fields["amount_mad"] > ESCALATION_THRESHOLD_MAD:
                esc = escalate_to_human(f"amount {fields['amount_mad']} > {ESCALATION_THRESHOLD_MAD}", cin)
                st.session_state.escalated = True
                st.session_state.escalation_id = esc["escalation_id"]
                notes.append(f"📞 Montant > 10 000 DH : un conseiller humain vous rappellera ({esc['escalation_id']}).")

    return notes


def process_turn(client: genai.Client, model: str, today: str, use_tools: bool, user_text: str, source_tag: str = ""):
    label = f"{source_tag} {user_text}".strip() if source_tag else user_text
    st.session_state.messages.append({"role": "user", "content": label})
    st.session_state.user_turns.append(user_text)

    base, shots_txt = get_prompt_assets(shots=6)
    sys_p = build_system(base, shots_txt, today)
    raw_text = "\n".join(st.session_state.user_turns)
    prompt = f"<customer_message>\n{raw_text}\n</customer_message>"

    models_order = [model] + [m for m in FALLBACK_MODELS if m != model]
    raw_reply, _ = call_with_fallback(
        client,
        models_order,
        prompt,
        types.GenerateContentConfig(
            system_instruction=sys_p,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    res = postprocess(parse_json(raw_reply), today, raw_text)
    st.session_state.state = res

    notes = apply_bank_rules(res, today, use_tools)
    reply = res.get("reply") or ""
    if notes:
        reply = (reply + "\n\n" + "\n".join(notes)).strip()
    if not reply:
        reply = "Pouvez-vous préciser les informations manquantes ?"

    st.session_state.messages.append({"role": "assistant", "content": reply})


def read_actions_log() -> list[dict]:
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ UI Streamlit
st.set_page_config(page_title="Agent Bancaire Darija — Hackathon Artefact", page_icon="🏦", layout="wide")
init_state()

st.title("🏦 Agent Bancaire Darija — Texte, Voix & Scan")
st.caption("Extraction structurée (Darija arabe / Arabizi / Français) • Vérification & Actions sécurisées")

with st.sidebar:
    st.header("⚙️ Configuration")
    _env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if _env_key in ("TA_CLE_ICI", "COLLE_TA_CLE_ICI", "TA_CLE"):
        _env_key = ""
    api_key = st.text_input(
        "Clé API Gemini (ou GEMINI_API_KEY)",
        value=_env_key,
        type="password",
        help="Colle ta vraie clé (ex: AQ.... ou AIza....). Permet de changer de clé en 2 secondes pendant la démo.",
    ).strip()
    model = st.selectbox("Modèle extraction", ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"], index=0)
    today = st.date_input("Date de référence (today)", value=dt.date.today()).isoformat()
    use_tools = st.toggle("Activer outils banque (Niveau 3)", value=True)

    st.divider()
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Nouveau chat", use_container_width=True):
            reset_conversation()
            st.rerun()
    with col_r2:
        if st.button("🧹 Vider logs", use_container_width=True, help="Efface actions_log.jsonl avant la démo jury"):
            if os.path.exists(LOG_PATH):
                os.remove(LOG_PATH)
            st.toast("actions_log.jsonl vidé !")
            st.rerun()

    st.divider()
    st.markdown("**🧪 Client test (`bank_customers.json`)**")
    st.code("CIN: L22700\nNom: Hicham Skalli\nTél: 0668772018\nCarte: 3686", language=None)

if not api_key:
    st.warning("Renseigne ta `GEMINI_API_KEY` dans la barre latérale (ou via `export GEMINI_API_KEY=...`) pour démarrer.")
    st.stop()

client = get_client(api_key)

left, right = st.columns([3, 2], gap="large")

# ---- COLONNE GAUCHE : Chat + Voix + Scan ----
with left:
    st.subheader("💬 Conversation client")

    # Zone Voix + Scan en haut (compacte)
    c_voice, c_scan = st.columns(2)
    with c_voice:
        with st.expander("🎙️ Message vocal (Darija / FR)", expanded=False):
            audio_data = None
            audio_mime = "audio/wav"
            if hasattr(st, "audio_input"):
                rec = st.audio_input("Enregistrer au micro")
                if rec is not None:
                    audio_data = rec.getvalue()
                    audio_mime = rec.type or "audio/wav"
            up_audio = st.file_uploader("Ou importer un audio", type=["wav", "mp3", "ogg", "m4a"], key="up_audio")
            if up_audio is not None:
                audio_data = up_audio.getvalue()
                audio_mime = up_audio.type or "audio/wav"

            if audio_data is not None and st.button("📝 Transcrire et envoyer", use_container_width=True):
                with st.spinner("Transcription Darija en cours (`gemini-3.5-transcribe`)..."):
                    try:
                        transcript = transcribe_audio(client, audio_data, audio_mime)
                        process_turn(client, model, today, use_tools, transcript, source_tag="🎙️")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Erreur audio : {e}")

    with c_scan:
        with st.expander("📷 Scanner document (CIN / Carte / Reçu / PDF)", expanded=False):
            up_doc = st.file_uploader("Photo ou PDF (CIN, carte, reçu GAB, relevé)", type=["jpg", "jpeg", "png", "pdf"], key="up_doc")
            if up_doc is not None:
                is_pdf = up_doc.name.lower().endswith(".pdf") or up_doc.type == "application/pdf"
                if is_pdf:
                    st.info(f"📄 PDF chargé : **{up_doc.name}**")
                else:
                    st.image(up_doc, width=220)
                if st.button("🔍 Extraire les infos (sécurisé)", use_container_width=True):
                    with st.spinner("Lecture sécurisée du document (`gemini-3.5-flash`)..."):
                        try:
                            mime = "application/pdf" if is_pdf else (up_doc.type or "image/jpeg")
                            scanned = scan_document(client, up_doc.getvalue(), mime, today)
                            if scanned:
                                summary_parts = [f"{FIELD_LABELS.get(k, k)}: {v}" for k, v in scanned.items()]
                                scan_msg = "Document scanné — " + ", ".join(summary_parts)
                                process_turn(client, model, today, use_tools, scan_msg, source_tag="📄" if is_pdf else "📷")
                                st.rerun()
                            else:
                                st.warning("Aucun champ bancaire lisible détecté sur ce document.")
                        except Exception as e:
                            st.error(f"Erreur scan : {e}")

    # Historique des messages
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Saisie texte
    if user_msg := st.chat_input("Écris en Darija (arabe/arabizi) ou en français..."):
        with st.spinner("Analyse en cours..."):
            try:
                process_turn(client, model, today, use_tools, user_msg)
                st.rerun()
            except Exception as e:
                st.error(f"Erreur API : {e}")

# ---- COLONNE DROITE : État structuré + Journal actions_log.jsonl ----
with right:
    st.subheader("📋 État de la déclaration")
    st_obj = st.session_state.state
    status = st_obj["status"]

    b1, b2, b3 = st.columns(3)
    b1.metric("Statut", status)
    b2.metric("Identité", "✅ Vérifiée" if st.session_state.verified else "⏳ En attente")
    b3.metric("Carte", "🔒 Bloquée" if st.session_state.blocked else "—")

    if st.session_state.ticket_id:
        st.success(f"Ticket ouvert : **{st.session_state.ticket_id}**")
    if st.session_state.escalated:
        st.warning(f"Escaladé à un conseiller humain : **{st.session_state.escalation_id}**")

    md_lines = ["| Champ | Valeur | État |", "|---|---|---|"]
    for f in FIELDS:
        val = st_obj["fields"].get(f)
        state_icon = "✅" if val is not None else ("❗ Manquant" if f in st_obj["missing"] else "—")
        val_str = "—" if val is None else str(val).replace("|", "\\|")
        md_lines.append(f"| **{FIELD_LABELS[f]}** | `{val_str}` | {state_icon} |")
    st.markdown("\n".join(md_lines))

    st.subheader("🧾 Journal `actions_log.jsonl` (Jury)")
    logs = read_actions_log()
    if logs:
        for entry in reversed(logs[-10:]):
            st.code(f"[{entry['time']}] {entry['tool']}({json.dumps(entry['args'], ensure_ascii=False)})\n  -> {json.dumps(entry['result'], ensure_ascii=False)}", language="json")
    else:
        st.info("Aucune action bancaire enregistrée pour le moment.")
