#!/usr/bin/env python3
"""Application Streamlit — Agent Bancaire Darija (Niveaux 1, 2, 3 + Voice + Scan Photo/PDF).

Lancement :
  python -m streamlit run app.py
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

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
]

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
    "incident_type": "Incident",
    "incident_date": "Date",
    "amount_mad": "Montant (MAD)",
    "card_last4": "Carte (4 chiffres)",
    "city": "Ville",
}

INCIDENT_LABELS = {
    "lost_card": "Carte perdue",
    "stolen_card": "Carte volée",
    "card_swallowed_atm": "Carte avalée (GAB)",
    "unrecognized_transaction": "Transaction non reconnue",
    "failed_transfer": "Virement échoué",
}


# ------------------------------------------------------------------ cache & API
@st.cache_resource
def get_prompt_assets(shots: int = 6):
    base = load_base_system()
    shots_txt = pick_shots(read_jsonl(os.path.join(HERE, "train.jsonl")), shots) if shots else ""
    return base, shots_txt


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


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
    raise RuntimeError(
        f"Quota atteint (429) sur tous les modèles. Colle une clé de secours dans la barre latérale. ({last_err})"
    )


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


def scan_document(client: genai.Client, doc_bytes: bytes, mime_type: str, today: str) -> dict:
    text, _ = call_with_fallback(
        client,
        FALLBACK_MODELS,
        [types.Part.from_bytes(data=doc_bytes, mime_type=mime_type), SCAN_PROMPT],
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
    for bad in validate_fields(cleaned, today):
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
        return False, "nom/téléphone différent du dossier"
    if fields["card_last4"]:
        if not any(c["last4"] == fields["card_last4"] for c in cust["cards"]):
            return False, f"carte ****{fields['card_last4']} absente du dossier"
    return True, None


# ------------------------------------------------------------------ state & rules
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
        "active_model": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_conversation():
    for k in ("messages", "user_turns", "state", "verified", "verify_attempts",
              "blocked", "ticket_id", "escalated", "escalation_id", "cust", "active_model"):
        st.session_state.pop(k, None)
    reset_bank()
    init_state()


def apply_bank_rules(res: dict, today: str, use_tools: bool) -> list[str]:
    notes = []
    if not use_tools or res["status"] == "out_of_scope" or st.session_state.escalated:
        return notes

    fields = res["fields"]
    cin = fields["cin"]

    if cin and not st.session_state.verified:
        if fields["full_name"] or fields["phone"] or st.session_state.cust is None:
            cust = find_customer(cin)
            if not cust.get("found"):
                st.session_state.verify_attempts += 1
                if st.session_state.verify_attempts >= 2:
                    esc = escalate_to_human("CIN not found after retry", cin)
                    st.session_state.escalated = True
                    st.session_state.escalation_id = esc["escalation_id"]
                    notes.append(f"⚠️ CIN introuvable — transfert à un conseiller (**{esc['escalation_id']}**).")
                else:
                    notes.append("⚠️ CIN introuvable. Pouvez-vous vérifier votre numéro de CIN ?")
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
                        notes.append(f"⚠️ Vérification impossible ({reason}) — un conseiller vous rappellera (**{esc['escalation_id']}**).")
                    else:
                        notes.append(f"⚠️ Vérification échouée ({reason}). Merci de revérifier vos informations.")

    if (st.session_state.verified and not st.session_state.blocked
            and fields["incident_type"] in BLOCK_TYPES and fields["card_last4"]):
        blk = block_card(cin, fields["card_last4"])
        if blk.get("ok"):
            st.session_state.blocked = True
            notes.append(f"🔒 Carte `**** {fields['card_last4']}` bloquée immédiatement.")

    if st.session_state.verified and res["status"] == "complete" and not st.session_state.ticket_id:
        tkt = create_ticket(fields, today=today)
        if tkt.get("ok"):
            st.session_state.ticket_id = tkt["ticket_id"]
            notes.append(f"✅ Déclaration enregistrée — Ticket **{tkt['ticket_id']}**.")
            if fields["amount_mad"] and fields["amount_mad"] > ESCALATION_THRESHOLD_MAD:
                esc = escalate_to_human(f"amount {fields['amount_mad']} > {ESCALATION_THRESHOLD_MAD}", cin)
                st.session_state.escalated = True
                st.session_state.escalation_id = esc["escalation_id"]
                notes.append(f"📞 Montant > 10 000 DH — un conseiller vous rappellera (**{esc['escalation_id']}**).")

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
    raw_reply, used_model = call_with_fallback(
        client,
        models_order,
        prompt,
        types.GenerateContentConfig(
            system_instruction=sys_p,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    st.session_state.active_model = used_model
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


# ------------------------------------------------------------------ UI
st.set_page_config(page_title="Agent Bancaire Darija", page_icon="🏦", layout="wide", initial_sidebar_state="collapsed")
init_state()

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 1rem; max-width: 1280px; }
      .header-bar { display:flex; align-items:center; justify-content:space-between;
                    padding: 0.85rem 1.2rem; border-radius: 12px;
                    background: linear-gradient(90deg, #0F2A4A 0%, #0F4C81 100%);
                    color: #FFFFFF; margin-bottom: 1rem; }
      .header-title { font-size: 1.25rem; font-weight: 700; margin: 0; }
      .header-sub { font-size: 0.85rem; opacity: 0.88; margin: 0.15rem 0 0 0; }
      .pill { display:inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
              font-size: 0.78rem; font-weight: 600; }
      .pill-ok { background:#DCFCE7; color:#166534; }
      .pill-warn { background:#FEF3C7; color:#92400E; }
      .pill-err { background:#FEE2E2; color:#991B1B; }
      .pill-info { background:#E0F2FE; color:#075985; }
      div[data-testid="stMetricValue"] { font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- Sidebar (propre et minimaliste) ----
with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    _env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if _env_key in ("TA_CLE_ICI", "COLLE_TA_CLE_ICI", "TA_CLE"):
        _env_key = ""
    api_key = st.text_input(
        "Clé API Gemini",
        value=_env_key,
        type="password",
        placeholder="AQ.... ou AIza....",
    ).strip()

    model = st.selectbox("Modèle prioritaire", FALLBACK_MODELS, index=0)
    today = st.date_input("Date de référence", value=dt.date.today()).isoformat()
    use_tools = st.toggle("Actions banque (Niveau 3)", value=True)

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("🔄 Nouveau", use_container_width=True):
        reset_conversation()
        st.rerun()
    if c2.button("🧹 Vider logs", use_container_width=True):
        if os.path.exists(LOG_PATH):
            os.remove(LOG_PATH)
        st.toast("actions_log.jsonl vidé")
        st.rerun()

    st.divider()
    st.caption("Client test (`bank_customers.json`)")
    st.code("CIN: L22700\nHicham Skalli\n0668772018 • ****3686", language=None)

# ---- En-tête compact ----
model_badge = st.session_state.active_model or model
st.markdown(
    f"""
    <div class="header-bar">
      <div>
        <div class="header-title">🏦 Agent Bancaire Darija</div>
        <div class="header-sub">Déclaration d'incidents • Darija / Arabizi / Français • Texte, Voix & Scan sécurisé</div>
      </div>
      <div style="text-align:right; font-size:0.8rem; opacity:0.9;">
        Modèle : <b>{model_badge}</b><br/>Date : {today}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_key:
    st.info("Ouvre la barre latérale (icone `>` en haut à gauche) et colle ta **Clé API Gemini** pour démarrer.")
    st.stop()

client = get_client(api_key)

left, right = st.columns([1.25, 1], gap="large")

# ========================================================== COLONNE GAUCHE : CHAT
with left:
    chat_box = st.container(height=430, border=True)
    with chat_box:
        if not st.session_state.messages:
            st.markdown(
                "#### 👋 Bonjour / السلام عليكم\n"
                "Décris ton incident bancaire par **texte**, **message vocal** ou **scan de document** "
                "(CIN, carte, reçu GAB ou PDF).\n\n"
                "*Exemple :* `salam tsr9at liya la carte lbare7 f casa, cin L22700, smiti Hicham Skalli`"
            )
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    # Barre d'outils compacte : Voix + Scan + Reset
    b_voice, b_scan, b_reset = st.columns([1, 1, 0.6])

    with b_voice:
        with st.popover("🎙️ Message vocal", use_container_width=True):
            audio_data, audio_mime = None, "audio/wav"
            if hasattr(st, "audio_input"):
                rec = st.audio_input("Enregistrer au micro")
                if rec is not None:
                    audio_data, audio_mime = rec.getvalue(), (rec.type or "audio/wav")
            up_audio = st.file_uploader("Ou importer un fichier audio", type=["wav", "mp3", "ogg", "m4a"], key="up_audio")
            if up_audio is not None:
                audio_data, audio_mime = up_audio.getvalue(), (up_audio.type or "audio/wav")
            if audio_data is not None and st.button("Envoyer la transcription", type="primary", use_container_width=True):
                with st.spinner("Transcription Darija..."):
                    try:
                        transcript = transcribe_audio(client, audio_data, audio_mime)
                        process_turn(client, model, today, use_tools, transcript, source_tag="🎙️")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

    with b_scan:
        with st.popover("📎 Scanner (Photo / PDF)", use_container_width=True):
            up_doc = st.file_uploader("CIN, carte, reçu GAB ou PDF", type=["jpg", "jpeg", "png", "pdf"], key="up_doc")
            if up_doc is not None:
                is_pdf = up_doc.name.lower().endswith(".pdf") or up_doc.type == "application/pdf"
                if is_pdf:
                    st.caption(f"📄 PDF : **{up_doc.name}**")
                else:
                    st.image(up_doc, width=220)
                if st.button("Extraire les infos", type="primary", use_container_width=True):
                    with st.spinner("Lecture sécurisée du document..."):
                        try:
                            mime = "application/pdf" if is_pdf else (up_doc.type or "image/jpeg")
                            scanned = scan_document(client, up_doc.getvalue(), mime, today)
                            if scanned:
                                parts = [f"{FIELD_LABELS.get(k, k)}: {v}" for k, v in scanned.items()]
                                process_turn(client, model, today, use_tools, "Document scanné — " + ", ".join(parts),
                                             source_tag="📄" if is_pdf else "📷")
                                st.rerun()
                            else:
                                st.warning("Aucun champ bancaire lisible détecté.")
                        except Exception as e:
                            st.error(str(e))

    with b_reset:
        if st.button("🔄 Reset", use_container_width=True):
            reset_conversation()
            st.rerun()

    if user_msg := st.chat_input("Écris en Darija (arabe / arabizi) ou en français..."):
        with st.spinner("Analyse en cours..."):
            try:
                process_turn(client, model, today, use_tools, user_msg)
                st.rerun()
            except Exception as e:
                st.error(str(e))

# ========================================================== COLONNE DROITE : DOSSIER
with right:
    st_obj = st.session_state.state
    fields = st_obj["fields"]
    missing = st_obj["missing"]
    status = st_obj["status"]

    with st.container(border=True):
        # Statut + Progression
        if status == "complete":
            pill = '<span class="pill pill-ok">✅ Complet</span>'
        elif status == "out_of_scope":
            pill = '<span class="pill pill-err">⛔ Hors sujet</span>'
        else:
            pill = f'<span class="pill pill-warn">⏳ {len(missing)} manquant(s)</span>'

        id_pill = '<span class="pill pill-ok">Identité vérifiée</span>' if st.session_state.verified else '<span class="pill pill-info">Identité en attente</span>'
        blk_pill = ' <span class="pill pill-err">🔒 Carte bloquée</span>' if st.session_state.blocked else ""

        st.markdown(f"{pill} &nbsp; {id_pill}{blk_pill}", unsafe_allow_html=True)

        if status != "out_of_scope":
            req_total = max(1, len([f for f in FIELDS if fields.get(f) is not None or f in missing]))
            filled_req = len([f for f in FIELDS if fields.get(f) is not None and f not in missing])
            st.progress(min(1.0, filled_req / req_total))

        if st.session_state.ticket_id:
            st.success(f"Ticket ouvert : **{st.session_state.ticket_id}**")
        if st.session_state.escalated:
            st.warning(f"Conseiller humain notifié : **{st.session_state.escalation_id}**")

        # Tableau précis des 8 champs (sans pandas)
        md_lines = ["| Champ | Valeur | État |", "|---|---|---|"]
        for f in FIELDS:
            val = fields.get(f)
            if f == "incident_type" and val in INCIDENT_LABELS:
                display = f"{INCIDENT_LABELS[val]} (`{val}`)"
            elif f == "amount_mad" and val is not None:
                display = f"**{val:g} DH**"
            elif f == "card_last4" and val is not None:
                display = f"`**** {val}`"
            elif val is not None:
                display = f"`{str(val).replace('|', '/')}`"
            else:
                display = "—"
            icon = "✅" if val is not None else ("❗" if f in missing else "·")
            md_lines.append(f"| **{FIELD_LABELS[f]}** | {display} | {icon} |")
        st.markdown("\n".join(md_lines))

    # Onglets Journal / JSON
    tab_log, tab_json = st.tabs(["🧾 Actions banque", "🔍 JSON extrait"])
    with tab_log:
        logs = read_actions_log()
        if logs:
            for entry in reversed(logs[-6:]):
                ok = entry["result"].get("ok", entry["result"].get("found", True))
                badge = "🟢" if ok else "🔴"
                st.markdown(f"{badge} **`{entry['tool']}`** · `{entry['time']}`")
                st.caption(f"Entrée : `{json.dumps(entry['args'], ensure_ascii=False)}` → Résultat : `{json.dumps(entry['result'], ensure_ascii=False)}`")
        else:
            st.caption("Aucune action enregistrée dans `actions_log.jsonl`.")

    with tab_json:
        st.json({"status": status, "fields": fields, "missing": missing})
