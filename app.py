#!/usr/bin/env python3
"""Interface Client — Agent Bancaire Darija (Artefact).

Lancement :
  python -m streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import os

import streamlit as st
from google import genai
from google.genai import types

from banking_schema import FIELDS, normalize_field, validate_fields
from bank_tools import (
    ESCALATION_THRESHOLD_MAD,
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
    "card_last4": "Carte",
    "city": "Ville",
}


# ------------------------------------------------------------------ config & API
def load_api_key() -> str:
    """Charge GEMINI_API_KEY depuis .env (local, ignore par Git) ou l'environnement."""
    env_path = os.path.join(HERE, ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return os.environ.get("GEMINI_API_KEY", "").strip()


@st.cache_resource
def get_prompt_assets(shots: int = 6):
    base = load_base_system()
    shots_txt = pick_shots(read_jsonl(os.path.join(HERE, "train.jsonl")), shots) if shots else ""
    return base, shots_txt


@st.cache_resource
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
    raise RuntimeError(f"Service momentanément saturé, merci de réessayer. ({last_err})")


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
        "verified": False,
        "verify_attempts": 0,
        "blocked": False,
        "ticket_id": None,
        "escalated": False,
        "cust": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_conversation():
    st.session_state.final_ticket_json = None
    for k in ("messages", "user_turns", "verified", "verify_attempts", "blocked", "ticket_id", "escalated", "cust"):
        st.session_state.pop(k, None)
    reset_bank()
    init_state()


def apply_bank_rules(res: dict, today: str) -> list[str]:
    notes = []
    if res["status"] == "out_of_scope" or st.session_state.escalated:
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
                    notes.append(f"Un conseiller va vous rappeler ({esc['escalation_id']}).")
                else:
                    notes.append("Ce numéro de CIN n'a pas été trouvé. Pouvez-vous le vérifier ?")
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
                        notes.append(f"Un conseiller va vous rappeler ({esc['escalation_id']}).")
                    else:
                        notes.append(f"Vérification impossible ({reason}). Merci de revérifier vos informations.")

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
                notes.append(f"📞 Un conseiller humain vous rappellera ({esc['escalation_id']}).")

    return notes


def process_turn(client: genai.Client, today: str, user_text: str, source_tag: str = ""):
    label = f"{source_tag} {user_text}".strip() if source_tag else user_text
    st.session_state.messages.append({"role": "user", "content": label})
    st.session_state.user_turns.append(user_text)

    base, shots_txt = get_prompt_assets(shots=6)
    sys_p = build_system(base, shots_txt, today)
    raw_text = "\n".join(st.session_state.user_turns)
    prompt = f"<customer_message>\n{raw_text}\n</customer_message>"

    raw_reply, _ = call_with_fallback(
        client,
        FALLBACK_MODELS,
        prompt,
        types.GenerateContentConfig(
            system_instruction=sys_p,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    res = postprocess(parse_json(raw_reply), today, raw_text)
    notes = apply_bank_rules(res, today)

    reply = res.get("reply") or ""
    if notes:
        reply = (reply + "\n\n" + "\n".join(notes)).strip()
    if not reply:
        reply = "Pouvez-vous préciser les informations manquantes ?"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    if st.session_state.ticket_id and not st.session_state.get("final_ticket_json"):
        st.session_state.final_ticket_json = {
            "ticket_id": st.session_state.ticket_id,
            "status": res["status"],
            "fields": res["fields"],
            "missing": res["missing"],
            "reply": reply,
            "actions": {
                "customer_verified": st.session_state.verified,
                "card_blocked": st.session_state.blocked,
                "escalated_to_human": st.session_state.escalated,
            },
        }


# ------------------------------------------------------------------ UI Client Pro (Artefact)
st.set_page_config(page_title="artefact. | Assistant Bancaire", page_icon="🏦", layout="centered")
init_state()

st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { display: none; }
      section[data-testid="stSidebar"] { display: none; }
      #MainMenu, footer { display: none; }

      .stApp { background: #F4F6FB; }
      .block-container {
        padding-top: 1.5rem; padding-bottom: 1.5rem; max-width: 900px;
      }

      /* En-tete Artefact */
      .artefact-bar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 1.05rem 1.6rem; border-radius: 16px;
        background: linear-gradient(135deg, #0D1634 0%, #162452 100%);
        color: #FFFFFF; margin-bottom: 1rem;
        border-bottom: 4px solid #FF0066;
        box-shadow: 0 10px 28px rgba(13, 22, 52, 0.16);
      }
      .artefact-brand { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; text-transform: lowercase; }
      .artefact-dot { color: #FF0066; }
      .artefact-sep { color: #569FF7; margin: 0 0.75rem; font-weight: 300; }
      .artefact-title { font-size: 1.02rem; font-weight: 500; color: #F1F5F9; }

      /* Carte chat blanche elevee */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        box-shadow: 0 6px 22px rgba(13, 22, 52, 0.06) !important;
      }

      /* Etat d'accueil professionnel */
      .hero-box { text-align: center; padding: 2.3rem 1.5rem 1.2rem 1.5rem; }
      .hero-badge {
        display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
        color: #FF0066; background: #FFF0F6; padding: 0.28rem 0.85rem;
        border-radius: 999px; margin-bottom: 0.85rem; text-transform: uppercase;
      }
      .hero-title { font-size: 1.6rem; font-weight: 800; color: #0D1634; margin: 0 0 0.5rem 0; }
      .hero-sub { font-size: 0.96rem; color: #475569; max-width: 560px; margin: 0 auto 1.6rem auto; line-height: 1.55; }

      /* 3 cartes informatives non cliquables */
      .info-grid {
        display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem;
        max-width: 720px; margin: 0 auto;
      }
      .info-card {
        background: #F8FAFD; border: 1px solid #E5EBF5; border-top: 3px solid #0D1634;
        border-radius: 12px; padding: 0.95rem 0.85rem; text-align: center;
        user-select: none;
      }
      .info-card.accent-pink { border-top-color: #FF0066; }
      .info-card.accent-blue { border-top-color: #569FF7; }
      .info-icon { font-size: 1.35rem; margin-bottom: 0.35rem; }
      .info-label { font-size: 0.88rem; font-weight: 700; color: #0D1634; }
      .info-desc { font-size: 0.76rem; color: #64748B; margin-top: 0.2rem; }

      .trust-strip {
        display: flex; justify-content: center; gap: 1.4rem; flex-wrap: wrap;
        margin-top: 1.8rem; padding-top: 1rem; border-top: 1px solid #F1F5F9;
        font-size: 0.8rem; color: #64748B; font-weight: 500;
      }

      /* Boutons propres */
      .stButton > button, div[data-testid="stPopover"] > button {
        border-radius: 10px !important;
        border: 1px solid #D8E0EE !important;
        background: #FFFFFF !important;
        color: #0D1634 !important;
        font-weight: 600 !important;
        transition: all 0.15s ease !important;
      }
      .stButton > button:hover, div[data-testid="stPopover"] > button:hover {
        border-color: #FF0066 !important;
        color: #FF0066 !important;
        background: #FFF7FA !important;
      }
      .stButton > button[kind="primary"] {
        background: #FF0066 !important; color: #FFFFFF !important; border-color: #FF0066 !important;
      }
      .stButton > button[kind="primary"]:hover {
        background: #D90057 !important; color: #FFFFFF !important;
      }

      /* Bandeau actions client (ticket / blocage) */
      .client-banner {
        display: flex; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.75rem;
      }
      .c-pill {
        font-size: 0.8rem; font-weight: 600; padding: 0.3rem 0.8rem; border-radius: 999px;
      }
      .c-pill-ok { background: #DCFCE7; color: #166534; }
      .c-pill-lock { background: #FFE4EE; color: #FF0066; }
      .c-pill-info { background: #E0F2FE; color: #075985; }
    </style>
    """,
    unsafe_allow_html=True,
)

# En-tête Artefact × Banque + bouton Nouvelle déclaration bien placé à droite
h_left, h_right = st.columns([3.7, 1.8], vertical_alignment="center")
with h_left:
    st.markdown(
        """
        <div class="artefact-bar" style="margin-bottom:0;">
          <div>
            <span class="artefact-brand">artefact<span class="artefact-dot">.</span></span>
            <span class="artefact-sep">|</span>
            <span class="artefact-title">Service Opposition &amp; Réclamations</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_right:
    if st.button("＋ Nouvelle conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

api_key = load_api_key()
if not api_key:
    st.error("Clé API manquante dans `.env` (`GEMINI_API_KEY=...`).")
    st.stop()

client = get_client(api_key)
today = dt.date.today().isoformat()

# Bandeau de statut uniquement si une action bancaire a eu lieu
pills_html = []
if st.session_state.blocked:
    pills_html.append('<span class="c-pill c-pill-lock">🔒 Carte bloquée</span>')
if st.session_state.ticket_id:
    pills_html.append(f'<span class="c-pill c-pill-ok">✅ Ticket {st.session_state.ticket_id}</span>')
if st.session_state.escalated:
    pills_html.append('<span class="c-pill c-pill-info">📞 Rappel conseiller programmé</span>')
if pills_html:
    st.markdown(f'<div class="client-banner">{"".join(pills_html)}</div>', unsafe_allow_html=True)

# Zone de chat principale
chat_box = st.container(height=460, border=True)
with chat_box:
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="hero-box">
              <div class="hero-badge">Espace Client Bancaire · Maroc</div>
              <div class="hero-title">Bonjour · السلام عليكم</div>
              <div class="hero-sub">
                Signalez un incident sur votre <b>carte bancaire</b> ou vos <b>virements</b> en Darija, Arabizi ou Français.
                Opposition immédiate et ouverture de dossier sécurisé.
              </div>
              <div class="info-grid">
                <div class="info-card accent-pink">
                  <div class="info-icon">💳</div>
                  <div class="info-label">Opposition Carte</div>
                  <div class="info-desc">Perte ou vol · Blocage immédiat</div>
                </div>
                <div class="info-card accent-blue">
                  <div class="info-icon">🏧</div>
                  <div class="info-label">Incident Guichet (GAB)</div>
                  <div class="info-desc">Carte retenue au distributeur</div>
                </div>
                <div class="info-card">
                  <div class="info-icon">🏦</div>
                  <div class="info-label">Contestation &amp; Virement</div>
                  <div class="info-desc">Opération non reconnue ou rejetée</div>
                </div>
              </div>
              <div class="trust-strip">
                <span>🔐 Vérification CIN</span>
                <span>🔒 Conformité bancaire</span>
                <span>⚡ Opposition immédiate</span>
                <span>🎙️ Voix &amp; Scan justificatif / PDF</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        if st.session_state.get("final_ticket_json"):
            t_json = st.session_state.final_ticket_json
            with st.expander(f"📄 Détails JSON du ticket {t_json['ticket_id']}", expanded=True):
                st.json(t_json)

# Barre d'actions symétrique 50/50 : Voix + Document/PDF
b_voice, b_scan = st.columns(2, gap="small")

with b_voice:
    with st.popover("🎙️ Message vocal", use_container_width=True):
        audio_data, audio_mime = None, "audio/wav"
        if hasattr(st, "audio_input"):
            rec = st.audio_input("Micro")
            if rec is not None:
                audio_data, audio_mime = rec.getvalue(), (rec.type or "audio/wav")
        up_audio = st.file_uploader("Audio", type=["wav", "mp3", "ogg", "m4a"], key="up_audio", label_visibility="collapsed")
        if up_audio is not None:
            audio_data, audio_mime = up_audio.getvalue(), (up_audio.type or "audio/wav")
        if audio_data is not None and st.button("Envoyer", type="primary", use_container_width=True):
            with st.spinner("Transcription..."):
                try:
                    transcript = transcribe_audio(client, audio_data, audio_mime)
                    process_turn(client, today, transcript, source_tag="🎙️")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

with b_scan:
    with st.popover("📎 Scanner document / PDF", use_container_width=True):
        up_doc = st.file_uploader("Document", type=["jpg", "jpeg", "png", "pdf"], key="up_doc", label_visibility="collapsed")
        if up_doc is not None:
            is_pdf = up_doc.name.lower().endswith(".pdf") or up_doc.type == "application/pdf"
            if is_pdf:
                st.caption(f"📄 {up_doc.name}")
            else:
                st.image(up_doc, width=220)
            if st.button("Envoyer", type="primary", use_container_width=True):
                with st.spinner("Lecture du document..."):
                    try:
                        mime = "application/pdf" if is_pdf else (up_doc.type or "image/jpeg")
                        scanned = scan_document(client, up_doc.getvalue(), mime, today)
                        if scanned:
                            parts = [f"{FIELD_LABELS.get(k, k)}: {v}" for k, v in scanned.items()]
                            process_turn(client, today, "Document scanné — " + ", ".join(parts),
                                         source_tag="📄" if is_pdf else "📷")
                            st.rerun()
                        else:
                            st.warning("Aucune information lisible détectée.")
                    except Exception as e:
                        st.error(str(e))

# Champ de saisie client
if user_msg := st.chat_input("Décrivez votre incident bancaire (Darija, Arabizi ou Français)..."):
    with st.spinner("..."):
        try:
            process_turn(client, today, user_msg)
            st.rerun()
        except Exception as e:
            st.error(str(e))
