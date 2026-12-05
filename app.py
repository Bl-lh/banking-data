#!/usr/bin/env python3
"""Interface Client Streamlit — Agent Bancaire Darija (Artefact).

Contient uniquement la couche UI ; la logique Gemini est dans gemini_service.py
et les regles bancaires Niveau 2/3 sont dans banking_workflow.py.

Lancement :
  python -m streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import streamlit as st

from bank_tools import reset as reset_bank
from core.banking_workflow import BankSession, FIELD_LABELS, apply_bank_rules, build_final_reply
from core.gemini_service import (
    extract_incident,
    load_api_key,
    load_prompt_assets,
    make_gemini_client,
    scan_document,
    transcribe_audio,
)


@st.cache_resource
def get_cached_prompt_assets():
    return load_prompt_assets(shots=6)


@st.cache_resource
def get_cached_client(api_key: str):
    return make_gemini_client(api_key)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session" not in st.session_state:
        st.session_state.session = BankSession()


def reset_conversation():
    st.session_state.messages = []
    st.session_state.session = BankSession()
    reset_bank()


def process_turn(client, today: str, user_text: str, source_tag: str = ""):
    sess: BankSession = st.session_state.session
    label = f"{source_tag} {user_text}".strip() if source_tag else user_text
    st.session_state.messages.append({"role": "user", "content": label})
    sess.turns.append(user_text)

    base, shots_txt = get_cached_prompt_assets()
    res = extract_incident(client, sess.turns, today, base, shots_txt)
    notes, _ = apply_bank_rules(sess, res, today, use_tools=True)
    reply = build_final_reply(sess, res, notes)
    st.session_state.messages.append({"role": "assistant", "content": reply})


# ------------------------------------------------------------------ UI Client Artefact
st.set_page_config(page_title="artefact. | Assistant Bancaire", page_icon="🏦", layout="centered")
init_state()

st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { display: none; }
      section[data-testid="stSidebar"] { display: none; }
      #MainMenu, footer { display: none; }

      .stApp { background: #F4F6FB; }
      .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; max-width: 900px; }

      .artefact-bar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 1.05rem 1.6rem; border-radius: 16px;
        background: linear-gradient(135deg, #0D1634 0%, #162452 100%);
        color: #FFFFFF; border-bottom: 4px solid #FF0066;
        box-shadow: 0 10px 28px rgba(13, 22, 52, 0.16);
      }
      .artefact-brand { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; text-transform: lowercase; }
      .artefact-dot { color: #FF0066; }
      .artefact-sep { color: #569FF7; margin: 0 0.75rem; font-weight: 300; }
      .artefact-title { font-size: 1.02rem; font-weight: 500; color: #F1F5F9; }

      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF !important; border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important; box-shadow: 0 6px 22px rgba(13, 22, 52, 0.06) !important;
      }

      .hero-box { text-align: center; padding: 2.3rem 1.5rem 1.2rem 1.5rem; }
      .hero-badge {
        display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
        color: #FF0066; background: #FFF0F6; padding: 0.28rem 0.85rem;
        border-radius: 999px; margin-bottom: 0.85rem; text-transform: uppercase;
      }
      .hero-title { font-size: 1.6rem; font-weight: 800; color: #0D1634; margin: 0 0 0.5rem 0; }
      .hero-sub { font-size: 0.96rem; color: #475569; max-width: 560px; margin: 0 auto 1.6rem auto; line-height: 1.55; }

      .info-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; max-width: 720px; margin: 0 auto; }
      .info-card {
        background: #F8FAFD; border: 1px solid #E5EBF5; border-top: 3px solid #0D1634;
        border-radius: 12px; padding: 0.95rem 0.85rem; text-align: center; user-select: none;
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

      .stButton > button, div[data-testid="stPopover"] > button {
        border-radius: 10px !important; border: 1px solid #D8E0EE !important;
        background: #FFFFFF !important; color: #0D1634 !important;
        font-weight: 600 !important; transition: all 0.15s ease !important;
      }
      .stButton > button:hover, div[data-testid="stPopover"] > button:hover {
        border-color: #FF0066 !important; color: #FF0066 !important; background: #FFF7FA !important;
      }
      .stButton > button[kind="primary"] {
        background: #FF0066 !important; color: #FFFFFF !important; border-color: #FF0066 !important;
      }
      .stButton > button[kind="primary"]:hover { background: #D90057 !important; color: #FFFFFF !important; }

      .client-banner { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.75rem; }
      .c-pill { font-size: 0.8rem; font-weight: 600; padding: 0.3rem 0.8rem; border-radius: 999px; }
      .c-pill-ok { background: #DCFCE7; color: #166534; }
      .c-pill-lock { background: #FFE4EE; color: #FF0066; }
      .c-pill-info { background: #E0F2FE; color: #075985; }
    </style>
    """,
    unsafe_allow_html=True,
)

# En-tête Artefact + bouton Nouvelle conversation
h_left, h_right = st.columns([3.7, 1.8], vertical_alignment="center")
with h_left:
    st.markdown(
        """
        <div class="artefact-bar">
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

client = get_cached_client(api_key)
today = dt.date.today().isoformat()
sess: BankSession = st.session_state.session

# Bandeau d'actions client (uniquement si blocage / ticket / escalade)
pills_html = []
if sess.blocked:
    pills_html.append('<span class="c-pill c-pill-lock">🔒 Carte bloquée</span>')
if sess.ticket_id:
    pills_html.append(f'<span class="c-pill c-pill-ok">✅ Ticket {sess.ticket_id}</span>')
if sess.escalated:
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
        if sess.final_ticket_json:
            with st.expander(f"📄 Détails JSON du ticket {sess.final_ticket_json['ticket_id']}", expanded=True):
                st.json(sess.final_ticket_json)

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
                            process_turn(
                                client, today, "Document scanné — " + ", ".join(parts),
                                source_tag="📄" if is_pdf else "📷",
                            )
                            st.rerun()
                        else:
                            st.warning("Aucune information lisible détectée.")
                    except Exception as e:
                        st.error(str(e))

if user_msg := st.chat_input("Décrivez votre incident bancaire (Darija, Arabizi ou Français)..."):
    with st.spinner("..."):
        try:
            process_turn(client, today, user_msg)
            st.rerun()
        except Exception as e:
            st.error(str(e))
