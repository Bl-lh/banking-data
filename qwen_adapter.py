"""Adaptateur hybride: Qwen2.5-7B (extraction 96.8/100 + réponses FR) + vraie Darija AR/Arabizi."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from agent import build_agent
from banking_schema import FIELDS
from extractor import MODEL_ID, extract_one, generate_reply
from interactive import run_cli
from postprocess import postprocess

ARABIZI_HINTS = re.compile(
    r"\b(salam|sbah|msa|dyali|smiti|ism|lbare7|lbar7|lyoum|tser9at|sr9ohali|da3et|tdia3at|"
    r"tbl3at|bla3|gichi|bita9a|carta|karat|flous|w9a3|9bel|3afak|ghlett|s7i7|khasmou|wsalch|ana|kont|chokran|wakha)\b"
    r"|[a-z][3795][a-z]",
    flags=re.I,
)

GREETING_RE = re.compile(
    r"^(salam|salut|bonjour|bonsoir|hello|hi|سلام|السلام|السلام عليكم|صباح الخير|مساء الخير|sbah lkhir|msa lkhir)[!?.، ]*$",
    flags=re.I,
)

ACK_RE = re.compile(
    r"^(ah|ok|okay|d'accord|dac|merci|merci beaucoup|chokran|shokran|wakha|safi|tamam|شكرا|أه|واخا|صافي|تمام)[!?.، ]*$",
    flags=re.I,
)

CORRECTION_RE = re.compile(r"(ghlett|غلطت|la la|لا لا|pardon|سمح لي|plut[ôo]t)", flags=re.I)

DARIJA_TEMPLATES = {
    "arabic": {
        "greeting": "وعليكم السلام! مرحبا بيك، كيفاش نقدر نعاونك اليوم؟ واش عندك مشكل فالبطاقة البنكية (ضاعت، تسرقات، تبلعات فالـGAB)، عملية غير معروفة، ولا تحويل بنكي ما وصلش؟",
        "ack_done": "بكل فرح! الشكاية ديالك مسجلة برقم {ticket_id}. واش محتاج شي مساعدة أخرى؟",
        "corr_prefix": "ماشي مشكل، سجلنا المعلومة الصحيحة. ",
        "blocked_prefix": "ما تخافش، تم بلوكاج البطاقة ديالك دابا للحماية. ",
        "full_name": "عافاك شنو هو الاسم الكامل ديالك؟",
        "cin": "عافاك عطيني رقم البطاقة الوطنية (CIN) ديالك؟",
        "phone": "عافاك عطيني رقم التيليفون ديالك (06 ولا 07)؟",
        "incident_type": "عافاك تقدر توضح ليا شنو هو المشكل بالضبط (بطاقة ضاعت، تسرقات، تبلعات فالـGAB، عملية غير معروفة، ولا تحويل بنكي ما وصلش)؟",
        "incident_date": "عافاك فوقاش وقع هاد المشكل (التاريخ)؟",
        "card_last4": "عافاك عطيني آخر 4 أرقام ديال البطاقة البنكية ديالك؟",
        "city": "عافاك فـ إينا مدينة تبلعات ليك البطاقة؟",
        "amount_mad": "عافاك شحال هو المبلغ ديال هاد العملية بالدرهم؟",
        "ticket_done": "شكرا بزاف، تسجلات الشكاية ديالك بنجاح. رقم التذكرة ديالك هو {ticket_id}.",
        "escalate_amount": " حيت المبلغ فايت 10,000 درهم، غادي يتاصل بيك مستشار بنكي قريبا.",
        "recheck": "عافاك، المعلومات اللي عطيتيني (CIN، الاسم/التيليفون، ولا رقم البطاقة) ما مطابقاش للملف ديالنا. واش تقدر تتأكد وتعاود تصيفطهم ليا؟",
        "escalate_id": "سمح ليا، ما قدرناش نتحققو من الهوية ديالك، داكشي علاش ما درنا تا إجراء وحولنا الطلب ديالك لمستشار بنكي غادي يتاصل بيك قريبا.",
        "out_of_scope": "سمح ليا، أنا مكلف غير بالتصريح بمشاكل البطاقة البنكية (ضياع، سرقة، بلع فالـGAB)، العمليات غير المعروفة، والتحويلات اللي ما وصلاتش. لطلبات أخرى تواصل مع خدمة الزبناء.",
    },
    "arabizi": {
        "greeting": "Wa 3alaykom salam! Marhba bik, kifach n9der n3awnek lyoum? Wach 3ndek mouchkil f la carte (da3et, tser9at, tbl3at fl GAB), transaction ma kat3rfhach, ola virement ma wsalch?",
        "ack_done": "B kol fara7! Chikaya dyalek rah mssjla b ra9m {ticket_id}. Wach t7taj chi mosa3ada okhra?",
        "corr_prefix": "Machi mouchkil, sjelna l-ma3louma s7i7a. ",
        "blocked_prefix": "Ma tkhafch, la carte dyalek rah tblokat daba bach n7miwk. ",
        "full_name": "3afak chno smiytek l-kamla?",
        "cin": "3afak 3tini ra9m l-bita9a l-wataniya (CIN) dyalek?",
        "phone": "3afak 3tini nemra dyal tilifon dyalek (06 ola 07)?",
        "incident_type": "3afak chno l-mouchkil li w9a3 lik b dabt (carte da3et, tser9at, tbl3at fl GAB, transaction ma kat3rfhach, ola virement ma wsalch)?",
        "incident_date": "3afak fo9ach w9a3 had l-mouchkil (tarikh)?",
        "card_last4": "3afak 3tini akhir 4 ar9am dyal la carte dyalek?",
        "city": "3afak f ina mdina tbl3at lik la carte?",
        "amount_mad": "3afak ch7al l-montant dyal had l-3amaliya b dirham?",
        "ticket_done": "Chokran bezzaf, tssjlat chikaya dyalek b naja7. Ra9m ticket dyalek howa {ticket_id}.",
        "escalate_amount": " Hit l-montant fayt 10,000 DH, ghadi ytasel bik conseiller bancaire 9rib.",
        "recheck": "3afak, l-ma3loumat li 3titini (CIN, smiya/tilifon, ola la carte) ma mtab9inch m3a l-milaf dyalna. T9der t-t2aked w t3awed tsifethom liya?",
        "escalate_id": "Sme7 liya, ma 9dernach nt-t2akdo men l-hawiya dyalek, dakchi 3lach ma derna ta ijra2 w 7awelna talab dyalek l conseiller ghadi ytasel bik 9rib.",
        "out_of_scope": "Sme7 liya, ana mkellef ghir b déclaration dyal machakil la carte (da3et, tser9at, tbl3at fl GAB), transaction ma m3roufach, ola virement ma wsalch.",
    },
}

FIELD_GOALS_FR = {
    "incident_type": "Greet warmly and ask what banking incident happened (lost/stolen/swallowed card, unrecognized transaction, or failed transfer).",
    "full_name": "Ask ONLY for their full name.",
    "cin": "Ask ONLY for their national ID (CIN).",
    "phone": "Ask ONLY for their Moroccan mobile phone number (06 or 07).",
    "incident_date": "Ask ONLY for the date when the incident happened.",
    "card_last4": "Ask ONLY for the last 4 digits of their bank card.",
    "city": "Ask ONLY in which city the ATM swallowed their card.",
    "amount_mad": "Ask ONLY for the amount in dirhams (MAD) of the transaction or transfer.",
}


def detect_lang(msg: str, prev_lang: str) -> str:
    s = (msg or "").strip()
    if not s or len(s) <= 3 or re.fullmatch(r"[\s0-9+\-./A-Z]{2,20}", s):
        return prev_lang
    if any("\u0600" <= c <= "\u06ff" for c in s):
        return "arabic"
    if ARABIZI_HINTS.search(s):
        return "arabizi"
    if any("a" <= c.lower() <= "z" for c in s):
        return "french"
    return prev_lang


def make_qwen_extractor(model_id: str = MODEL_ID):
    def qwen_extractor(message: str, current: Mapping[str, Any], today: str) -> dict[str, Any]:
        known = {k: v for k, v in current.items() if v is not None}
        if not known and GREETING_RE.match((message or "").strip()):
            return {"is_incident": True, "fields": {f: None for f in FIELDS}}

        if known:
            ctx_line = f"[Already collected in earlier turns: {known}. Extract ONLY new or corrected fields from the latest customer message below.]"
            prompt_turns = [ctx_line, message]
        else:
            prompt_turns = [message]

        raw = extract_one(prompt_turns, today, model_id=model_id)
        if isinstance(raw, dict):
            raw_fields = raw.get("fields")
            if not isinstance(raw_fields, dict):
                raw_fields = {}
                raw["fields"] = raw_fields
            if known.get("incident_type") and not raw_fields.get("incident_type"):
                raw_fields["incident_type"] = known["incident_type"]
            if known and raw.get("out_of_scope") is True and any(v is not None for v in raw_fields.values()):
                raw["out_of_scope"] = False

        parsed = postprocess(raw, today, raw_text=message)
        is_incident = parsed["status"] != "out_of_scope" or bool(known)
        fields_out = {f: parsed["fields"].get(f) for f in FIELDS} if is_incident else {f: None for f in FIELDS}
        return {"is_incident": bool(is_incident), "fields": fields_out}

    return qwen_extractor


def make_hybrid_reply_writer(model_id: str = MODEL_ID):
    mem = {"lang": "french", "announced_block": False, "announced_ticket": ""}

    def reply_writer(user_message: str, instruction: str, context: Mapping[str, Any]) -> str:
        fields = context.get("fields") or {}
        if not any(v is not None for v in fields.values()) and not context.get("ticket_id"):
            mem["announced_block"] = False
            mem["announced_ticket"] = ""

        lang = detect_lang(user_message, mem["lang"])
        mem["lang"] = lang
        instr_low = (instruction or "").lower()
        ticket_id = context.get("ticket_id") or ""
        is_greet = bool(GREETING_RE.match((user_message or "").strip()) and not any(v is not None for v in fields.values()))
        is_ack_done = bool(ticket_id and mem["announced_ticket"] == ticket_id and ACK_RE.match((user_message or "").strip()))
        is_oos = bool(context.get("status") == "out_of_scope" or "out of scope" in instr_low or "not an incident" in instr_low or "outside" in instr_low)
        just_blocked = bool((context.get("card_blocked") or "blocked" in instr_low) and not mem["announced_block"])
        if just_blocked:
            mem["announced_block"] = True

        target = context.get("next_missing") or context.get("missing_field")
        if not target and isinstance(context.get("missing"), list) and context["missing"]:
            target = context["missing"][0]
        if not target:
            for f in FIELDS:
                if f in instr_low:
                    target = f
                    break

        # --- DARIJA ARABE / ARABIZI : réponses naturelles marocaines garanties sans charabia ---
        if lang in DARIJA_TEMPLATES:
            t = DARIJA_TEMPLATES[lang]
            if is_greet:
                return t["greeting"]
            if is_ack_done:
                return t["ack_done"].format(ticket_id=ticket_id)
            if is_oos:
                return t["out_of_scope"]
            if context.get("escalated") and not ticket_id:
                return t["escalate_id"]
            if context.get("verification_issue"):
                return t["recheck"]
            prefix = (t["corr_prefix"] if CORRECTION_RE.search(user_message or "") else "") + (t["blocked_prefix"] if just_blocked else "")
            if ticket_id:
                mem["announced_ticket"] = ticket_id
                msg = prefix + t["ticket_done"].format(ticket_id=ticket_id)
                if context.get("escalated"):
                    msg += t["escalate_amount"]
                return msg
            return prefix + t.get(target or "incident_type", t["incident_type"])

        # --- FRANÇAIS : Qwen conversationnel (temperature=0.35) ---
        if is_greet:
            goal = "Greet the customer warmly and ask how you can help with a banking incident (lost/stolen/swallowed card, unrecognized transaction, or failed transfer)."
        elif is_ack_done:
            goal = f"Respond warmly to their thanks/acknowledgment, remind briefly that ticket {ticket_id} is registered, and ask if they need help with anything else."
        elif is_oos:
            goal = "Politely explain you only handle banking incident declarations (lost/stolen/swallowed card, unrecognized transaction, or failed transfer)."
        elif context.get("escalated") and not ticket_id:
            goal = "Politely explain that you could not verify their identity/card, so no action was taken and a human advisor will call them back."
        elif context.get("verification_issue"):
            goal = "Politely explain their CIN, name/phone, or card does not match bank records and ask them to double-check."
        elif ticket_id:
            mem["announced_ticket"] = ticket_id
            parts = [f"Confirm warmly that their declaration is complete and give ticket number {ticket_id}."]
            if just_blocked:
                parts.insert(0, "Confirm their card has been blocked for security.")
            if context.get("escalated"):
                parts.append("Inform them that because the amount exceeds 10,000 MAD, a human advisor will call back.")
            goal = " ".join(parts)
        else:
            parts = (["First reassure them that their card has just been blocked for security."] if just_blocked else [])
            parts.append(FIELD_GOALS_FR.get(target or "incident_type", FIELD_GOALS_FR["incident_type"]))
            goal = " ".join(parts)

        reply = generate_reply(user_message or "Bonjour", goal, lang="french", model_id=model_id, temperature=0.35)
        if ticket_id and ticket_id not in reply:
            reply = f"{reply} (Ticket : {ticket_id})"
        return reply

    return reply_writer


def build_qwen_agent(model_id: str = MODEL_ID) -> Any:
    return build_agent(
        extractor=make_qwen_extractor(model_id),
        reply_writer=make_hybrid_reply_writer(model_id),
    )


if __name__ == "__main__":
    print("=== Agent Bancaire Darija (LangGraph + Qwen2.5-7B) ===")
    print("Commandes: /nouveau (nouvelle conv), /aide, /quitter\n")
    run_cli(build_qwen_agent())
