"""Adaptateur hybride: Qwen2.5-7B (extraction 96.8/100 + FR) + Darija AR/Arabizi + annonce exacte des actions."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any

from core.agent import build_agent
from bank_tools import LOG_PATH
from banking_schema import FIELDS
from core.extractor import MODEL_ID, extract_one, generate_reply
from scripts.interactive import run_cli
from core.postprocess import postprocess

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

TEMPLATES = {
    "arabic": {
        "greeting": "وعليكم السلام! مرحبا بيك، كيفاش نقدر نعاونك اليوم؟ واش عندك مشكل فالبطاقة البنكية (ضاعت، تسرقات، تبلعات فالـGAB)، عملية غير معروفة، ولا تحويل بنكي ما وصلش؟",
        "ack_done": "بكل فرح! الشكاية ديالك مسجلة برقم {ticket_id}. واش محتاج شي مساعدة أخرى؟",
        "corr_prefix": "ماشي مشكل، سجلنا المعلومة الصحيحة. ",
        "blocked_now": "ما تخافش، تم بلوكاج البطاقة ديالك (**** {last4}) دابا للحماية. ",
        "blocked_recap": "البطاقة ديالك (**** {last4}) تبلوكات للحماية، ",
        "full_name": "عافاك شنو هو الاسم الكامل ديالك؟",
        "cin": "عافاك عطيني رقم البطاقة الوطنية (CIN) ديالك؟",
        "phone": "عافاك عطيني رقم التيليفون ديالك (06 ولا 07)؟",
        "incident_type": "عافاك تقدر توضح ليا شنو هو المشكل بالضبط (بطاقة ضاعت، تسرقات، تبلعات فالـGAB، عملية غير معروفة، ولا تحويل بنكي ما وصلش)؟",
        "incident_date": "عافاك فوقاش وقع هاد المشكل (التاريخ)؟",
        "card_last4": "عافاك عطيني آخر 4 أرقام ديال البطاقة البنكية ديالك؟",
        "city": "عافاك فـ إينا مدينة تبلعات ليك البطاقة؟",
        "amount_mad": "عافاك شحال هو المبلغ ديال هاد العملية بالدرهم؟",
        "ticket_done": "وتسجلات الشكاية ديالك بنجاح برقم التذكرة {ticket_id}.",
        "ticket_done_solo": "شكرا بزاف، تسجلات الشكاية ديالك بنجاح برقم التذكرة {ticket_id}.",
        "escalate_amount": " حيت المبلغ فايت 10,000 درهم، تم تحويل الملف لمستشار بنكي ({esc_id}) غادي يتاصل بيك قريبا.",
        "recheck": "عافاك، ما درنا تا إجراء دابا حيت المعلومات (CIN، الاسم/التيليفون، ولا رقم البطاقة) ما مطابقاش للملف ديالنا. واش تقدر تتأكد وتعاود تصيفطهم ليا؟",
        "escalate_id": "سمح ليا، ما قدرناش نتحققو من الهوية ديالك، داكشي علاش ما درنا تا إجراء وحولنا الطلب ديالك لمستشار بنكي ({esc_id}) غادي يتاصل بيك قريبا.",
        "out_of_scope": "سمح ليا، أنا مكلف غير بالتصريح بمشاكل البطاقة البنكية (ضياع، سرقة، بلع فالـGAB)، العمليات غير المعروفة، والتحويلات اللي ما وصلاتش.",
    },
    "arabizi": {
        "greeting": "Wa 3alaykom salam! Marhba bik, kifach n9der n3awnek lyoum? Wach 3ndek mouchkil f la carte (da3et, tser9at, tbl3at fl GAB), transaction ma kat3rfhach, ola virement ma wsalch?",
        "ack_done": "B kol fara7! Chikaya dyalek rah mssjla b ra9m {ticket_id}. Wach t7taj chi mosa3ada okhra?",
        "corr_prefix": "Machi mouchkil, sjelna l-ma3louma s7i7a. ",
        "blocked_now": "Ma tkhafch, la carte dyalek (**** {last4}) rah tblokat daba bach n7miwk. ",
        "blocked_recap": "La carte dyalek (**** {last4}) tblokat b naja7, ",
        "full_name": "3afak chno smiytek l-kamla?",
        "cin": "3afak 3tini ra9m l-bita9a l-wataniya (CIN) dyalek?",
        "phone": "3afak 3tini nemra dyal tilifon dyalek (06 ola 07)?",
        "incident_type": "3afak chno l-mouchkil li w9a3 lik b dabt (carte da3et, tser9at, tbl3at fl GAB, transaction ma kat3rfhach, ola virement ma wsalch)?",
        "incident_date": "3afak fo9ach w9a3 had l-mouchkil (tarikh)?",
        "card_last4": "3afak 3tini akhir 4 ar9am dyal la carte dyalek?",
        "city": "3afak f ina mdina tbl3at lik la carte?",
        "amount_mad": "3afak ch7al l-montant dyal had l-3amaliya b dirham?",
        "ticket_done": "w tssjlat chikaya dyalek b ra9m ticket {ticket_id}.",
        "ticket_done_solo": "Chokran bezzaf, tssjlat chikaya dyalek b naja7. Ra9m ticket dyalek howa {ticket_id}.",
        "escalate_amount": " Hit l-montant fayt 10,000 DH, 7awelna l-milaf l conseiller bancaire ({esc_id}) li ghadi ytasel bik 9rib.",
        "recheck": "3afak, ma derna ta ijra2 daba hit l-ma3loumat (CIN, smiya/tilifon, ola la carte) ma mtab9inch m3a l-milaf dyalna. T9der t-t2aked w t3awed tsifethom liya?",
        "escalate_id": "Sme7 liya, ma 9dernach nt-t2akdo men l-hawiya dyalek, dakchi 3lach ma derna ta ijra2 w 7awelna talab dyalek l conseiller ({esc_id}) li ghadi ytasel bik 9rib.",
        "out_of_scope": "Sme7 liya, ana mkellef ghir b déclaration dyal machakil la carte (da3et, tser9at, tbl3at fl GAB), transaction ma m3roufach, ola virement ma wsalch.",
    },
    "french": {
        "greeting": "Bonjour ! Comment puis-je vous aider aujourd'hui ? Vous pouvez déclarer une carte perdue, volée ou avalée par un GAB, une transaction non reconnue ou un virement échoué.",
        "ack_done": "Avec grand plaisir ! Votre déclaration est bien enregistrée sous le numéro {ticket_id}. Avez-vous besoin d'aide pour autre chose ?",
        "corr_prefix": "Pas de souci, j'ai bien corrigé cette information. ",
        "blocked_now": "Par sécurité, votre carte (**** {last4}) vient d'être bloquée immédiatement. ",
        "blocked_recap": "Votre carte (**** {last4}) est bien bloquée, ",
        "full_name": "Pouvez-vous me donner votre nom complet ?",
        "cin": "Pouvez-vous m'indiquer votre numéro de CIN ?",
        "phone": "Pouvez-vous me communiquer votre numéro de téléphone marocain (06 ou 07) ?",
        "incident_type": "Pouvez-vous me préciser quel problème vous rencontrez (carte perdue, volée, avalée au GAB, transaction non reconnue ou virement échoué) ?",
        "incident_date": "À quelle date cet incident s'est-il produit ?",
        "card_last4": "Quels sont les 4 derniers chiffres de votre carte bancaire ?",
        "city": "Dans quelle ville la carte a-t-elle été avalée par le distributeur ?",
        "amount_mad": "Quel est le montant concerné en dirhams (MAD) ?",
        "ticket_done": "et votre ticket d'incident a été créé sous le numéro {ticket_id}.",
        "ticket_done_solo": "Merci, votre déclaration est complète et votre ticket d'incident a été créé sous le numéro {ticket_id}.",
        "escalate_amount": " Comme le montant dépasse 10 000 DH, votre dossier a également été escaladé à un conseiller ({esc_id}) qui vous rappellera.",
        "recheck": "Aucune action n'a été effectuée pour le moment car vos informations (CIN, nom/téléphone ou carte) ne correspondent pas à notre dossier. Pouvez-vous vérifier et me les renvoyer ?",
        "escalate_id": "Désolé, nous n'avons pas pu vérifier votre identité. Aucune action bancaire n'a été effectuée et votre demande a été transférée à un conseiller ({esc_id}) qui vous rappellera.",
        "out_of_scope": "Désolé, je traite uniquement les déclarations d'incident bancaire (carte perdue, volée, avalée au GAB, transaction non reconnue ou virement échoué). Pour toute autre demande, veuillez contacter le service client.",
    },
}


def _read_log_entries() -> list[dict]:
    if not os.path.exists(LOG_PATH):
        return []
    entries = []
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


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


def make_action_aware_reply_writer():
    mem = {
        "lang": "french",
        "log_cursor": len(_read_log_entries()),
        "blocked_last4": "",
        "announced_block": False,
        "announced_ticket": "",
        "last_esc_id": "",
    }

    def reply_writer(user_message: str, instruction: str, context: Mapping[str, Any]) -> str:
        fields = context.get("fields") or {}
        if not any(v is not None for v in fields.values()) and not context.get("ticket_id"):
            mem["blocked_last4"] = ""
            mem["announced_block"] = False
            mem["announced_ticket"] = ""
            mem["last_esc_id"] = ""

        # Lire les NOUVELLES actions réellement exécutées dans actions_log.jsonl sur ce tour !
        all_logs = _read_log_entries()
        if len(all_logs) < mem["log_cursor"]:
            mem["log_cursor"] = 0
        new_logs = all_logs[mem["log_cursor"]:]
        mem["log_cursor"] = len(all_logs)

        just_blocked_last4 = ""
        just_esc_id = ""
        for entry in new_logs:
            tool = entry.get("tool")
            res = entry.get("result") or {}
            if tool == "block_card" and res.get("ok"):
                last4 = str(res.get("blocked") or (entry.get("args") or {}).get("card_last4") or fields.get("card_last4") or "****")
                mem["blocked_last4"] = last4
                just_blocked_last4 = last4
            elif tool == "escalate_to_human" and res.get("ok"):
                just_esc_id = str(res.get("escalation_id") or "")
                mem["last_esc_id"] = just_esc_id

        lang = detect_lang(user_message, mem["lang"])
        mem["lang"] = lang
        t = TEMPLATES[lang]
        instr_low = (instruction or "").lower()
        ticket_id = context.get("ticket_id") or ""
        esc_id = just_esc_id or mem["last_esc_id"] or "conseiller"

        # 1) Salutation au début
        if GREETING_RE.match((user_message or "").strip()) and not any(v is not None for v in fields.values()):
            return t["greeting"]

        # 2) Acquittement après ticket déjà communiqué ("ah", "ok", "merci")
        if ticket_id and mem["announced_ticket"] == ticket_id and ACK_RE.match((user_message or "").strip()):
            return t["ack_done"].format(ticket_id=ticket_id)

        # 3) Hors périmètre
        if context.get("status") == "out_of_scope" or "out of scope" in instr_low or "not an incident" in instr_low or "outside" in instr_low:
            return t["out_of_scope"]

        # 4) Escalade échec d'identité (sans ticket)
        if context.get("escalated") and not ticket_id:
            return t["escalate_id"].format(esc_id=esc_id)

        # 5) 1er échec de vérification -> demander de revérifier
        if context.get("verification_issue"):
            return t["recheck"]

        # Préfixe auto-correction + annonce immédiate du blocage si exécuté sur ce tour
        corr = t["corr_prefix"] if CORRECTION_RE.search(user_message or "") else ""
        block_now = ""
        if just_blocked_last4 and not mem["announced_block"]:
            block_now = t["blocked_now"].format(last4=just_blocked_last4)
            mem["announced_block"] = True

        # 6) Déclaration complète + ticket créé -> RÉCAP COMPLET des actions prises !
        if ticket_id:
            mem["announced_ticket"] = ticket_id
            if mem["blocked_last4"]:
                msg = corr + t["blocked_recap"].format(last4=mem["blocked_last4"]) + t["ticket_done"].format(ticket_id=ticket_id)
            else:
                msg = corr + t["ticket_done_solo"].format(ticket_id=ticket_id)
            if context.get("escalated") or just_esc_id:
                msg += t["escalate_amount"].format(esc_id=esc_id)
            return msg

        # 7) Infos encore manquantes -> annoncer blocage immédiat (si fait) + demander 1 seul champ manquant
        target = context.get("next_missing") or context.get("missing_field")
        if not target and isinstance(context.get("missing"), list) and context["missing"]:
            target = context["missing"][0]
        if not target:
            for f in FIELDS:
                if f in instr_low:
                    target = f
                    break
        return corr + block_now + t.get(target or "incident_type", t["incident_type"])

    return reply_writer


def build_qwen_agent(model_id: str = MODEL_ID) -> Any:
    return build_agent(
        extractor=make_qwen_extractor(model_id),
        reply_writer=make_action_aware_reply_writer(),
    )


def run_demo_cli(model_id: str = MODEL_ID) -> None:
    """Chat propre en terminal ; affiche le JSON complet uniquement à la création du ticket."""
    import uuid
    from agent import run_turn

    agent = build_qwen_agent(model_id)
    thread_id = uuid.uuid4().hex
    session_log_start = len(_read_log_entries())
    last_res = None

    print("=== Agent Bancaire Darija (LangGraph + Qwen2.5-7B) ===")
    print("Commandes: /nouveau (nouvelle conv), /json (voir état), /quitter\n")

    while True:
        try:
            msg = input("Client > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg.lower() in ("/quitter", "/quit", "/exit"):
            break
        if msg.lower() in ("/nouveau", "/new"):
            thread_id = uuid.uuid4().hex
            session_log_start = len(_read_log_entries())
            last_res = None
            print("\n--- Nouvelle conversation ---\n")
            continue
        if msg.lower() == "/json":
            if last_res:
                print(json.dumps({
                    "status": last_res.get("status"),
                    "fields": last_res.get("fields", {}),
                    "missing": last_res.get("missing", []),
                    "reply": last_res.get("reply", ""),
                }, ensure_ascii=False, indent=2))
            else:
                print("{}")
            continue

        prev_len = len(_read_log_entries())
        res = run_turn(agent, thread_id, msg)
        last_res = res

        all_logs = _read_log_entries()
        if len(all_logs) < prev_len:
            prev_len = 0
            session_log_start = 0
        new_logs = all_logs[prev_len:]
        session_logs = all_logs[session_log_start:]

        print(f"Agent  > {res.get('reply', '')}\n")

        ticket_entry = next(
            (e for e in new_logs if e.get("tool") == "create_ticket" and (e.get("result") or {}).get("ok")),
            None,
        )
        if ticket_entry:
            final_json = {
                "status": res.get("status"),
                "fields": res.get("fields", {}),
                "missing": res.get("missing", []),
                "reply": res.get("reply", ""),
                "ticket_id": ticket_entry["result"]["ticket_id"],
                "actions": [
                    {"tool": e["tool"], "args": e["args"], "result": e["result"]}
                    for e in session_logs
                ],
            }
            print("================ TICKET CRÉÉ (JSON FINAL) ================")
            print(json.dumps(final_json, ensure_ascii=False, indent=2))
            print("==========================================================\n")


if __name__ == "__main__":
    run_demo_cli()
