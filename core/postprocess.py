import datetime as dt
import re

from banking_schema import (
    APPLICABLE_BY_TYPE,
    CITY_ALIASES,
    FIELDS,
    REQUIRED_COMMON,
    normalize_field,
    required_fields,
    validate_fields,
)

WEEKDAYS = {
    "lundi": 0, "tnin": 0, "letnin": 0, "ltnin": 0, "الاثنين": 0, "الإثنين": 0, "التنين": 0, "تنين": 0,
    "mardi": 1, "tlat": 1, "tlata": 1, "الثلاثاء": 1, "التلات": 1, "التلاتة": 1, "تلات": 1,
    "mercredi": 2, "larb3": 2, "larba3": 2, "larbaa": 2, "الأربعاء": 2, "الاربعاء": 2, "لاربع": 2, "الاربع": 2,
    "jeudi": 3, "khmis": 3, "lkhmis": 3, "الخميس": 3, "خميس": 3,
    "vendredi": 4, "jem3a": 4, "ljem3a": 4, "jom3a": 4, "الجمعة": 4, "جمعة": 4,
    "samedi": 5, "sebt": 5, "ssebt": 5, "السبت": 5, "سبت": 5,
    "dimanche": 6, "l7ed": 6, "l7ad": 6, "lhad": 6, "الأحد": 6, "الاحد": 6, "الحد": 6, "لحد": 6,
}

MONTHS = {
    "janvier": 1, "jan": 1, "يناير": 1, "جانفي": 1,
    "février": 2, "fevrier": 2, "fév": 2, "fev": 2, "فبراير": 2,
    "mars": 3, "مارس": 3,
    "avril": 4, "avr": 4, "أبريل": 4, "ابريل": 4,
    "mai": 5, "ماي": 5, "مايو": 5,
    "juin": 6, "يونيو": 6,
    "juillet": 7, "juil": 7, "يوليوز": 7, "يوليو": 7,
    "août": 8, "aout": 8, "غشت": 8, "أغسطس": 8, "اغسطس": 8,
    "septembre": 9, "sept": 9, "شتنبر": 9, "سبتمبر": 9,
    "octobre": 10, "oct": 10, "أكتوبر": 10, "اكتوبر": 10,
    "novembre": 11, "nov": 11, "نونبر": 11, "نوفمبر": 11,
    "décembre": 12, "decembre": 12, "déc": 12, "dec": 12, "دجنبر": 12, "ديسمبر": 12,
}

DATE_HINT_RE = re.compile(
    r"(\d{1,2}[/\-]\d{1,2}|\b20\d{2}\b|"
    + "|".join(re.escape(k) for k in MONTHS)
    + r"|hier|aujourd|ce\s+matin|ce\s+soir|lyoum|lyom|had\s+nhar|had\s+sba[7h]|lbare|lbar7|9bel|qbel|kbel|il y a|semaine|simana|"
    r"البارح|اليوم|هاد\s+النهار|هاد\s+الصباح|هذا\s+الصباح|هاد\s+العشية|قبل|أمس|امس|بارح|نهار|يوم|ايام|أيام|iyam|ayam|سيمانة|"
    + "|".join(re.escape(k) for k in WEEKDAYS)
    + ")",
    flags=re.I,
)

DIGIT_WORDS = {
    "صفر": "0", "زيرو": "0", "sifr": "0", "sefr": "0", "zero": "0", "zéro": "0",
    "واحد": "1", "wa7ed": "1", "wahed": "1", "wahd": "1", "wa7d": "1", "un": "1",
    "جوج": "2", "زوج": "2", "اثنان": "2", "اثنين": "2", "jouj": "2", "joj": "2", "juj": "2", "deux": "2",
    "تلاتة": "3", "ثلاثة": "3", "تلاثة": "3", "تلات": "3", "tlata": "3", "tleta": "3", "trois": "3",
    "ربعة": "4", "أربعة": "4", "اربعة": "4", "reb3a": "4", "rb3a": "4", "rab3a": "4", "quatre": "4",
    "خمسة": "5", "khamsa": "5", "5amsa": "5", "khemsa": "5", "cinq": "5",
    "ستة": "6", "setta": "6", "sta": "6", "sitta": "6", "six": "6",
    "سبعة": "7", "seb3a": "7", "sb3a": "7", "sab3a": "7", "sept": "7",
    "تمنية": "8", "ثمانية": "8", "تمانية": "8", "tmenya": "8", "tmnya": "8", "tmania": "8", "huit": "8",
    "تسعود": "9", "تسعة": "9", "تسع": "9", "tes3od": "9", "ts3od": "9", "tes3oud": "9", "ts3oud": "9", "tes3a": "9", "neuf": "9",
}

UNITS_AR = {
    "واحد": 1, "wa7ed": 1, "wahed": 1, "un": 1,
    "جوج": 2, "زوج": 2, "jouj": 2, "joj": 2, "deux": 2,
    "تلاتة": 3, "ثلاثة": 3, "تلات": 3, "تلت": 3, "ثلاث": 3, "tlata": 3, "tlat": 3, "telt": 3, "trois": 3,
    "ربعة": 4, "أربعة": 4, "اربعة": 4, "أربع": 4, "اربع": 4, "ربع": 4, "reb3a": 4, "reb3at": 4, "rb3a": 4, "rba3": 4, "quatre": 4,
    "خمسة": 5, "خمس": 5, "khamsa": 5, "khamsat": 5, "khams": 5, "5amsa": 5, "cinq": 5,
    "ستة": 6, "ست": 6, "setta": 6, "settat": 6, "sett": 6, "six": 6,
    "سبعة": 7, "سبع": 7, "seb3a": 7, "seb3at": 7, "seb3": 7, "sb3a": 7, "sept": 7,
    "تمنية": 8, "ثمانية": 8, "تمانية": 8, "تمن": 8, "ثمان": 8, "تمان": 8, "tmenya": 8, "tmenyat": 8, "tmen": 8, "tmania": 8, "huit": 8,
    "تسعود": 9, "تسعة": 9, "تسع": 9, "tes3od": 9, "tes3at": 9, "tes3": 9, "tes3a": 9, "neuf": 9,
    "عشرة": 10, "عشر": 10, "3achra": 10, "3chra": 10, "dix": 10,
    "حداش": 11, "7dach": 11, "onze": 11, "طناش": 12, "tnach": 12, "douze": 12,
    "تلطاش": 13, "teltach": 13, "treize": 13, "ربعطاش": 14, "rb3tach": 14, "quatorze": 14,
    "خمسطاش": 15, "khmstach": 15, "quinze": 15, "سطاش": 16, "settach": 16, "seize": 16,
    "سبعطاش": 17, "sb3tach": 17, "تمنطاش": 18, "tmntach": 18, "تسعطاش": 19, "ts3tach": 19,
}

TENS = {
    "عشرين": 20, "3echrin": 20, "3chrin": 20, "vingt": 20,
    "تلاتين": 30, "ثلاثين": 30, "tlatin": 30, "trente": 30,
    "ربعين": 40, "أربعين": 40, "اربعين": 40, "reb3in": 40, "rb3in": 40, "quarante": 40,
    "خمسين": 50, "khamsin": 50, "khemsin": 50, "5amsin": 50, "cinquante": 50,
    "ستين": 60, "settin": 60, "sttin": 60, "soixante": 60,
    "سبعين": 70, "seb3in": 70, "sb3in": 70,
    "تمانين": 80, "ثمانين": 80, "تمنين": 80, "tmanin": 80, "tmenin": 80,
    "تسعين": 90, "tes3in": 90, "ts3in": 90,
}

HUNDREDS = {
    "مية": 100, "ميّة": 100, "مائة": 100, "مئة": 100, "mya": 100, "mia": 100, "miya": 100, "cent": 100, "cents": 100,
    "ميتين": 200, "مئتين": 200, "مائتين": 200, "myatayn": 200, "mitayn": 200, "mitin": 200,
    "تلتمية": 300, "تلاتمية": 300, "ثلاثمية": 300, "ثلاثمائة": 300, "teltmya": 300, "tlatmya": 300,
    "ربعمية": 400, "أربعمية": 400, "أربعمائة": 400, "reb3mya": 400, "rb3mya": 400,
    "خمسمية": 500, "خمسمائة": 500, "khamsmya": 500, "khemsmya": 500, "5amsmya": 500,
    "ستمية": 600, "ستمائة": 600, "setmya": 600, "settmya": 600, "sttmya": 600, "stmya": 600,
    "سبعمية": 700, "سبعمائة": 700, "seb3mya": 700, "sb3mya": 700,
    "تمنمية": 800, "تمانمية": 800, "ثمانمية": 800, "ثمانمائة": 800, "tmenmya": 800, "tmanmya": 800,
    "تسعمية": 900, "تسعمائة": 900, "tes3mya": 900, "ts3mya": 900,
}

THOUSANDS_SINGLE = {"ألف": 1000, "الف": 1000, "alf": 1000, "mille": 1000}
THOUSANDS_DOUBLE = {"ألفين": 2000, "الفين": 2000, "alfayn": 2000, "alfin": 2000}
THOUSANDS_PLURAL = {"آلاف", "الاف", "ألاف", "alaf", "mille"}
CONNECTORS = {"و", "w", "wa", "et"}


def _infer_year(day: int, month: int, today: dt.date) -> str | None:
    try:
        d = dt.date(today.year, month, day)
    except ValueError:
        return None
    if d > today:
        try:
            d = dt.date(today.year - 1, month, day)
        except ValueError:
            return None
    return d.isoformat()


def extract_date_from_text(text: str, today_str: str) -> str | None:
    """Extrait la dernière date explicite ou relative en Python à partir de today."""
    if not text or not today_str:
        return None
    try:
        today = dt.date.fromisoformat(today_str[:10])
    except ValueError:
        return None

    low = text.lower()
    matches = []

    # 1) Dates relatives
    for m in re.finditer(r"(avant[\s-]hier|wel\s+lbare7|ouel\s+lbare7|أول\s+البارح|اول\s+البارح)", low):
        matches.append((m.end(), (today - dt.timedelta(days=2)).isoformat()))

    for m in re.finditer(r"(?<!avant[- ])\b(hier|lbare7|lbar7|lbareh)\b|(?<!أول )(?<!اول )(البارح|البارحة|أمس|امس)", low):
        matches.append((m.end(), (today - dt.timedelta(days=1)).isoformat()))

    for m in re.finditer(r"\b(aujourd'?hui|lyoum|lyouma|lyom|had\s+nhar)\b|اليوم|هاد\s+النهار", low):
        matches.append((m.end(), today.isoformat()))

    for m in re.finditer(r"(?:il y a|9bel|qbel|kbel|قبل)\s+(\d+)\s*(?:jours?|j|iyam|ayam|yyam|أيام|ايام|يوم)", low):
        n = int(m.group(1))
        if 0 <= n <= 365:
            matches.append((m.end(), (today - dt.timedelta(days=n)).isoformat()))

    for m in re.finditer(r"قبل\s+(?:يومين|يومان)", low):
        matches.append((m.end(), (today - dt.timedelta(days=2)).isoformat()))

    # 2) Jours de la semaine (occurrence la plus récente strictement avant today)
    wd_pat = "|".join(re.escape(k) for k in sorted(WEEKDAYS, key=len, reverse=True))
    for m in re.finditer(rf"(?:^|[\s،.,!؟]|nhar\s+|le\s+|يوم\s+|نهار\s+)({wd_pat})(?!\s+(?:alaf|آلاف|الاف|ألاف|mya|مية|درهم|dirham))(?=$|[\s،.,!؟])", low):
        wd = WEEKDAYS.get(m.group(1))
        if wd is not None:
            delta = (today.weekday() - wd) % 7
            if delta == 0:
                delta = 7
            matches.append((m.end(), (today - dt.timedelta(days=delta)).isoformat()))

    # 3) Dates absolues DD/MM ou DD/MM/YYYY
    for m in re.finditer(r"(?<!\d)(\d{1,2})[/\-](\d{1,2})(?:[/\-](20\d{2}))?(?!\d)", low):
        d_i, m_i = int(m.group(1)), int(m.group(2))
        y_s = m.group(3)
        if 1 <= d_i <= 31 and 1 <= m_i <= 12:
            if y_s:
                try:
                    matches.append((m.end(), dt.date(int(y_s), m_i, d_i).isoformat()))
                except ValueError:
                    pass
            else:
                iso = _infer_year(d_i, m_i, today)
                if iso:
                    matches.append((m.end(), iso))

    # 4) Dates absolues "DD <mois>" (ex. "5 يونيو", "22 شتنبر", "12 mars")
    mo_pat = "|".join(re.escape(k) for k in sorted(MONTHS, key=len, reverse=True))
    for m in re.finditer(rf"(?<!\d)(\d{{1,2}})\s+({mo_pat})(?=$|[\s،.,!؟])", low):
        d_i = int(m.group(1))
        m_i = MONTHS.get(m.group(2))
        if m_i and 1 <= d_i <= 31:
            iso = _infer_year(d_i, m_i, today)
            if iso:
                matches.append((m.end(), iso))

    if not matches:
        return None
    matches.sort(key=lambda x: x[0])
    return matches[-1][1]


def extract_spoken_phone(text: str) -> str | None:
    """Reconstruit un numéro marocain 06/07 (10 chiffres) dicté en mots."""
    if not text:
        return None
    tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9\u0600-\u06FF]+", text.lower())
    candidates = []
    i = 0
    while i < len(tokens):
        if tokens[i] in DIGIT_WORDS:
            digits = []
            j = i
            while j < len(tokens):
                t = tokens[j]
                if t in DIGIT_WORDS:
                    digits.append(DIGIT_WORDS[t])
                    j += 1
                elif t in CONNECTORS and j + 1 < len(tokens) and tokens[j + 1] in DIGIT_WORDS:
                    j += 1
                else:
                    break
            s = "".join(digits)
            if len(s) == 10 and s.startswith(("06", "07")):
                candidates.append(s)
            i = j
        else:
            i += 1
    return candidates[-1] if candidates else None


def _parse_spoken_number_tokens(toks: list[str]) -> float | None:
    """Parse une séquence de mots numéraux marocains/arabes/français en nombre."""
    total = 0
    i = 0
    used_num = False
    while i < len(toks):
        t = toks[i]
        if t in CONNECTORS:
            i += 1
            continue
        # Ex: "tmenyat alaf" / "تلات آلاف" / "deux mille"
        if t in UNITS_AR and i + 1 < len(toks) and toks[i + 1] in THOUSANDS_PLURAL:
            total += UNITS_AR[t] * 1000
            used_num = True
            i += 2
            continue
        if t in THOUSANDS_DOUBLE:
            total += 2000
            used_num = True
            i += 1
            continue
        if t in THOUSANDS_SINGLE:
            total += 1000
            used_num = True
            i += 1
            continue
        # Ex: "trois cents" / "تلات مية"
        if t in UNITS_AR and i + 1 < len(toks) and toks[i + 1] in ("مية", "ميّة", "مائة", "مئة", "mya", "mia", "cent", "cents"):
            total += UNITS_AR[t] * 100
            used_num = True
            i += 2
            continue
        if t in HUNDREDS:
            total += HUNDREDS[t]
            used_num = True
            i += 1
            continue
        if t in TENS:
            total += TENS[t]
            used_num = True
            i += 1
            continue
        if t in UNITS_AR:
            total += UNITS_AR[t]
            used_num = True
            i += 1
            continue
        break
    return float(total) if used_num and total > 0 else None


def extract_spoken_amount(text: str) -> float | None:
    """Extrait le dernier montant parlé (Darija/AR/FR) suivi d'une devise ou mot-clé montant."""
    if not text:
        return None
    norm_txt = text.lower().replace("ميّة", "مية")
    tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9\u0600-\u06FF]+", norm_txt)
    num_vocab = set(UNITS_AR) | set(TENS) | set(HUNDREDS) | set(THOUSANDS_SINGLE) | set(THOUSANDS_DOUBLE) | set(THOUSANDS_PLURAL)
    currency = {"درهم", "دراهم", "dirham", "dirhams", "dh", "mad"}
    distractor_ctx = {"solde", "رصيد", "الرصيد", "balance"}

    candidates = []
    i = 0
    while i < len(tokens):
        if tokens[i] in num_vocab:
            j = i
            while j < len(tokens) and (tokens[j] in num_vocab or (tokens[j] in CONNECTORS and j + 1 < len(tokens) and tokens[j + 1] in num_vocab)):
                j += 1
            span = tokens[i:j]
            # Vérifie que c'est bien un montant (suivi de DH/درهم OU contient un millier/centaine, et pas un solde)
            has_currency = j < len(tokens) and tokens[j] in currency
            has_big = any(t in HUNDREDS or t in THOUSANDS_SINGLE or t in THOUSANDS_DOUBLE or t in THOUSANDS_PLURAL for t in span)
            prev_ctx = set(tokens[max(0, i - 4) : i])
            if (has_currency or has_big) and not (prev_ctx & distractor_ctx):
                # Exclut les téléphones parlés (suite de >= 6 chiffres unitaires sans centaine/millier)
                if not (len(span) >= 6 and not has_big):
                    val = _parse_spoken_number_tokens(span)
                    if val is not None and 1 <= val <= 1_000_000:
                        candidates.append(val)
            i = j
        else:
            i += 1
    return candidates[-1] if candidates else None


def find_city_in_text(text: str) -> str | None:
    if not text:
        return None
    low = text.lower()
    hits = []
    for alias, canon in sorted(CITY_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if any("\u0600" <= ch <= "\u06ff" for ch in alias):
            pat = rf"(?:^|[\s،.,!؟]|ف|ب){re.escape(alias)}(?=$|[\s،.,!؟])"
        else:
            pat = rf"(?<![a-zà-ÿ])f?{re.escape(alias)}(?![a-zà-ÿ])"
        for m in re.finditer(pat, low):
            hits.append((m.end(), canon))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    return hits[-1][1]


def find_card_last4_in_text(text: str) -> str | None:
    if not text:
        return None
    pats = [
        r"\*{3,4}\s*(\d{4})\b",
        r"(?:كتسالي\s+ب|تنتهي\s+ب|finissant\s+par|termine\s+par|akhir\s+4\s+ar9am[^0-9]{0,25}|آخر\s+4\s+أرقام[^0-9]{0,25})\s*(\d{4})\b",
    ]
    hits = []
    for p in pats:
        for m in re.finditer(p, text, flags=re.I):
            hits.append((m.end(), m.group(1)))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    return hits[-1][1]


def fix_incident_type_darija(itype: str | None, text: str) -> str | None:
    """Corrige les confusions Darija fréquentes sans écraser une vraie transaction/virement."""
    if not text or itype is None:
        return itype
    low = text.lower()
    if re.search(r"تسرطات|تبلعات|بلع\s+ليا|tbl3at|bla3\s+liya|ble3|swallow|aval[ée]|coinc[ée]e?\s+dans\s+le\s+distributeur", low):
        return "card_swallowed_atm"
    has_tx_words = bool(re.search(r"virement|تحويل|transaction|pr[ée]l[èe]vement|خصم|khasm|flous|فلوس|درهم|dirham|\bdh\b", low))
    if re.search(r"دوهالي|دوها\s+ليا|كريساوني|grissawni|dawhali|tser9at|sr9ohali|ser9ohali|سرقوها|تسرقات", low) and not has_tx_words:
        return "stolen_card"
    if re.search(r"khasmou\s+liya|khasmo\s+liya|خصمو\s+ليا|تخصم\s+ليا|خصم\s+ديال", low) and itype in ("lost_card", "stolen_card"):
        return "unrecognized_transaction"
    return itype


def clean_amount(val):
    if val is None:
        return None
    s = str(val).replace("DH", "").replace("dh", "").replace("MAD", "").replace("درهم", "").strip()
    if re.match(r"^\d{1,3}(\.\d{3})+$", s):
        s = s.replace(".", "")
    if re.match(r"^\d{1,3}(\.\d{3})+,\d+$", s):
        s = s.replace(".", "").replace(",", ".")
    return normalize_field("amount_mad", s)


def postprocess(raw_obj: dict, today: str, raw_text: str = "") -> dict:
    if not isinstance(raw_obj, dict):
        raw_obj = {}

    if raw_obj.get("out_of_scope") is True or raw_obj.get("status") == "out_of_scope":
        return {"status": "out_of_scope", "fields": {f: None for f in FIELDS}, "missing": [], "reply": str(raw_obj.get("reply") or "")}

    raw_fields = raw_obj.get("fields", {}) if isinstance(raw_obj.get("fields"), dict) else {}
    cleaned = {}
    for f in FIELDS:
        v = raw_fields.get(f)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a")):
            cleaned[f] = None
        elif f == "full_name":
            cleaned[f] = re.sub(r"^(?:أنا|انا|سميتي|الاسم\s+ديالي|ana|smiti|ism\s+dyali)\s+", "", str(v).strip(), flags=re.I).strip()
        elif f == "amount_mad":
            cleaned[f] = clean_amount(v)
        elif f == "card_last4":
            d = normalize_field(f, v)
            # Si Qwen a sorti un int comme 969 pour "0969"
            if d and len(d) < 4 and raw_text and d.zfill(4) in raw_text:
                d = d.zfill(4)
            cleaned[f] = d
        else:
            cleaned[f] = normalize_field(f, v)

    # 1) Correction confusions Darija sur incident_type
    cleaned["incident_type"] = fix_incident_type_darija(cleaned["incident_type"], raw_text)

    # 2) Dates absolues + relatives en Python + anti-hallucination
    py_date = extract_date_from_text(raw_text, today)
    if py_date is not None:
        cleaned["incident_date"] = py_date
    elif raw_text and not DATE_HINT_RE.search(raw_text):
        cleaned["incident_date"] = None

    # 3) Téléphone parlé Darija/AR/FR
    spoken_phone = extract_spoken_phone(raw_text)
    if spoken_phone is not None:
        cleaned["phone"] = spoken_phone

    # 4) Montant parlé Darija/AR/FR (uniquement pour types avec montant)
    if cleaned["incident_type"] in ("unrecognized_transaction", "failed_transfer"):
        spoken_amt = extract_spoken_amount(raw_text)
        if spoken_amt is not None:
            cleaned["amount_mad"] = spoken_amt

    # 5) Ville explicite dans le texte (prioritaire sur Qwen pour corriger فالقنيطرة / فمكناس)
    if raw_text:
        cleaned["city"] = find_city_in_text(raw_text)

    # 6) Validation stricte banking_schema.py
    errs = validate_fields({k: v for k, v in cleaned.items() if v is not None}, today)
    for bad_f in errs:
        cleaned[bad_f] = None

    # 7) Secours card_last4 si manqué
    if cleaned["card_last4"] is None and cleaned["incident_type"] in ("lost_card", "stolen_card", "card_swallowed_atm", "unrecognized_transaction"):
        cleaned["card_last4"] = find_card_last4_in_text(raw_text)

    # 8) Filtrage APPLICABLE_BY_TYPE + calcul déterministe missing/status
    itype = cleaned["incident_type"]
    if itype in APPLICABLE_BY_TYPE:
        allowed = set(APPLICABLE_BY_TYPE[itype])
        for f in FIELDS:
            if f not in allowed:
                cleaned[f] = None
        req = required_fields(itype)
    else:
        cleaned["incident_type"] = None
        req = REQUIRED_COMMON

    missing = [f for f in req if cleaned[f] is None]
    status = "complete" if (itype is not None and not missing) else "needs_clarification"
    return {"status": status, "fields": cleaned, "missing": missing, "reply": str(raw_obj.get("reply") or "")}
