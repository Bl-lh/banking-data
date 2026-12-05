"""Banking incident declaration: the schema, validation rules and normalisation.

Shared by the data generator and the evaluation script. Standard library only.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata

FIELDS = ["full_name", "cin", "phone", "incident_type", "incident_date",
          "amount_mad", "card_last4", "city"]

INCIDENT_TYPES = ["lost_card", "stolen_card", "card_swallowed_atm",
                  "unrecognized_transaction", "failed_transfer"]

STATUSES = ["complete", "needs_clarification", "out_of_scope"]

CITIES = ["Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir",
          "Oujda", "Meknès", "Tétouan", "Kénitra"]

# surface form (casefolded) -> canonical city
CITY_ALIASES = {
    "casablanca": "Casablanca", "casa": "Casablanca", "lbida": "Casablanca",
    "dar lbida": "Casablanca", "الدار البيضاء": "Casablanca", "دار البيضاء": "Casablanca",
    "البيضاء": "Casablanca",
    "rabat": "Rabat", "الرباط": "Rabat",
    "marrakech": "Marrakech", "marrakesh": "Marrakech", "kech": "Marrakech", "مراكش": "Marrakech",
    "fès": "Fès", "fes": "Fès", "fez": "Fès", "فاس": "Fès",
    "tanger": "Tanger", "tanja": "Tanger", "طنجة": "Tanger",
    "agadir": "Agadir", "أكادير": "Agadir", "اكادير": "Agadir",
    "oujda": "Oujda", "وجدة": "Oujda",
    "meknès": "Meknès", "meknes": "Meknès", "مكناس": "Meknès",
    "tétouan": "Tétouan", "tetouan": "Tétouan", "titwan": "Tétouan", "تطوان": "Tétouan",
    "kénitra": "Kénitra", "kenitra": "Kénitra", "القنيطرة": "Kénitra",
}

REQUIRED_COMMON = ["full_name", "cin", "phone", "incident_type", "incident_date"]

# type-specific required fields, on top of REQUIRED_COMMON
REQUIRED_BY_TYPE = {
    "lost_card": ["card_last4"],
    "stolen_card": ["card_last4"],
    "card_swallowed_atm": ["card_last4", "city"],
    "unrecognized_transaction": ["card_last4", "amount_mad"],
    "failed_transfer": ["amount_mad"],
}

# fields that may be non-null for a type (all others must be null)
APPLICABLE_BY_TYPE = {
    "lost_card": ["full_name", "cin", "phone", "incident_type", "incident_date", "card_last4", "city"],
    "stolen_card": ["full_name", "cin", "phone", "incident_type", "incident_date", "card_last4", "city"],
    "card_swallowed_atm": ["full_name", "cin", "phone", "incident_type", "incident_date", "card_last4", "city"],
    "unrecognized_transaction": ["full_name", "cin", "phone", "incident_type", "incident_date",
                                 "amount_mad", "card_last4", "city"],
    "failed_transfer": ["full_name", "cin", "phone", "incident_type", "incident_date", "amount_mad", "city"],
}


def required_fields(incident_type):
    return REQUIRED_COMMON + REQUIRED_BY_TYPE.get(incident_type, [])


# ----------------------------------------------------------------- normalisation
_TASHKEEL = re.compile("[ً-ٰٟـ]")


def norm_name(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = _TASHKEEL.sub("", s)
    return re.sub(r"\s+", " ", s).strip().casefold()


def norm_cin(s):
    return re.sub(r"\s+", "", str(s)).upper()


def norm_phone(s):
    d = re.sub(r"\D", "", str(s))
    if d.startswith("00212"):
        d = "0" + d[5:]
    elif d.startswith("212"):
        d = "0" + d[3:]
    return d


def norm_date(s):
    return str(s).strip()[:10]


def norm_amount(x):
    try:
        return round(float(str(x).replace(",", ".").replace(" ", "")), 2)
    except ValueError:
        return None


def norm_last4(s):
    return re.sub(r"\D", "", str(s))


def norm_city(s):
    k = re.sub(r"\s+", " ", str(s)).strip().casefold()
    return CITY_ALIASES.get(k, k)


def norm_type(s):
    return str(s).strip().lower()


NORMALIZERS = {
    "full_name": norm_name, "cin": norm_cin, "phone": norm_phone,
    "incident_type": norm_type, "incident_date": norm_date,
    "amount_mad": norm_amount, "card_last4": norm_last4, "city": norm_city,
}


def normalize_field(field, value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return NORMALIZERS[field](value)


# ------------------------------------------------------------------- validation
_CIN = re.compile(r"^[A-Z]{1,2}\d{5,6}$")
_PHONE = re.compile(r"^0[67]\d{8}$")
_LAST4 = re.compile(r"^\d{4}$")
_NAME = re.compile(r"^[A-Za-zÀ-ſ؀-ۿ' \-]{2,60}$")


def validate_fields(fields, today):
    """Return {field: error} for every non-null field that breaks a rule."""
    errors = {}
    for f, v in fields.items():
        if v is None:
            continue
        n = normalize_field(f, v)
        if f == "cin" and not _CIN.match(n):
            errors[f] = "CIN must be 1-2 letters + 5-6 digits"
        elif f == "phone" and not _PHONE.match(n):
            errors[f] = "phone must be a Moroccan mobile (06/07 + 8 digits)"
        elif f == "card_last4" and not _LAST4.match(n):
            errors[f] = "card_last4 must be 4 digits"
        elif f == "full_name" and not _NAME.match(str(v).strip()):
            errors[f] = "invalid name"
        elif f == "incident_type" and n not in INCIDENT_TYPES:
            errors[f] = "unknown incident_type"
        elif f == "city" and n not in CITIES:
            errors[f] = "unknown city"
        elif f == "amount_mad" and (n is None or not (0 < n <= 1_000_000)):
            errors[f] = "amount must be between 0 and 1,000,000"
        elif f == "incident_date":
            try:
                d = dt.date.fromisoformat(n)
                t = dt.date.fromisoformat(today)
                if d > t or (t - d).days > 365:
                    errors[f] = "date must be in the past 365 days"
            except ValueError:
                errors[f] = "date must be ISO YYYY-MM-DD"
    return errors


def json_schema():
    """JSON schema for the expected agent output."""
    return {
        "type": "object",
        "required": ["status", "fields", "missing"],
        "properties": {
            "status": {"enum": STATUSES},
            "fields": {
                "type": "object",
                "properties": {
                    "full_name": {"type": ["string", "null"]},
                    "cin": {"type": ["string", "null"], "pattern": "^[A-Z]{1,2}[0-9]{5,6}$"},
                    "phone": {"type": ["string", "null"], "pattern": "^0[67][0-9]{8}$"},
                    "incident_type": {"enum": INCIDENT_TYPES + [None]},
                    "incident_date": {"type": ["string", "null"], "format": "date"},
                    "amount_mad": {"type": ["number", "null"]},
                    "card_last4": {"type": ["string", "null"], "pattern": "^[0-9]{4}$"},
                    "city": {"enum": CITIES + [None]},
                },
            },
            "missing": {"type": "array", "items": {"enum": FIELDS}},
            "reply": {"type": "string"},
        },
    }
