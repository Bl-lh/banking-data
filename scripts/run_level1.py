import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from banking_schema import (
    APPLICABLE_BY_TYPE,
    FIELDS,
    REQUIRED_COMMON,
    normalize_field,
    required_fields,
    validate_fields,
)
from core.extractor import MODEL_ID, extract_batch

try:
    from core.postprocess import postprocess as external_postprocess
except ImportError:
    external_postprocess = None


def fallback_postprocess(raw_obj, today, raw_text=""):
    if not isinstance(raw_obj, dict):
        raw_obj = {}
    if raw_obj.get("out_of_scope") is True or raw_obj.get("status") == "out_of_scope":
        return {"status": "out_of_scope", "fields": {f: None for f in FIELDS}, "missing": [], "reply": ""}

    raw_fields = raw_obj.get("fields", {}) if isinstance(raw_obj.get("fields"), dict) else {}
    cleaned = {}
    for f in FIELDS:
        v = raw_fields.get(f)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a")):
            cleaned[f] = None
        elif f == "full_name":
            cleaned[f] = str(v).strip()
        elif f == "amount_mad":
            s = str(v).replace("DH", "").replace("dh", "").replace("MAD", "").replace("درهم", "").strip()
            if re.match(r"^\d{1,3}(\.\d{3})+$", s):
                s = s.replace(".", "")
            if re.match(r"^\d{1,3}(\.\d{3})+,\d+$", s):
                s = s.replace(".", "").replace(",", ".")
            cleaned[f] = normalize_field(f, s)
        else:
            cleaned[f] = normalize_field(f, v)

    errs = validate_fields({k: v for k, v in cleaned.items() if v is not None}, today)
    for bad_f in errs:
        cleaned[bad_f] = None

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
    return {"status": status, "fields": cleaned, "missing": missing, "reply": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "dev.jsonl"))
    ap.add_argument("--output", default="predictions_dev.jsonl")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pp = external_postprocess or fallback_postprocess
    print(f"Postprocess: {'postprocess.py' if external_postprocess else 'fallback'} | Model: {args.model}", flush=True)

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    t0 = time.time()
    out_rows = []
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i : i + args.batch_size]
        raw_preds = extract_batch(chunk, batch_size=args.batch_size, model_id=args.model)
        for r, raw in zip(chunk, raw_preds):
            raw_text = "\n".join(r["user_turns"]) if isinstance(r["user_turns"], list) else str(r["user_turns"])
            res = pp(raw, r["today"], raw_text=raw_text)
            out_rows.append({"id": r["id"], **res})
        done = min(i + args.batch_size, len(rows))
        dt_s = time.time() - t0
        print(f"  [{done}/{len(rows)}] {dt_s:.1f}s ({done / max(dt_s, 1e-3):.2f} ex/s)", flush=True)

    with open(args.output, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(out_rows)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
