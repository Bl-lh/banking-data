#!/usr/bin/env python3
"""Score an extraction agent on the banking incident task.

Usage:
  python3 evaluate.py --gold dev.jsonl --pred predictions.jsonl [--json report.json]

--gold  JSONL with {"id", "today", "scenario", "tags", "gold": {...}}   (dev.jsonl or test_gold.jsonl)
--pred  JSONL with one line per example:
        {"id": "...", "status": "...", "fields": {...}, "missing": [...]}
        or {"id": "...", "output": "<raw model text containing one JSON object>"}

Metrics (all in [0, 1], higher is better, except hallucination rate):
  field_accuracy      for every field the customer GAVE (gold not null): normalised value matches
  hallucination_rate  share of conversations where the agent INVENTED at least one value for a field
                      the customer did not give (gold null), including fields that do not apply
  status_accuracy     complete / needs_clarification / out_of_scope correct
  missing_f1          F1 of the list of fields the agent decides to ask about
  exact_match         whole example right (all fields, status, missing)
  format_valid_rate   share of predicted values that pass the format rules (CIN, phone, date...)
Score (0-100) = 100 * (0.45 field_accuracy + 0.20 (1 - hallucination_rate) + 0.15 status_accuracy + 0.20 missing_f1)
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from banking_schema import FIELDS, normalize_field, validate_fields


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_pred(rec):
    """Return (pred dict or None, parse_ok)."""
    if "output" in rec and "fields" not in rec:
        m = re.search(r"\{.*\}", str(rec["output"]), flags=re.S)
        if not m:
            return None, False
        try:
            rec = json.loads(m.group())
        except json.JSONDecodeError:
            return None, False
    if not isinstance(rec.get("fields"), dict):
        return None, False
    return rec, True


def score(gold_rows, pred_rows):
    preds = {r["id"]: r for r in pred_rows}
    per = []
    agg = dict(field_ok=0, field_n=0, hall=0, hall_n=0, status_ok=0, tp=0, fp=0, fn=0,
               valid_fields=0, pred_fields=0, exact=0, parse_fail=0, no_pred=0)
    per_field = {f: [0, 0] for f in FIELDS}

    for g in gold_rows:
        gold = g["gold"]
        rec = preds.get(g["id"])
        if rec is None:
            agg["no_pred"] += 1
            pred, ok = None, False
        else:
            pred, ok = parse_pred(rec)
            if not ok:
                agg["parse_fail"] += 1
        pf = (pred or {}).get("fields", {}) or {}

        ex_field_ok = ex_field_n = 0
        all_match = True
        ex_null_slots = ex_hall = 0
        for f in FIELDS:
            gv = normalize_field(f, gold["fields"].get(f))
            pv = normalize_field(f, pf.get(f)) if pred else None
            if gv is not None:
                agg["field_n"] += 1
                per_field[f][1] += 1
                ex_field_n += 1
                if pv == gv:
                    agg["field_ok"] += 1
                    per_field[f][0] += 1
                    ex_field_ok += 1
            else:
                ex_null_slots += 1
                if pv is not None:
                    ex_hall += 1
            if pv != gv:
                all_match = False

        if ex_null_slots:
            agg["hall_n"] += 1
            agg["hall"] += 1 if ex_hall else 0
        status_ok = bool(pred) and pred.get("status") == gold["status"]
        agg["status_ok"] += status_ok
        gm, pm = set(gold["missing"]), set((pred or {}).get("missing", []) or [])
        agg["tp"] += len(gm & pm)
        agg["fp"] += len(pm - gm)
        agg["fn"] += len(gm - pm)
        exact = all_match and status_ok and gm == pm
        agg["exact"] += exact

        nonnull = {f: v for f, v in pf.items() if v is not None and f in FIELDS} if pred else {}
        errs = validate_fields(nonnull, g["today"]) if nonnull else {}
        agg["pred_fields"] += len(nonnull)
        agg["valid_fields"] += len(nonnull) - len(errs)

        per.append(dict(id=g["id"], tags=g.get("tags", []), style=g.get("style"), exact=exact,
                        field_ok=ex_field_ok, field_n=ex_field_n))

    n = max(len(gold_rows), 1)
    p = agg["tp"] / (agg["tp"] + agg["fp"]) if agg["tp"] + agg["fp"] else (1.0 if agg["fn"] == 0 else 0.0)
    r = agg["tp"] / (agg["tp"] + agg["fn"]) if agg["tp"] + agg["fn"] else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    m = dict(
        n=len(gold_rows),
        field_accuracy=agg["field_ok"] / max(agg["field_n"], 1),
        hallucination_rate=agg["hall"] / max(agg["hall_n"], 1),
        status_accuracy=agg["status_ok"] / n,
        missing_f1=f1,
        exact_match=agg["exact"] / n,
        format_valid_rate=agg["valid_fields"] / agg["pred_fields"] if agg["pred_fields"] else 1.0,
        unparsable=agg["parse_fail"], no_prediction=agg["no_pred"],
    )
    m["score"] = 100 * (0.45 * m["field_accuracy"] + 0.20 * (1 - m["hallucination_rate"])
                        + 0.15 * m["status_accuracy"] + 0.20 * m["missing_f1"])
    m["per_field_accuracy"] = {f: (a / b if b else None) for f, (a, b) in per_field.items()}

    def breakdown(keyfn):
        groups = {}
        for e in per:
            for k in keyfn(e):
                g = groups.setdefault(k, [0, 0, 0, 0])
                g[0] += e["field_ok"]; g[1] += e["field_n"]; g[2] += e["exact"]; g[3] += 1
        return {k: dict(n=v[3], field_accuracy=(v[0] / v[1] if v[1] else None), exact_match=v[2] / v[3])
                for k, v in sorted(groups.items())}

    m["by_tag"] = breakdown(lambda e: e["tags"])
    m["by_style"] = breakdown(lambda e: [e["style"]])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    m = score(read_jsonl(a.gold), read_jsonl(a.pred))
    print(f"\nScore: {m['score']:.1f} / 100   (n={m['n']})")
    for k in ("field_accuracy", "hallucination_rate", "status_accuracy", "missing_f1", "exact_match", "format_valid_rate"):
        print(f"  {k:20s} {m[k]:.3f}")
    if m["unparsable"] or m["no_prediction"]:
        print(f"  unparsable outputs: {m['unparsable']}   missing predictions: {m['no_prediction']}")
    print("\nPer field accuracy:", {k: (round(v, 2) if v is not None else None) for k, v in m["per_field_accuracy"].items()})
    print("\nBy style:")
    for k, v in m["by_style"].items():
        print(f"  {k:10s} n={v['n']:4d} field_acc={v['field_accuracy']:.3f} exact={v['exact_match']:.3f}")
    print("\nBy hard case (tag):")
    for k, v in m["by_tag"].items():
        fa = "  n/a " if v["field_accuracy"] is None else f"{v['field_accuracy']:.3f}"
        print(f"  {k:20s} n={v['n']:4d} field_acc={fa} exact={v['exact_match']:.3f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
