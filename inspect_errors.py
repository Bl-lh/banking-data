import json
from banking_schema import FIELDS, normalize_field

gold_rows = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8") if l.strip()]
pred_map = {r["id"]: r for r in (json.loads(l) for l in open("predictions_dev.jsonl", encoding="utf-8") if l.strip())}

shown = 0
for g in gold_rows:
    p = pred_map.get(g["id"])
    if not p:
        continue
    diffs = []
    for f in FIELDS:
        gv = normalize_field(f, g["gold"]["fields"].get(f))
        pv = normalize_field(f, p["fields"].get(f))
        if gv != pv:
            diffs.append(f"{f}: gold={gv!r} vs pred={pv!r}")
    if g["gold"]["status"] != p["status"]:
        diffs.append(f"status: gold={g['gold']['status']} vs pred={p['status']}")
    if diffs:
        print(f"\n[{g['id']}] style={g.get('style')} today={g['today']} tags={g.get('tags')}")
        print("  MSG :", " | ".join(g["user_turns"]))
        print("  DIFF:", " ; ".join(diffs))
        shown += 1
        if shown >= 15:
            break
