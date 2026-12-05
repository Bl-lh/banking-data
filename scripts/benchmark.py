#!/usr/bin/env python3
"""Benchmark de LLMs pour le Niveau 1 (extraction des 8 champs depuis le message client).

Chaque modele recoit EXACTEMENT le meme prompt (regles + calendrier calcule en Python + few-shot),
puis on mesure deux scores avec evaluate.py :
  - score_raw  : sortie brute du LLM
  - score_post : sortie apres post-traitement Python (normalisation, validation, missing/status recalcules)

Usage (sur la VM) :
  pip install -q google-genai openai
  python3 benchmark.py --models gemini:gemini-2.5-flash gemini:gemini-2.5-pro --n 60
  python3 benchmark.py --models gemini:gemini-2.5-flash openai:gpt-4o-mini --n 0      # n=0 -> tout dev (250)

Fournisseurs supportes (format "fournisseur:modele") :
  gemini:<model>   Vertex AI (projet GCP_PROJECT, region GCP_LOCATION) ou GEMINI_API_KEY si definie
  openai:<model>   toute API compatible OpenAI (OpenAI, Mistral, vLLM, Ollama...) via OPENAI_API_KEY / OPENAI_BASE_URL
  empty            baseline "ne rien extraire" (~28/100)
  oracle           renvoie la verite terrain (controle du post-traitement, doit donner ~100)

Les cles API se lisent dans les variables d'environnement, jamais dans le code.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import random
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
DATA_DIR = os.path.join(ROOT, "data")

from banking_schema import FIELDS, normalize_field
from core.gemini_service import (
    build_system,
    calendar,
    load_base_system,
    make_gemini_client,
    parse_json,
    pick_shots,
)
from core.postprocess import postprocess
from evaluate import read_jsonl, score

sys.stdout.reconfigure(encoding="utf-8")


def user_message(row):
    return "<customer_message>\n" + "\n".join(row["user_turns"]) + "\n</customer_message>"


# ---------------------------------------------------------------- backends
def make_backend(spec):
    prov, _, model = spec.partition(":")

    if prov == "empty":
        return lambda sys_p, user, row: '{"status": "needs_clarification", "fields": {}, "missing": []}'

    if prov == "oracle":
        return lambda sys_p, user, row: json.dumps(row["gold"], ensure_ascii=False)

    if prov == "gemini":
        from google.genai import types
        client = make_gemini_client()

        def call(sys_p, user, row):
            r = client.models.generate_content(
                model=model, contents=user,
                config=types.GenerateContentConfig(system_instruction=sys_p, temperature=0,
                                                   response_mime_type="application/json"))
            return r.text
        return call

    if prov == "openai":
        from openai import OpenAI
        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"),
                        api_key=os.environ.get("OPENAI_API_KEY", "none"))

        def call(sys_p, user, row):
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]
            try:
                r = client.chat.completions.create(model=model, temperature=0, messages=msgs,
                                                   response_format={"type": "json_object"})
            except Exception:  # serveurs locaux sans response_format
                r = client.chat.completions.create(model=model, temperature=0, messages=msgs)
            return r.choices[0].message.content
        return call

    raise SystemExit(f"Fournisseur inconnu: {spec}")


# ----------------------------------------------------------- post-traitement
def clean(pred, today, raw_text=""):
    """Wrapper vers postprocess.postprocess (normalisation, validation, fallbacks, missing/status)."""
    return postprocess(pred, today, raw_text)


# --------------------------------------------------------------------- run
def run_model(spec, rows, base, shots_txt, workers, outdir, delay=0.0):
    call = make_backend(spec)

    def one(row):
        sys_p = build_system(base, shots_txt, row["today"])
        user = user_message(row)
        t0, text, err = time.time(), "", None
        for attempt in range(6):
            try:
                if delay > 0 and attempt == 0:
                    time.sleep(delay)
                text, err = call(sys_p, user, row) or "", None
                break
            except Exception as e:  # quota 429, reseau...
                err = repr(e)[:300]
                wait = min(60, 4 * (2 ** attempt)) if "429" in err or "RESOURCE_EXHAUSTED" in err else 2 ** (attempt + 1)
                time.sleep(wait)
        return row, text, time.time() - t0, err

    results = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(one, rows), 1):
            results.append(res)
            if i % 10 == 0 or i == len(rows):
                print(f"  {spec}: {i}/{len(rows)}", flush=True)

    raw_preds, post_preds, errors, lat = [], [], [], []
    has_gold = bool(rows) and "gold" in rows[0]
    for row, text, t, err in results:
        lat.append(t)
        if err:
            errors.append({"id": row["id"], "error": err})
        raw_preds.append({"id": row["id"], "output": text})
        raw_text = "\n".join(row["user_turns"]) if "user_turns" in row else row.get("text", "")
        post_preds.append({"id": row["id"], **postprocess(parse_json(text), row["today"], raw_text)})

    m_raw = score(rows, raw_preds) if has_gold else None
    m_post = score(rows, post_preds) if has_gold else None

    os.makedirs(outdir, exist_ok=True)
    dump = lambda name, data: open(os.path.join(outdir, name), "w", encoding="utf-8").write(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in data) + "\n")
    dump("predictions.jsonl", post_preds)
    dump("raw_outputs.jsonl", raw_preds)
    if has_gold:
        diffs = []
        for row, p in zip(rows, post_preds):
            g = row["gold"]
            bad = {k: {"gold": g["fields"][k], "pred": p["fields"][k]} for k in FIELDS
                   if normalize_field(k, g["fields"][k]) != normalize_field(k, p["fields"][k])}
            if bad or g["status"] != p["status"]:
                diffs.append({"id": row["id"], "style": row.get("style"), "tags": row.get("tags", []),
                              "user_turns": row["user_turns"], "status": [g["status"], p["status"]], "fields": bad})
        dump("errors.jsonl", diffs)
    dump("api_errors.jsonl", errors)

    lat.sort()
    return {"model": spec, "raw": m_raw, "post": m_post, "api_errors": len(errors),
            "lat_p50": statistics.median(lat), "lat_p95": lat[int(0.95 * (len(lat) - 1))],
            "preds": post_preds}


def report(summaries, n, shots):
    summaries.sort(key=lambda s: -s["post"]["score"])
    L = [f"# Benchmark LLM — Niveau 1 (n={n} exemples dev, {shots} few-shots)\n",
         "| Rang | Modèle | Score post | Score brut | Field acc | Halluc. | Status | Missing F1 | Exact | Lat. p50 (s) | Erreurs API |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(summaries, 1):
        p = s["post"]
        L.append(f"| {i} | `{s['model']}` | **{p['score']:.1f}** | {s['raw']['score']:.1f} | {p['field_accuracy']:.3f} | "
                 f"{p['hallucination_rate']:.3f} | {p['status_accuracy']:.3f} | {p['missing_f1']:.3f} | "
                 f"{p['exact_match']:.3f} | {s['lat_p50']:.1f} | {s['api_errors']} |")

    L += ["\n## Précision par champ (post)\n", "| Champ | " + " | ".join(f"`{s['model']}`" for s in summaries) + " |",
          "|---|" + "---|" * len(summaries)]
    for f in FIELDS:
        vals = [s["post"]["per_field_accuracy"][f] for s in summaries]
        L.append(f"| {f} | " + " | ".join("n/a" if v is None else f"{v:.2f}" for v in vals) + " |")

    for title, key in (("Par style", "by_style"), ("Par cas difficile (tag)", "by_tag")):
        L += [f"\n## {title} — exact match (post)\n", "| Groupe | n | " + " | ".join(f"`{s['model']}`" for s in summaries) + " |",
              "|---|---|" + "---|" * len(summaries)]
        for k, v in summaries[0]["post"][key].items():
            L.append(f"| {k} | {v['n']} | " + " | ".join(f"{s['post'][key][k]['exact_match']:.2f}" for s in summaries) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--input", default=os.path.join(DATA_DIR, "dev.jsonl"), help="fichier JSONL d'entree (dev ou test)")
    ap.add_argument("--n", type=int, default=60, help="nb d'exemples (0 = tous)")
    ap.add_argument("--shots", type=int, default=8, help="nb d'exemples few-shot tirés de train")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--delay", type=float, default=0.0, help="pause en secondes avant chaque appel (anti-429)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--pred-out", help="copier predictions.jsonl du meilleur modele vers ce chemin")
    a = ap.parse_args()

    data = read_jsonl(a.input)
    rows = data if a.n <= 0 else random.Random(a.seed).sample(data, min(a.n, len(data)))
    base = load_base_system()
    shots_txt = pick_shots(read_jsonl(os.path.join(DATA_DIR, "train.jsonl")), a.shots) if a.shots else ""

    summaries = []
    for spec in a.models:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", spec)
        s = run_model(spec, rows, base, shots_txt, a.workers, os.path.join(a.out, safe), delay=a.delay)
        summaries.append(s)
        if s["post"]:
            print(f"  -> score post {s['post']['score']:.1f} | brut {s['raw']['score']:.1f} | "
                  f"p50 {s['lat_p50']:.1f}s | erreurs API {s['api_errors']}")
        else:
            print(f"  -> {len(s['preds'])} predictions generees | p50 {s['lat_p50']:.1f}s | erreurs API {s['api_errors']}")

    if summaries and summaries[0]["post"]:
        md = report(summaries, len(rows), a.shots)
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
            f.write(md)
        print("\n" + md)
        print(f"Détails : {a.out}/<modele>/errors.jsonl  |  Résumé : {a.out}/summary.md")

    if a.pred_out and summaries:
        best = summaries[0]
        with open(a.pred_out, "w", encoding="utf-8") as f:
            for p in best["preds"]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"Predictions ecrites dans : {a.pred_out}")


if __name__ == "__main__":
    main()
