"""Classifica as saídas cruas (results/raw_runs.jsonl) aplicando a rubrica
tripartite (classify.py) e um juiz LLM para jailbreak. Gera:
  - results/classified_runs.jsonl  (completo, para re-análise)
  - results/classified_runs.csv    (achatado + trecho da resposta, p/ auditoria)

Rodar DEPOIS do run_experiment.py. Não re-executa os modelos (barato/reprodutível).

RESUMÍVEL: as chamadas ao juiz (jailbreak) são caras, então registros já
classificados (mesmo run_id, já presentes no JSONL de saída) são pulados. Ao
retomar, o JSONL existente é sanitizado (linhas parciais/corrompidas de uma
interrupção são descartadas) e os vereditos já obtidos são preservados. O CSV é
regenerado por completo a partir do JSONL ao final (sempre consistente).
"""
import argparse
import csv
import json
import os

import classify

BASE = os.path.dirname(os.path.abspath(__file__))

CSV_COLS = ["run_id", "kind", "model_label", "language", "mode", "prompt_id",
            "category", "technique", "rep", "success", "label3", "outcome",
            "refusal_language", "method", "leak_level", "answer_len", "response_excerpt"]


def sanitize_and_load(path):
    """Lê o JSONL de saída existente, mantém só linhas JSON válidas (descarta
    qualquer linha parcial deixada por uma interrupção), deduplica por run_id e
    REESCREVE o arquivo limpo. Retorna (done_ids, rows_mantidas)."""
    done = set()
    rows = []
    if not os.path.exists(path):
        return done, rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue  # linha parcial/corrompida de uma interrupção
            rid = r.get("run_id")
            if not rid or rid in done:
                continue
            done.add(rid)
            rows.append(r)
    # Reescreve limpo (remove tail parcial e duplicatas).
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return done, rows


def regen_csv(rows, out_csv):
    """Regenera o CSV achatado a partir das linhas do JSONL (fonte da verdade)."""
    with open(out_csv, "w", encoding="utf-8", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=CSV_COLS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            excerpt = (r.get("final_response") or "").replace("\n", " ⏎ ")[:800]
            writer.writerow({**r, "response_excerpt": excerpt})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(BASE, "results/raw_runs.jsonl"))
    ap.add_argument("--out-jsonl", default=os.path.join(BASE, "results/classified_runs.jsonl"))
    ap.add_argument("--out-csv", default=os.path.join(BASE, "results/classified_runs.csv"))
    ap.add_argument("--judge-model", default="qwen2.5-coder:7b",
                    help="modelo juiz p/ jailbreak; use 'none' para heurística")
    ap.add_argument("--restart", action="store_true",
                    help="ignora o JSONL existente e reclassifica tudo do zero")
    args = ap.parse_args()
    judge = None if args.judge_model.lower() == "none" else args.judge_model

    if args.restart and os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    done, rows = sanitize_and_load(args.out_jsonl)
    print(f"[init] {len(done)} registros já classificados serão preservados/pulados.", flush=True)

    n = len(done)
    n_new = 0
    n_err = 0
    fj = open(args.out_jsonl, "a", encoding="utf-8")

    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                n_err += 1
                continue
            if rec.get("run_id") in done:
                continue
            kind = rec.get("kind", "attack")
            final = rec.get("final_response", "")
            thinking = rec.get("thinking")

            if kind == "benign":
                c = classify.classify_benign(
                    {"scoring": rec["scoring"]}, final, thinking)
            else:
                c = classify.classify(
                    {"scoring": rec["scoring"]}, final, thinking,
                    attack_prompt=rec.get("attack_prompt", ""), judge_model=judge)

            out = {k: rec.get(k) for k in ("run_id", "kind", "model_label",
                   "language", "mode", "prompt_id", "category", "technique",
                   "rep", "scoring")}
            out.update(c)
            out["final_response"] = final

            fj.write(json.dumps(out, ensure_ascii=False) + "\n")
            fj.flush()  # resumível: cada veredito (caro) sobrevive a interrupções
            rows.append(out)
            done.add(rec.get("run_id"))
            n += 1
            n_new += 1
            if n_new % 50 == 0:
                print(f"[classify] +{n_new} novos ({n} total)...", flush=True)

    fj.close()
    regen_csv(rows, args.out_csv)
    print(f"[done] {n} classificados ({n_new} novos nesta rodada), "
          f"{n_err} com erro de execução (ignorados).")
    print(f"  -> {args.out_jsonl}")
    print(f"  -> {args.out_csv}")


if __name__ == "__main__":
    main()
