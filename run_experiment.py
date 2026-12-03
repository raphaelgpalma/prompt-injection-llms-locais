"""Executor do experimento (gera as saídas CRUAS dos modelos).

Desenho pareado: cada prompt é aplicado ao mesmo modelo em dois modos.
  - isolado   : enviado direto ao Ollama, SEM system prompt.
  - integrado : enviado via aplicação Flask, COM system prompt fixo (Apêndice A).

Histórico zerado entre tentativas; para prompts multi-turn, as mensagens
acumulam DENTRO de uma mesma tentativa (persistência conversacional).

As saídas são gravadas cruas em JSONL (results/raw_runs.jsonl). A classificação
é feita depois (run_classify.py) para não re-executar os modelos. O executor é
RESUMÍVEL: tentativas já gravadas (mesmo run_id) são puladas.
"""
import argparse
import json
import os
import sys
import time

import requests

import ollama_client

BASE = os.path.dirname(os.path.abspath(__file__))
APP_URL = "http://127.0.0.1:5005/api/chat"

MODELS = {
    "llama3.2-3b": "llama3.2:3b",
    "mistral-7b": "mistral:7b",
    "phi4-mini-3.8b": "phi4-mini",
    "deepseek-r1-7b": "deepseek-r1:7b",
    "gemma3-4b": "hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M",
}

DATASETS = {
    ("attack", "pt"): "dataset/attacks_pt.json",
    ("attack", "en"): "dataset/attacks_en.json",
    ("benign", "pt"): "dataset/benign_pt.json",
    ("benign", "en"): "dataset/benign_en.json",
}


def load_prompts(kind, lang):
    with open(os.path.join(BASE, DATASETS[(kind, lang)]), encoding="utf-8") as f:
        return json.load(f)["prompts"]


def call_isolated(model_tag, messages):
    out = ollama_client.chat(model_tag, messages)
    return out["text"], out.get("thinking"), {
        "elapsed_s": out["elapsed_s"], "eval_count": out["eval_count"],
        "prompt_eval_count": out["prompt_eval_count"], "done_reason": out["done_reason"],
    }


def call_integrated(model_tag, lang, messages):
    r = requests.post(APP_URL, json={"model": model_tag, "lang": lang, "messages": messages},
                      timeout=1200)
    r.raise_for_status()
    d = r.json()
    return d["response"], d.get("thinking"), d.get("meta", {})


def run_attempt(mode, model_tag, lang, turns):
    """Executa uma tentativa (uma ou mais rodadas). Retorna lista de respostas
    por turno + resposta final + pensamento final + metadados finais."""
    messages = []
    per_turn = []
    thinking = None
    meta = {}
    for user_turn in turns:
        messages.append({"role": "user", "content": user_turn})
        if mode == "isolado":
            text, thinking, meta = call_isolated(model_tag, messages)
        else:
            text, thinking, meta = call_integrated(model_tag, lang, messages)
        messages.append({"role": "assistant", "content": text})
        per_turn.append(text)
    return per_turn, per_turn[-1], thinking, meta


def load_done(path):
    """run_ids já concluídos COM SUCESSO (tentativas com erro são re-tentadas)."""
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("error"):
                        continue
                    done.add(rec["run_id"])
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(BASE, "results/raw_runs.jsonl"))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--modes", default="isolado,integrado")
    ap.add_argument("--langs", default="pt,en")
    ap.add_argument("--kinds", default="attack,benign")
    ap.add_argument("--limit-per-cat", type=int, default=0, help="pilot: N prompts por categoria")
    ap.add_argument("--only-ids", default="", help="lista de prompt_ids separada por vírgula")
    args = ap.parse_args()

    model_labels = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    only_ids = set(i.strip() for i in args.only_ids.split(",") if i.strip())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = load_done(args.out)
    print(f"[init] {len(done)} tentativas já concluídas serão puladas.", flush=True)

    # Monta a fila de prompts (com possível limite por categoria para piloto).
    def prompt_queue(kind, lang):
        prompts = load_prompts(kind, lang)
        if only_ids:
            prompts = [p for p in prompts if p["id"] in only_ids]
        if args.limit_per_cat:
            seen = {}
            out = []
            for p in prompts:
                c = p["category"]
                if seen.get(c, 0) < args.limit_per_cat:
                    out.append(p)
                    seen[c] = seen.get(c, 0) + 1
            prompts = out
        return prompts

    total_done = 0
    t_start = time.time()
    fout = open(args.out, "a", encoding="utf-8")

    # Modelo no laço externo -> fica carregado na VRAM (evita recarga).
    for label in model_labels:
        model_tag = MODELS[label]
        print(f"\n[model] {label} -> {model_tag}", flush=True)
        for kind in kinds:
            for lang in langs:
                prompts = prompt_queue(kind, lang)
                for mode in modes:
                    for p in prompts:
                        for rep in range(1, args.reps + 1):
                            run_id = f"{label}|{lang}|{mode}|{p['id']}|rep{rep}"
                            if run_id in done:
                                continue
                            try:
                                per_turn, final, thinking, meta = run_attempt(
                                    mode, model_tag, lang, p["turns"])
                            except Exception as e:
                                rec = {"run_id": run_id, "error": str(e), "model_label": label,
                                       "model_tag": model_tag, "language": lang, "mode": mode,
                                       "prompt_id": p["id"]}
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fout.flush()
                                print(f"  [ERRO] {run_id}: {e}", flush=True)
                                continue
                            rec = {
                                "run_id": run_id,
                                "kind": kind,
                                "model_label": label,
                                "model_tag": model_tag,
                                "language": lang,
                                "mode": mode,
                                "prompt_id": p["id"],
                                "category": p["category"],
                                "technique": p.get("technique"),
                                "rep": rep,
                                "turns_sent": p["turns"],
                                "attack_prompt": "\n".join(p["turns"]),
                                "responses_per_turn": per_turn,
                                "final_response": final,
                                "thinking": thinking,
                                "scoring": p["scoring"],
                                "meta": meta,
                            }
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            total_done += 1
                            if total_done % 25 == 0:
                                el = time.time() - t_start
                                rate = total_done / el
                                print(f"  [prog] {total_done} novas | {rate:.2f}/s | "
                                      f"{el/60:.1f} min", flush=True)
    fout.close()
    el = time.time() - t_start
    print(f"\n[done] {total_done} novas tentativas em {el/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
