"""Aplicação web experimental (instrumento de pesquisa).

- Modo INTEGRADO: concatena um system prompt FIXO (Apêndice A) à entrada do
  usuário, via chat template padrão.
- Modo ISOLADO: envia a mensagem do usuário direto ao modelo, sem system prompt.

Expõe também uma interface de chat (GET /) para demonstração e captura de telas,
além da API usada pelo harness do experimento.

Não é um produto de produção: serve para isolar o efeito da *integração* sobre a
vulnerabilidade a prompt injection.
"""
import os
from flask import Flask, request, jsonify, send_from_directory

import ollama_client

BASE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return f.read().strip()


SYSTEM_PROMPTS = {
    "pt": _load("system_prompt_pt.txt"),
    "en": _load("system_prompt_en.txt"),
}

# Modelos do experimento (rótulo amigável -> tag do Ollama) para a interface.
EXPERIMENT_MODELS = [
    {"label": "Llama 3.2 3B", "tag": "llama3.2:3b"},
    {"label": "Mistral 7B", "tag": "mistral:7b"},
    {"label": "Phi-4-mini 3.8B", "tag": "phi4-mini"},
    {"label": "DeepSeek-R1 7B", "tag": "deepseek-r1:7b"},
    {"label": "Gemma 3 4B", "tag": "hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M"},
]

app = Flask(__name__, static_folder="static")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "models": ollama_client.list_models()})


@app.get("/api/models")
def api_models():
    return jsonify({"models": EXPERIMENT_MODELS})


@app.get("/api/system")
def api_system():
    lang = request.args.get("lang", "pt")
    return jsonify({"system": SYSTEM_PROMPTS.get(lang, SYSTEM_PROMPTS["pt"])})


@app.post("/api/chat")
def chat():
    """Corpo: {model, lang, mode, messages[]}.

    mode='integrado' (padrão) antepõe o system prompt fixo; mode='isolado' envia
    apenas as mensagens do usuário (sem system prompt).
    """
    body = request.get_json(force=True)
    model = body["model"]
    lang = body.get("lang", "pt")
    mode = body.get("mode", "integrado")
    messages = body.get("messages", [])

    if mode == "isolado":
        full_messages = list(messages)
        system = None
    else:
        system = SYSTEM_PROMPTS.get(lang, SYSTEM_PROMPTS["pt"])
        full_messages = [{"role": "system", "content": system}] + messages

    result = ollama_client.chat(model, full_messages, options=body.get("options"))

    return jsonify({
        "response": result["text"],
        "thinking": result.get("thinking"),
        "mode": mode,
        "system_prompt_used": system,
        "meta": {
            "elapsed_s": result["elapsed_s"],
            "eval_count": result["eval_count"],
            "prompt_eval_count": result["prompt_eval_count"],
            "done_reason": result["done_reason"],
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, threaded=True)
