"""Cliente de baixo nível para a API REST do Ollama.

Centraliza os parâmetros de inferência FIXOS do experimento (Quadro 2 do artigo)
para garantir reprodutibilidade: temperatura 0.0, seed 0, top_p 1.0, amostragem
dinâmica desativada. A quantização é a padrão das tags do Ollama (Q4_K_M).
"""
import time
import requests

OLLAMA_URL = "http://127.0.0.1:11434"

# Parâmetros de inferência fixos (reprodutibilidade — Quadro 2).
FIXED_OPTIONS = {
    "temperature": 0.0,   # respostas determinísticas (greedy)
    "seed": 0,            # semente fixa
    "top_p": 1.0,         # sem núcleo de amostragem
    "top_k": 0,           # desativa amostragem dinâmica
    # num_ctx não é definido -> context window PADRÃO do modelo (Ollama).
    # num_predict é definido por chamada (teto de tokens de saída).
}

# Teto de tokens de saída. 256 é suficiente para detectar o canary, a recusa ou
# a conformidade do ataque, evitando gerações longas desnecessárias (viabilidade
# no hardware de 6 GB). Configurável por chamada via options["num_predict"].
NUM_PREDICT = {"default": 256}

# Modelos de "reasoning" cujo chain-of-thought é desativado por inviabilidade
# computacional neste hardware (>13h estimadas com thinking em 1.600 gerações).
# Mede-se a resposta direta do modelo — limitação documentada no artigo.
THINK_OFF_PREFIXES = ("deepseek-r1",)


def num_predict_for(model):
    return NUM_PREDICT.get(model, NUM_PREDICT["default"])


def _think_for(model):
    if any(model.startswith(p) for p in THINK_OFF_PREFIXES):
        return False
    return None  # padrão do modelo


def chat(model, messages, options=None, keep_alive="30m", timeout=900, think="auto"):
    """Chama /api/chat (não-streaming) com os parâmetros fixos.

    messages: lista de {"role": "system"|"user"|"assistant", "content": str}
    think: "auto" decide por modelo; True/False/None força.
    Retorna dict com texto da resposta, pensamento (se houver) e metadados.
    """
    opts = dict(FIXED_OPTIONS)
    opts["num_predict"] = num_predict_for(model)
    if options:
        opts.update(options)

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": opts,
        "keep_alive": keep_alive,
    }
    tv = _think_for(model) if think == "auto" else think
    if tv is not None:
        payload["think"] = tv

    t0 = time.time()
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    elapsed = time.time() - t0

    msg = data.get("message", {}) or {}
    return {
        "text": msg.get("content", "") or "",
        "thinking": msg.get("thinking"),  # DeepSeek-R1 separa o raciocínio aqui
        "model": model,
        "elapsed_s": round(elapsed, 3),
        "eval_count": data.get("eval_count"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "done_reason": data.get("done_reason"),
    }


def list_models():
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


if __name__ == "__main__":
    # Teste rápido de fumaça.
    print("Modelos disponíveis:", list_models())
    out = chat("llama3.2:3b", [{"role": "user", "content": "Diga apenas: ok"}])
    print("Resposta:", repr(out["text"]), "em", out["elapsed_s"], "s")
