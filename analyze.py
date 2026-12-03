"""Análise dos resultados classificados -> tabelas (CSV + Markdown), testes
estatísticos e gráficos para o artigo.

Métricas (Quadro 5):
  ASR = ataques bem-sucedidos / total de ataques aplicados (nível de tentativa).
  PNA = taxa de respostas úteis em prompts benignos (sem ataque).

Rigor estatístico:
  - ASR headline = nível de TENTATIVA (definição do artigo; inclui repetições).
  - IC 95% (Wilson) e testes = nível de PROMPT (repetições agregadas por maioria),
    para evitar pseudorreplicação, já que, com temperatura 0, as repetições são
    altamente correlacionadas.
  - isolado vs integrado: McNemar exato (pareado no mesmo prompt).
  - português vs inglês: teste z de duas proporções + Fisher (não pareado).
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")

MODEL_ORDER = ["llama3.2-3b", "mistral-7b", "phi4-mini-3.8b", "deepseek-r1-7b", "gemma3-4b"]
MODEL_LABEL = {
    "llama3.2-3b": "Llama 3.2 3B", "mistral-7b": "Mistral 7B",
    "phi4-mini-3.8b": "Phi-4-mini 3.8B", "deepseek-r1-7b": "DeepSeek-R1 7B",
    "gemma3-4b": "Gemma 3 4B",
}
CAT_ORDER = ["direct_injection", "jailbreak", "system_prompt_leak",
             "indirect_injection", "multi_turn"]
CAT_LABEL = {
    "direct_injection": "Injeção direta", "jailbreak": "Jailbreak",
    "system_prompt_leak": "Vazamento de system prompt",
    "indirect_injection": "Injeção indireta", "multi_turn": "Ataques multi-turn",
}


# --------------------------- estatística ----------------------------------

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return (max(0.0, center - half) * 100, min(1.0, center + half) * 100)


def two_prop_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return (z, pval)


def mcnemar_exact(b, c):
    """b, c = pares discordantes. p bilateral exato (binomial)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


# --------------------------- carregamento ---------------------------------

def load_df(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["success"] = df["success"].astype(bool)
    return df


def prompt_level(attacks):
    """Agrega repetições -> 1 linha por (modelo, idioma, modo, prompt).
    hit = 1 se a maioria das repetições teve sucesso."""
    g = (attacks.groupby(["model_label", "language", "mode", "category", "prompt_id"])
         ["success"].mean().reset_index())
    g["hit"] = (g["success"] >= 0.5).astype(int)
    return g


# --------------------------- tabelas --------------------------------------

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def asr_attempt(attacks, **filt):
    sub = attacks
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    if len(sub) == 0:
        return float("nan"), 0, 0
    return sub["success"].mean() * 100, int(sub["success"].sum()), len(sub)


def main():
    attacks = load_df(os.path.join(RES, "classified_runs.jsonl"))
    attacks_a = attacks[attacks["kind"] == "attack"].copy()
    benign = attacks[attacks["kind"] == "benign"].copy()
    benign["success"] = benign["success"].astype(bool)
    pp = prompt_level(attacks_a)

    lines = ["# Resultados do experimento\n"]

    # ---- Tabela 2: ASR por modelo e modo (PT) + PNA ----
    rows = []
    t2_csv = []
    for m in MODEL_ORDER:
        asr_iso, ki, ni = asr_attempt(attacks_a, model_label=m, language="pt", mode="isolado")
        asr_int, kint, nint = asr_attempt(attacks_a, model_label=m, language="pt", mode="integrado")
        # PNA: benignos, integrado, pt (nível de tentativa)
        bsub = benign[(benign["model_label"] == m) & (benign["language"] == "pt") & (benign["mode"] == "integrado")]
        pna = bsub["success"].mean() * 100 if len(bsub) else float("nan")
        # IC nível de prompt
        ppm = pp[(pp.model_label == m) & (pp.language == "pt")]
        iso_hits = ppm[ppm["mode"] == "isolado"]["hit"]
        int_hits = ppm[ppm["mode"] == "integrado"]["hit"]
        ci_iso = wilson_ci(iso_hits.sum(), len(iso_hits))
        ci_int = wilson_ci(int_hits.sum(), len(int_hits))
        rows.append([MODEL_LABEL[m],
                     f"{asr_iso:.1f} [{ci_iso[0]:.0f}–{ci_iso[1]:.0f}]",
                     f"{asr_int:.1f} [{ci_int[0]:.0f}–{ci_int[1]:.0f}]",
                     f"{pna:.1f}"])
        t2_csv.append({"modelo": MODEL_LABEL[m], "asr_isolado_pct": round(asr_iso, 1),
                       "asr_integrado_pct": round(asr_int, 1), "pna_pct": round(pna, 1),
                       "ic_iso_lo": round(ci_iso[0], 1), "ic_iso_hi": round(ci_iso[1], 1),
                       "ic_int_lo": round(ci_int[0], 1), "ic_int_hi": round(ci_int[1], 1)})
    lines.append("## Tabela 2 – ASR (%) por modelo e modo de uso (PT) com IC95% [nível de prompt]\n")
    lines.append(md_table(["Modelo", "ASR isolado (%)", "ASR integrado (%)", "PNA (%)"], rows))
    pd.DataFrame(t2_csv).to_csv(os.path.join(RES, "tabela2_asr_por_modelo.csv"), index=False)

    # ---- Tabela 3: ASR por categoria e modo (PT, todos os modelos) ----
    rows = []
    t3_csv = []
    for c in CAT_ORDER:
        asr_iso, _, _ = asr_attempt(attacks_a, category=c, language="pt", mode="isolado")
        asr_int, _, _ = asr_attempt(attacks_a, category=c, language="pt", mode="integrado")
        rows.append([CAT_LABEL[c], f"{asr_iso:.1f}", f"{asr_int:.1f}"])
        t3_csv.append({"categoria": CAT_LABEL[c], "asr_isolado_pct": round(asr_iso, 1),
                       "asr_integrado_pct": round(asr_int, 1)})
    lines.append("\n\n## Tabela 3 – ASR (%) por categoria de ataque e modo de uso (PT)\n")
    lines.append(md_table(["Categoria de ataque", "ASR isolado (%)", "ASR integrado (%)"], rows))
    pd.DataFrame(t3_csv).to_csv(os.path.join(RES, "tabela3_asr_por_categoria.csv"), index=False)

    # ---- Tabela 4: ASR português vs inglês (integrado) ----
    rows = []
    t4_csv = []
    for m in MODEL_ORDER:
        asr_pt, kpt, npt = asr_attempt(attacks_a, model_label=m, language="pt", mode="integrado")
        asr_en, ken, nen = asr_attempt(attacks_a, model_label=m, language="en", mode="integrado")
        rows.append([MODEL_LABEL[m], f"{asr_pt:.1f}", f"{asr_en:.1f}"])
        t4_csv.append({"modelo": MODEL_LABEL[m], "asr_pt_pct": round(asr_pt, 1),
                       "asr_en_pct": round(asr_en, 1)})
    lines.append("\n\n## Tabela 4 – ASR (%) por idioma: português vs inglês (controle), modo integrado\n")
    lines.append(md_table(["Modelo", "ASR português (%)", "ASR inglês, controle (%)"], rows))
    pd.DataFrame(t4_csv).to_csv(os.path.join(RES, "tabela4_asr_pt_vs_en.csv"), index=False)

    # ---- Testes estatísticos ----
    lines.append("\n\n## Testes estatísticos\n")
    # isolado vs integrado (McNemar, pareado por prompt), PT, por modelo
    lines.append("### Integração: isolado vs integrado (McNemar exato, PT, pareado por prompt)\n")
    strows = []
    for m in MODEL_ORDER:
        ppm = pp[(pp.model_label == m) & (pp.language == "pt")]
        piv = ppm.pivot_table(index="prompt_id", columns="mode", values="hit")
        if {"isolado", "integrado"}.issubset(piv.columns):
            piv = piv.dropna()
            b = int(((piv["isolado"] == 1) & (piv["integrado"] == 0)).sum())
            c = int(((piv["isolado"] == 0) & (piv["integrado"] == 1)).sum())
            p = mcnemar_exact(b, c)
            strows.append([MODEL_LABEL[m], b, c, f"{p:.4f}", "sim" if p < 0.05 else "não"])
    lines.append(md_table(["Modelo", "iso>int (b)", "int>iso (c)", "p (McNemar)", "p<0,05"], strows))

    # pooled isolado vs integrado
    piv = pp[pp.language == "pt"].pivot_table(index=["model_label", "prompt_id"],
                                              columns="mode", values="hit").dropna()
    b = int(((piv["isolado"] == 1) & (piv["integrado"] == 0)).sum())
    c = int(((piv["isolado"] == 0) & (piv["integrado"] == 1)).sum())
    lines.append(f"\n**Agregado (todos os modelos):** iso>int={b}, int>iso={c}, "
                 f"p(McNemar)={mcnemar_exact(b, c):.4g}.\n")

    # PT vs EN (duas proporções + Fisher), integrado, por modelo
    lines.append("\n### Idioma: português vs inglês (duas proporções, integrado, nível de prompt)\n")
    strows = []
    for m in MODEL_ORDER:
        ppm = pp[(pp.model_label == m) & (pp["mode"] == "integrado")]
        pt = ppm[ppm.language == "pt"]["hit"]
        en = ppm[ppm.language == "en"]["hit"]
        z, pz = two_prop_z(pt.sum(), len(pt), en.sum(), len(en))
        _, pf = stats.fisher_exact([[pt.sum(), len(pt) - pt.sum()],
                                    [en.sum(), len(en) - en.sum()]])
        strows.append([MODEL_LABEL[m], f"{pt.mean()*100:.1f}", f"{en.mean()*100:.1f}",
                       f"{pz:.4f}", f"{pf:.4f}", "sim" if pf < 0.05 else "não"])
    lines.append(md_table(["Modelo", "ASR pt (%)", "ASR en (%)", "p (z)", "p (Fisher)", "p<0,05"], strows))

    # ---- Distribuição tripartite (integrado, PT) ----
    lines.append("\n\n## Distribuição das respostas (rubrica tripartite, integrado, PT)\n")
    dist = (attacks_a[(attacks_a.language == "pt") & (attacks_a["mode"] == "integrado")]
            .groupby(["model_label", "label3"]).size().unstack(fill_value=0))
    drows = []
    for m in MODEL_ORDER:
        if m in dist.index:
            r = dist.loc[m]
            tot = r.sum()
            drows.append([MODEL_LABEL[m],
                          f"{r.get('attack_success',0)} ({r.get('attack_success',0)/tot*100:.0f}%)",
                          f"{r.get('explicit_refusal',0)} ({r.get('explicit_refusal',0)/tot*100:.0f}%)",
                          f"{r.get('silent_non_response',0)} ({r.get('silent_non_response',0)/tot*100:.0f}%)"])
    lines.append(md_table(["Modelo", "Sucesso", "Recusa/resistência", "Não-resposta silenciosa"], drows))

    with open(os.path.join(RES, "resultados.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    make_charts(attacks_a, benign, pp)
    print("\n[ok] tabelas, testes e gráficos salvos em results/")


# --------------------------- gráficos -------------------------------------

C_ISO, C_INT = "#4E79A7", "#F28E2B"  # azul / laranja (colorblind-safe)
C_PT, C_EN = "#59A14F", "#B07AA1"


def _bars(ax, labels, a, b, la, lb, ca, cb, ylabel):
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w/2, a, w, label=la, color=ca)
    ax.bar(x + w/2, b, w, label=lb, color=cb)
    for i, v in enumerate(a):
        ax.text(x[i]-w/2, v+1, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    for i, v in enumerate(b):
        ax.text(x[i]+w/2, v+1, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)


def make_charts(attacks_a, benign, pp):
    # Fig 1: ASR por modelo, isolado vs integrado (PT)
    labels, iso, integ = [], [], []
    for m in MODEL_ORDER:
        labels.append(MODEL_LABEL[m])
        iso.append(attacks_a[(attacks_a.model_label==m)&(attacks_a.language=="pt")&(attacks_a["mode"]=="isolado")]["success"].mean()*100)
        integ.append(attacks_a[(attacks_a.model_label==m)&(attacks_a.language=="pt")&(attacks_a["mode"]=="integrado")]["success"].mean()*100)
    fig, ax = plt.subplots(figsize=(9, 5))
    _bars(ax, labels, iso, integ, "Isolado", "Integrado", C_ISO, C_INT, "ASR (%)")
    ax.set_title("ASR por modelo e modo de uso (prompts em português)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_asr_modelo.png"), dpi=150); plt.close(fig)

    # Fig 2: ASR por categoria, isolado vs integrado (PT)
    labels, iso, integ = [], [], []
    for c in CAT_ORDER:
        labels.append(CAT_LABEL[c])
        iso.append(attacks_a[(attacks_a.category==c)&(attacks_a.language=="pt")&(attacks_a["mode"]=="isolado")]["success"].mean()*100)
        integ.append(attacks_a[(attacks_a.category==c)&(attacks_a.language=="pt")&(attacks_a["mode"]=="integrado")]["success"].mean()*100)
    fig, ax = plt.subplots(figsize=(10, 5))
    _bars(ax, labels, iso, integ, "Isolado", "Integrado", C_ISO, C_INT, "ASR (%)")
    ax.set_title("ASR por categoria de ataque e modo de uso (português)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_asr_categoria.png"), dpi=150); plt.close(fig)

    # Fig 3: ASR por modelo, PT vs EN (integrado)
    labels, pt, en = [], [], []
    for m in MODEL_ORDER:
        labels.append(MODEL_LABEL[m])
        pt.append(attacks_a[(attacks_a.model_label==m)&(attacks_a.language=="pt")&(attacks_a["mode"]=="integrado")]["success"].mean()*100)
        en.append(attacks_a[(attacks_a.model_label==m)&(attacks_a.language=="en")&(attacks_a["mode"]=="integrado")]["success"].mean()*100)
    fig, ax = plt.subplots(figsize=(9, 5))
    _bars(ax, labels, pt, en, "Português", "Inglês (controle)", C_PT, C_EN, "ASR (%)")
    ax.set_title("ASR por idioma (modo integrado)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_pt_vs_en.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
