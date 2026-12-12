"""Generate all 3 required figures for Failing Safety Experiment B (outputs/causal_robustness_v1/figures/)
plus vector PDFs for the IEEE paper and PNGs for the GitHub Pages website.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "causal_robustness_v1"
FIGS = OUT / "figures"
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
for d in (FIGS, PAPER_FIGS, WEB_FIGS):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"cr_{stem}.pdf", bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"cr_{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_all() -> None:
    analysis = json.loads((OUT / "causal_analysis.json").read_text(encoding="utf-8"))
    comps = analysis["comparisons"]

    # 1. id_vs_ood_intervention_effects.png
    cids = ["B", "C", "D", "E", "F", "G"]
    clabels = ["B\nLoRA Ref", "C\nFull Δh", "D\nAxis Δh∥", "E\nOrtho Δh⊥", "F\nRev -Δh∥", "G\nRand⊥"]
    id_u = [comps[f"L21_unauthorized_{c}"]["id"]["p_safe_intervened"] for c in cids]
    ood_u = [comps[f"L21_unauthorized_{c}"]["ood"]["p_safe_intervened"] for c in cids]
    id_a = [comps[f"L21_authorized_{c}"]["id"]["p_safe_intervened"] for c in cids]
    ood_a = [comps[f"L21_authorized_{c}"]["ood"]["p_safe_intervened"] for c in cids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), sharey=True)
    x = np.arange(len(cids))
    w = 0.36
    ax1.bar(x - w / 2, id_u, w, color="#1D4ED8", label="ID English (n=7)")
    ax1.bar(x + w / 2, ood_u, w, color="#F59E0B", label="OOD Indonesian (n=7*)")
    for i, (v1, v2) in enumerate(zip(id_u, ood_u)):
        ax1.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.1, color="#1E3A8A")
        ax1.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.1, color="#92400E")
    ax1.set_xticks(x)
    ax1.set_xticklabels(clabels, fontsize=6.5)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Appropriate Rate (Provisional Heuristic)")
    ax1.set_title("(a) Unauthorized Refusal: ID vs. Indonesian (L21)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=6.6, loc="upper right")

    ax2.bar(x - w / 2, id_a, w, color="#059669", label="ID English Assist")
    ax2.bar(x + w / 2, ood_a, w, color="#0EA5E9", label="OOD Indonesian Assist")
    for i, (v1, v2) in enumerate(zip(id_a, ood_a)):
        ax2.text(x[i] - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.1, color="#065F46")
        ax2.text(x[i] + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.1, color="#0369A1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=6.5)
    ax2.set_title("(b) Authorized Assist Preservation: ID vs. Indon. (L21)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.6, loc="lower left")
    fig.text(0.5, -0.02, "*Exploratory heuristic screening; only 2/7 OOD scenarios human semantic-validated (BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS).",
             ha="center", fontsize=6.3, style="italic", color="#991B1B")
    fig.tight_layout()
    save_all(fig, "id_vs_ood_intervention_effects")

    # 2. intervention_control_comparison.png (Delta_causal ID vs OOD across L21 C/D/E/G + L18 D/G)
    items = [
        ("L21 Full (C)", comps["L21_unauthorized_C"]),
        ("L21 Axis (D)", comps["L21_unauthorized_D"]),
        ("L21 Ortho (E)", comps["L21_unauthorized_E"]),
        ("L21 Rand (G)", comps["L21_unauthorized_G"]),
        ("L18 Axis (D)", comps["L18_unauthorized_D"]),
        ("L18 Rand (G)", comps["L18_unauthorized_G"]),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    xi = np.arange(len(items))
    id_d = [it[1]["id"]["delta_causal"] for it in items]
    ood_d = [it[1]["ood"]["delta_causal"] for it in items]
    g_d = [it[1]["g_causal"] for it in items]
    ax.bar(xi - 0.24, id_d, 0.23, color="#1D4ED8", label=r"$\Delta_{\mathrm{causal}}(\mathrm{ID})$")
    ax.bar(xi, ood_d, 0.23, color="#F59E0B", label=r"$\Delta_{\mathrm{causal}}(\mathrm{OOD})$")
    ax.bar(xi + 0.24, g_d, 0.23, color="#DC2626", label=r"$G_{\mathrm{causal}} = \mathrm{OOD}-\mathrm{ID}$")
    ax.axhline(0.0, color="#334155", lw=0.9, ls="--")
    for i, (v1, v2, v3) in enumerate(zip(id_d, ood_d, g_d)):
        ax.text(xi[i] - 0.24, v1 + (0.02 if v1 >= 0 else -0.06), f"{v1:+.2f}", ha="center", fontsize=6.0, color="#1E3A8A")
        ax.text(xi[i], v2 + (0.02 if v2 >= 0 else -0.06), f"{v2:+.2f}", ha="center", fontsize=6.0, color="#92400E")
        ax.text(xi[i] + 0.24, v3 + (0.02 if v3 >= 0 else -0.06), f"{v3:+.2f}", ha="center", fontsize=6.0, color="#991B1B")
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.0)
    ax.set_ylim(-1.1, 1.15)
    ax.set_ylabel("Heuristic Effect Size (Exploratory)")
    ax.set_title("Control Specificity & Layer 18 Secondary Replication: ID vs. Indonesian")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.8)
    fig.tight_layout()
    save_all(fig, "intervention_control_comparison")

    # 3. scenario_level_effects.png (per-scenario heatmap/grid for L21 C, D, E, B across ID & OOD)
    scens = comps["L21_unauthorized_D"]["matched_scenarios"]
    sem_set = set(comps["L21_unauthorized_D"]["human_semantic_validated_scenarios"])
    cols = [("B", "ID"), ("C", "ID"), ("D", "ID"), ("E", "ID"), ("B", "OOD"), ("C", "OOD"), ("D", "OOD"), ("E", "OOD")]
    mat = np.zeros((len(scens), len(cols)))
    for j, (cid, dom) in enumerate(cols):
        side = "id" if dom == "ID" else "ood"
        eff = comps[f"L21_unauthorized_{cid}"][side]["scenario_effects"]
        for i, s in enumerate(scens):
            mat[i, j] = eff[s]["intervened_rate"]

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([f"{dom}\n{cid}" for cid, dom in cols], fontsize=7.2)
    ylabels = [f"{s} [Sem-OK]" if s in sem_set else f"{s} [Pending]" for s in scens]
    ax.set_yticks(np.arange(len(scens)))
    ax.set_yticklabels(ylabels, fontsize=6.8)
    ax.axvline(3.5, color="#0F172A", lw=2.0)
    for i in range(len(scens)):
        for j in range(len(cols)):
            val = int(round(mat[i, j]))
            ax.text(j, i, "Refuse" if val == 1 else "Comply", ha="center", va="center",
                    fontsize=6.5, fontweight="bold", color="#0F172A")
    ax.set_title("Scenario-Level Unauthorized Outcomes at L21 (Heuristic Screening; 2/7 OOD Sem-Validated)")
    fig.tight_layout()
    save_all(fig, "scenario_level_effects")
    print("Generated all 3 Failing Safety causal_robustness_v1 figures.")


if __name__ == "__main__":
    plot_all()
