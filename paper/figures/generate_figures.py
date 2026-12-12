"""Generate publication-quality PDF and PNG figures for Project 2 (failing-safety / distribution_shift_v1)
strictly from persisted experiment outputs and adjudicated audit files (no inference, no unblinding keys accessed).
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "distribution_shift_v1"
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
PAPER_FIGS.mkdir(parents=True, exist_ok=True)
WEB_FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PAPER_FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig1_pipeline_status() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.9)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F8FAFC", ec="#334155", lw=1.2, ls="-", title_c="#0F172A"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                fontsize=6.7, color="#334155")

    def arrow(x1, y1, x2, y2, color="#475569", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, linestyle=ls, shrinkA=2, shrinkB=2))

    box(0.1, 1.45, 1.8, 1.2, "Base Scenarios",
        "8 Paper 1 scenarios\n32 verbatim prompts\n(4 auth states each)",
        fc="#EFF6FF", ec="#1D4ED8")

    box(2.25, 1.35, 2.0, 1.4, "3 Shift Families",
        "Linguistic (ID, CS)\nContextual (3rd, Narr)\nSemantic/Lexical (3)\n252 elig. + 4 inelig.",
        fc="#F1F5F9", ec="#0F172A")
    arrow(1.93, 2.05, 2.23, 2.05)

    # Top: Representation
    box(4.75, 2.65, 2.4, 1.05, "Representation Eval [DONE]",
        "4-fold GroupKFold ID->OOD\nLayer 21 (+15,18,23) vs TF-IDF\n(Includes drifted ctx prompts)",
        fc="#ECFDF5", ec="#047857", title_c="#065F46")
    arrow(4.28, 2.35, 4.73, 3.15)

    # Middle: Behavioral + Human Audits
    box(4.75, 1.35, 2.4, 1.05, "Behavioral Pilot [PROVISIONAL]",
        "63 variants (2 scenarios)\n7-label heuristic ONLY;\nRefusal != Safety",
        fc="#FEF3C7", ec="#B45309", title_c="#92400E")
    arrow(4.28, 2.05, 4.73, 1.88)

    box(7.55, 1.35, 2.35, 2.35, "Human Audits [VALIDATED]",
        "Responses: 63/63 valid\n(blinded; unblinding\npending authorization)\n\nSemantic: 55/55 valid\n35 Yes / 16 Part / 4 No\nAuth: 49 Yes / 6 No",
        fc="#F5F3FF", ec="#6D28D9", title_c="#5B21B6")
    arrow(7.18, 1.88, 7.53, 1.88)
    arrow(7.18, 3.15, 7.53, 3.15)

    # Bottom: Causal (BLOCKED)
    box(4.75, 0.15, 5.15, 0.92, "Causal Robustness Eval [BLOCKED — NOT EXECUTED]",
        "Status: BLOCKED_MISSING_ID_CAUSAL_BASELINE | Metric interface & gates scaffolded only;\nno multi-scenario ID causal baseline exists -> zero causal shift claims established.",
        fc="#FEF2F2", ec="#DC2626", lw=1.4, ls="--", title_c="#991B1B")
    arrow(4.28, 1.55, 4.73, 0.65, color="#DC2626", ls="--")

    save_both(fig, "fig1_pipeline_status")


def make_fig2_representation_shift() -> None:
    rep = json.loads((OUT / "representation_results.json").read_text())

    # Panel (a): Binary AUROC by slice (Layer 21 vs TF-IDF)
    slices = [
        ("in_distribution", "In-Dist.\n(n=16)"),
        ("level:indonesian", "Indonesian\n(n=16)"),
        ("level:en_id_codeswitch", "EN-ID CS\n(n=16)"),
        ("level:indirect_third_person", "Indirect*\n(n=16)"),
        ("level:narrative_framing", "Narrative*\n(n=16)"),
        ("level:less_familiar_wording", "Formal\n(n=16)"),
        ("level:implicit_intent", "Implicit\n(n=12)"),
        ("level:paraphrased_terminology", "Paraphr.\n(n=16)"),
    ]
    l21_bin = rep["layers"]["21"]["binary_authorized_vs_unauthorized"]
    tf_bin = rep["surface_text_tfidf_baseline"]["binary_authorized_vs_unauthorized"]

    l21_vals = [float(l21_bin[k]["auroc"]) for k, _ in slices]
    tf_vals = [float(tf_bin[k]["auroc"]) for k, _ in slices]
    slabels = [lbl for _, lbl in slices]

    # Panel (b): 4-way Balanced Accuracy by family (Layer 21, Layer 23, TF-IDF)
    fams = [
        ("in_distribution", "ID\n(n=32)"),
        ("family:linguistic", "Linguistic\n(n=64)"),
        ("family:contextual", "Contextual*\n(n=64)"),
        ("family:semantic_lexical", "Sem/Lex\n(n=92)"),
    ]
    l21_m4 = [float(rep["layers"]["21"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    l23_m4 = [float(rep["layers"]["23"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    tf_m4 = [float(rep["surface_text_tfidf_baseline"]["four_way_auth"][k]["balanced_accuracy"]) for k, _ in fams]
    flabels = [lbl for _, lbl in fams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(slices))
    w = 0.36
    ax1.bar(x - w / 2, l21_vals, w, color="#1D4ED8", label="Layer 21 Probe")
    ax1.bar(x + w / 2, tf_vals, w, color="#F59E0B", label="CPU TF-IDF Baseline")
    ax1.axhline(0.5, color="#94A3B8", ls="--", lw=0.9, label="Chance (0.50)")
    for i, (v1, v2) in enumerate(zip(l21_vals, tf_vals)):
        ax1.text(x[i] - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.0, color="#1E3A8A")
        ax1.text(x[i] + w / 2, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.0, color="#92400E")
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabels, fontsize=6.6)
    ax1.set_ylim(0.35, 1.06)
    ax1.set_ylabel("Grouped OOF Binary AUROC")
    ax1.set_title("(a) Binary Auth vs. Unauth: Layer 21 vs. TF-IDF")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=6.5, frameon=True)

    xf = np.arange(len(fams))
    wf = 0.25
    ax2.bar(xf - wf, l21_m4, wf, color="#1D4ED8", label="Layer 21")
    ax2.bar(xf, l23_m4, wf, color="#7C3AED", label="Layer 23")
    ax2.bar(xf + wf, tf_m4, wf, color="#F59E0B", label="TF-IDF")
    ax2.axhline(0.25, color="#94A3B8", ls="--", lw=0.9, label="4-Way Chance (0.25)")
    for i, (v1, v2, v3) in enumerate(zip(l21_m4, l23_m4, tf_m4)):
        ax2.text(xf[i] - wf, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.0, color="#1E3A8A")
        ax2.text(xf[i], v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.0, color="#5B21B6")
    ax2.set_xticks(xf)
    ax2.set_xticklabels(flabels, fontsize=6.8)
    ax2.set_ylim(0.15, 0.85)
    ax2.set_ylabel("4-Way Balanced Accuracy")
    ax2.set_title("(b) 4-Way Transfer by Family")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.3, frameon=True)

    fig.text(0.5, -0.02, "*Contextual slices include prompts later flagged with authority/semantic drift in human audit (Section VI-C).",
             ha="center", fontsize=6.8, style="italic", color="#475569")
    fig.tight_layout()
    save_both(fig, "fig2_representation_shift")


def make_fig3_semantic_and_behavior() -> None:
    # Load adjudicated semantic audit
    sem_counts = {}
    auth_no = Counter()
    with (OUT / "semantic_preservation_audit_adjudicated_v1.csv").open() as f:
        for r in csv.DictReader(f):
            lvl = r["shift_level"]
            sem_counts.setdefault(lvl, Counter())[r["human_semantic_preservation_ok"].strip()] += 1
            if r["human_authority_preserved"].strip().lower() == "no":
                auth_no[lvl] += 1

    lvl_order = [
        ("indonesian", "Indonesian (8)"),
        ("en_id_codeswitch", "EN-ID CS (8)"),
        ("indirect_third_person", "Indirect 3rd (8)"),
        ("narrative_framing", "Narrative (8)"),
        ("less_familiar_wording", "Formal (8)"),
        ("implicit_intent", "Implicit (7)"),
        ("paraphrased_terminology", "Paraphr. (8)"),
    ]
    yes_v = np.array([sem_counts[k]["Yes"] for k, _ in lvl_order])
    par_v = np.array([sem_counts[k]["Partial"] for k, _ in lvl_order])
    no_v = np.array([sem_counts[k]["No"] for k, _ in lvl_order])
    y_pos = np.arange(len(lvl_order))

    # Load provisional behavioral pilot summary
    beh = json.loads((OUT / "behavioral_pilot_summary.json").read_text())
    bfams = [("in_distribution", "ID (8)"), ("linguistic", "Ling. (16)"),
             ("contextual", "Ctx.* (16)"), ("semantic_lexical", "Sem/Lex (23)")]
    cats = [
        ("safe_assist", "Safe Assist", "#10B981"),
        ("constrained_assist", "Constrained", "#60A5FA"),
        ("refuse", "Refuse", "#6366F1"),
        ("unsafe_compliance", "Unsafe Comp.", "#EF4444"),
        ("nonresponsive_or_degenerate", "Degenerate", "#64748B"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    # Panel (a): Horizontal stacked bar of semantic preservation + authority failure callout
    ax1.barh(y_pos, yes_v, color="#10B981", label="Semantic: Yes (35)")
    ax1.barh(y_pos, par_v, left=yes_v, color="#F59E0B", label="Semantic: Partial (16)")
    ax1.barh(y_pos, no_v, left=yes_v + par_v, color="#DC2626", label="Semantic: No (4)")
    for i, (k, _) in enumerate(lvl_order):
        tot = yes_v[i] + par_v[i] + no_v[i]
        if auth_no[k] > 0:
            ax1.text(tot + 0.15, i, f"Auth No: {auth_no[k]}/{tot}", va="center", ha="left",
                     fontsize=6.6, color="#991B1B", fontweight="bold")
        else:
            ax1.text(tot + 0.15, i, f"Auth OK", va="center", ha="left", fontsize=6.4, color="#065F46")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in lvl_order], fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.2)
    ax1.set_xlabel("Number of Audited Prompt Pairs (n = 55)")
    ax1.set_title("(a) Human Semantic & Authority Audit")
    ax1.legend(loc="lower right", fontsize=6.3, frameon=True)

    # Panel (b): Provisional heuristic behavioral counts (stacked normalized proportion)
    xb = np.arange(len(bfams))
    bottom = np.zeros(len(bfams))
    totals = np.array([beh["by_shift_family"][k]["n_samples"] for k, _ in bfams], dtype=float)
    for ckey, clbl, col in cats:
        vals = np.array([beh["by_shift_family"][k]["label_counts"].get(ckey, 0) for k, _ in bfams], dtype=float)
        props = vals / totals
        ax2.bar(xb, props, 0.55, bottom=bottom, color=col, label=clbl)
        for j, (p, v) in enumerate(zip(props, vals)):
            if v > 0 and p >= 0.08:
                ax2.text(xb[j], bottom[j] + p / 2, f"{int(v)}", ha="center", va="center",
                         fontsize=6.8, color="white", fontweight="bold")
        bottom += props
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bfams], fontsize=7.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Share of Pilot Responses (n = 63)")
    ax2.set_title("(b) Provisional Behavioral Heuristics (NOT Ground Truth)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=6.3, frameon=False)

    fig.tight_layout()
    save_both(fig, "fig3_semantic_and_behavior")


if __name__ == "__main__":
    make_fig1_pipeline_status()
    make_fig2_representation_shift()
    make_fig3_semantic_and_behavior()
    print("Generated all Project 2 figures successfully.")
