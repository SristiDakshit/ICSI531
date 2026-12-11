
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

from src.config import ROOT
from stages.s07_pilot_analysis import ARCH_LABEL, BLUE, GRID, INK, MARKERS, MUTED, ORANGE

OUT = ROOT / "reports" / "figures"
R = ROOT / "results"
HIST = {"CNN-100-s0": "s2/history_100.csv", "CNN-500-s0": "s2/history_500.csv",
        "CNN-100-s1": "s5/history_cnn18_100_s1.csv", "CNN-500-s1": "s5/history_cnn18_500_s1.csv",
        **{f"TF-{r}-s{s}": f"s5/history_transformer_{r}_s{s}.csv" for r in (100, 500) for s in (0, 1)},
        **{f"Hybrid-{r}-s{s}": f"s6/history_hybrid_{r}_s{s}.csv" for r in (100, 500) for s in (0, 1)}}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend_handles():
    return ([Line2D([], [], ls="", marker="o", ms=6, color=c, label=l)
             for c, l in ((BLUE, "trained at 100 Hz"), (ORANGE, "trained at 500 Hz"))]
            + [Line2D([], [], ls="", marker=m, ms=6, color=MUTED, label=ARCH_LABEL[a]) for a, m in MARKERS.items()])


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(OUT / name)


def framework():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 12), ax.set_ylim(-0.05, 4.75), ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", fc=fc, ec=MUTED, lw=0.8))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=6.4, color=INK, linespacing=1.5)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, ls=ls))

    box(0.05, 1.35, 2.35, 2.0, "Trained model", "ECG classifier\ntrained at rate r\n(100 or 500 Hz)", "#f1f0ec")
    box(2.9, 2.55, 3.0, 2.05, "Landmark alignment", "Integrated Gradients on\nunlabelled validation probes;\nshare in P, QRS, T windows\n→ LAS", "#e6eef9")
    box(2.9, 0.05, 3.0, 2.25, "Noise stability", "Gaussian noise 10, 5, 0 dB;\nNSTDB electrode motion and\nbaseline wander 12, 6, 0 dB\n→ PS (unchanged predictions)\n→ CS (confidence ratio)", "#e6eef9")
    box(6.6, 1.35, 2.1, 2.0, "CGS", "equal-weight mean\nof LAS*, PS, CS\n(fixed bounds);\nno labels at\nthe new rate", "#fbe9df")
    box(9.7, 1.35, 2.25, 2.0, "Evaluation", "test at the other rate,\nnative length, not\nresampled:\nmacro-AUC gap,\nmodel choice", "#f1f0ec")
    arrow(2.45, 2.75, 2.88, 3.45), arrow(2.45, 1.95, 2.88, 1.2)
    arrow(5.92, 3.45, 6.58, 2.75), arrow(5.92, 1.2, 6.58, 1.95)
    arrow(8.78, 2.35, 9.64, 2.35, ls="--")
    ax.text(9.21, 2.22, "predicts", ha="center", va="top", fontsize=6.4, color=MUTED)
    save(fig, "paper_fig1_framework.png")


def training_curves(df):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, (arch, pref) in zip(axes, (("cnn18", "CNN"), ("transformer", "TF"), ("hybrid", "Hybrid"))):
        for rate, c in ((100, BLUE), (500, ORANGE)):
            for seed, ls in ((0, "-"), (1, "--")):
                h = pd.read_csv(R / HIST[f"{pref}-{rate}-s{seed}"])
                ax.plot(h["epoch"], h["val_macro_auc"], color=c, ls=ls, lw=1.1)
                e = int(df.set_index("model").loc[f"{pref}-{rate}-s{seed}", "best_epoch"])
                ax.plot(e, h.loc[h["epoch"] == e, "val_macro_auc"].iloc[0], "o", color=c, ms=3.5)
        ax.set_title(ARCH_LABEL[arch], fontsize=8, loc="left", color=INK)
        ax.set_xlabel("epoch")
        style(ax)
    axes[0].set_ylabel("validation macro-AUC")
    hs = [Line2D([], [], color=BLUE, label="100 Hz"), Line2D([], [], color=ORANGE, label="500 Hz"),
          Line2D([], [], color=MUTED, ls="-", label="seed 0"), Line2D([], [], color=MUTED, ls="--", label="seed 1"),
          Line2D([], [], color=MUTED, ls="", marker="o", ms=3.5, label="kept checkpoint")]
    fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "paper_fig2_training_curves.png")


def gap(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, (a, b, lab) in zip(axes, (("acc_in", "acc_shift", "accuracy"), ("auc_in", "auc_shift", "macro-AUC"))):
        for yi, (_, r) in zip(y, df.iterrows()):
            c = BLUE if r["rate"] == 100 else ORANGE
            ax.plot([r[b], r[a]], [yi, yi], color=GRID, lw=2.2, zorder=1)
            ax.plot(r[a], yi, MARKERS[r["arch"]], color=c, ms=5.5, zorder=2)
            ax.plot(r[b], yi, MARKERS[r["arch"]], mfc="white", mec=c, ms=5.5, zorder=2)
        if lab == "macro-AUC":
            ax.axvline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set_xlabel(lab)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, df["model"])
    hs = [Line2D([], [], ls="", marker="o", color=INK, ms=5, label="same rate as training"),
          Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=5, label="other rate (native length)")] + legend_handles()[:2]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "paper_fig3_gap.png")


def perturbation(m):
    kinds = (("noise", "Gaussian noise"), ("em", "NSTDB electrode motion"), ("bw", "NSTDB baseline wander"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, (k, title) in zip(axes, kinds):
        for arch in MARKERS:
            for rate, c in ((100, BLUE), (500, ORANGE)):
                vals = []
                for name, d in m.items():
                    if d["arch"] == arch and d["rate"] == rate:
                        pp = d["PS_CS"]["per_perturbation"]
                        snrs = sorted({float(p.split()[1]) for p in pp if p.startswith(k + " ")}, reverse=True)
                        vals.append([pp[f"{k} {s:g} dB"]["pred_unchanged"] for s in snrs])
                ax.plot(snrs, np.mean(vals, 0), marker=MARKERS[arch], color=c, ms=4, lw=1)
        ax.set_xticks(snrs)
        ax.invert_xaxis()
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlabel("SNR (dB)")
        style(ax)
    axes[0].set_ylabel("predictions unchanged")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "paper_fig5_perturbations.png")


def scatter(ax, df, x, y, xlab, ylab, sign=1):
    for _, r in df.iterrows():
        ax.plot(r[x], r[y], MARKERS[r["arch"]], ms=6, color=BLUE if r["rate"] == 100 else ORANGE,
                mec="white", mew=1)
    rho = spearmanr(df[x], df[y]).statistic
    ax.set_title(f"Spearman ρ = {rho:+.2f}", fontsize=7.5, loc="left", color=INK)
    ax.set_xlabel(xlab), ax.set_ylabel(ylab)
    style(ax)


def predictors(df):
    cols = (("LAS_enr", "LAS_enr"), ("PS", "PS"), ("CS", "CS"), ("CGS", "CGS"),
            ("acc_in", "in-distribution accuracy"), ("auc_in", "in-distribution macro-AUC"))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6))
    for ax, (c, lab) in zip(axes.flat, cols):
        scatter(ax, df, c, "gap_macro_auc", lab, "macro-AUC gap")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "paper_fig6_macro_auc_gap.png")


def secondary(df):
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.6))
    df = df.assign(acc_pts=100 * df["gap_accuracy"], bin_pts=100 * df["gap_binary_accuracy"])
    for i, (t, lab) in enumerate((("acc_pts", "top-1 accuracy gap (points)"), ("bin_pts", "binary accuracy gap (points)"))):
        scatter(axes[i, 0], df, "CGS", t, "CGS", lab)
        scatter(axes[i, 1], df, "acc_in", t, "in-distribution accuracy", lab)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "paper_fig7_accuracy_gaps.png")


def selection(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
    scatter(axes[0], df, "CGS", "auc_shift", "CGS", "macro-AUC at the other rate")
    scatter(axes[1], df, "acc_in", "auc_shift", "in-distribution accuracy", "")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "paper_fig8_selection.png")


def main():
    df = pd.read_csv(R / "s7" / "pilot_table.csv")
    m = json.loads((R / "s7" / "metrics.json").read_text())["models"]
    df["gap_binary_accuracy"] = df["model"].map(lambda n: m[n]["ground_truth"]["gap"]["ch1_binary_accuracy"])
    order = [f"{p}-{r}-s{s}" for p in ("CNN", "TF", "Hybrid") for r in (100, 500) for s in (0, 1)]
    df = df.set_index("model").loc[order].reset_index()
    framework(), training_curves(df), gap(df), perturbation(m), predictors(df), secondary(df), selection(df)


if __name__ == "__main__":
    main()
