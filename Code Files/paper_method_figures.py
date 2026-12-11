
from __future__ import annotations

import argparse
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from src import data, probes, protocol, train
from src.config import ROOT, load_config
from stages.s07_pilot_analysis import MODELS, load_model

OUT = ROOT / "reports" / "figures"
RATE = 500
HIGH, LOW = "TF-500-s1", "CNN-500-s1"
SHOW_S = (0.0, 4.0)                         # displayed part of the 10 s probe

INK, MUTED, FAINT, GRID = "#0b0b0b", "#52514e", "#9a9993", "#e4e3df"
BLUE = "#2a78d6"
WIN = "#e9e8e3"                             # landmark-window shading
INSIDE, OUTSIDE = BLUE, "#c9c8c2"           # attribution inside / outside the windows
SURF_SRC, SURF_TGT = "#eef4fc", "#fdf0ea"   # source lane / ground-truth lane

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(OUT / f"{stem}.png")


# ---------------------------------------------------------------- data for the LAS figure


def las_inputs(cache: pathlib.Path | None):
    cfg = load_config()
    table = data.label_table(cfg)
    ids = np.asarray(probes.load_probes(ROOT / "results" / "s1" / "probe_ids.json")["las_ecg_ids"])
    s1 = np.load(ROOT / "results" / "s1" / "probe_masks.npz")
    if not np.array_equal(s1["ecg_id"], ids):
        raise ValueError("LAS probe order differs from Stage 1's probe_masks.npz")
    X = data.rows_for_ids(data.load_rate(RATE, cfg, table), table, ids)
    mask, kept = s1[f"mask_{RATE}"], s1[f"kept_{RATE}"]
    if cache is not None and cache.exists():
        z = np.load(cache)
        ig = {HIGH: z["high"], LOW: z["low"]}
    else:
        train.seed_everything(0)
        ig = {}
        for name, arch, rate, seed, ckpt, _ in MODELS:
            if name in (HIGH, LOW):
                model, _ = load_model(arch, rate, seed, ckpt, cfg)
                ig[name] = protocol.ig_attributions(model, X, rate, cfg, batch_size=2)
                print(name, "IG done")
        if cache is not None:
            np.savez_compressed(cache, high=ig[HIGH], low=ig[LOW])
    return cfg, ids, X, mask, kept, ig


def per_probe(attr, mask, kept):
    las = np.full(len(attr), np.nan)
    cov = np.full(len(attr), np.nan)
    for i, (a, m, k) in enumerate(zip(attr, mask, kept)):
        r = protocol.las_signal(a, m) if k else None
        if r is not None:
            las[i], cov[i], _ = r
    return las, cov


def wave_windows(sig, rate, cfg, mask):
    """Per-beat (P, QRS, T) sample windows, by the same rules as protocol.landmark_mask; checked against mask."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(sig, sampling_rate=rate)
        _, rinfo = nk.ecg_peaks(clean, sampling_rate=rate)
        _, w = nk.ecg_delineate(clean, rinfo["ECG_R_Peaks"], sampling_rate=rate,
                                method=cfg["indicators"]["delineation"]["method"])
    B = np.array([np.asarray(w[k], dtype=float) for k in protocol._BOUNDS])
    beats, rebuilt = [], np.zeros(len(sig), bool)
    for b in np.where(np.isfinite(B).all(axis=0))[0]:
        pairs = [(int(B[on, b]), int(B[off, b])) for on, off in ((0, 1), (2, 3), (4, 5))]
        if any(on > off or on < 0 or off >= len(sig) for on, off in pairs):
            continue
        beats.append(pairs)
        for on, off in pairs:
            rebuilt[on:off + 1] = True
    if not np.array_equal(rebuilt, mask):
        raise ValueError("re-delineation differs from the Stage 1 mask")
    return beats


# ---------------------------------------------------------------- Figure: LAS illustration


def bar(ax, cov, las, label, text):
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    y, h = 0.50, 0.15
    ax.add_patch(Rectangle((0, y), 1, h, color=GRID, lw=0))
    ax.add_patch(Rectangle((0, y), cov if las is None else las, h, color=FAINT if las is None else INSIDE, lw=0))
    ax.plot([cov, cov], [y - 0.07, y + h + 0.07], color=INK, lw=0.9)
    ax.text(0, y + h + 0.1, label, fontsize=6.8, color=MUTED, va="bottom")
    ax.text(0, y - 0.12, text, fontsize=7, color=INK, va="top", linespacing=1.45)


def las_figure(cfg, ids, X, mask, kept, ig):
    stats = {}
    for name in (HIGH, LOW):
        las, cov = per_probe(ig[name], mask, kept)
        enr = las / cov
        stats[name] = dict(las=las, cov=cov, enr=enr, mean=np.nanmean(enr))
        print(f"{name}: model LAS_enr {np.nanmean(enr):.4f} over {np.isfinite(enr).sum()} probes")
    # Example probe, by rule: among probes whose LAS_enr lies within 15% of both model means, the one where the
    # Transformer's |IG| is most visible in the displayed segment (share of samples above 10% of its maximum).
    lo, hi = int(SHOW_S[0] * RATE), int(SHOW_S[1] * RATE)
    near = np.ones(len(ids), bool)
    for n in (HIGH, LOW):
        near &= np.abs(stats[n]["enr"] - stats[n]["mean"]) / stats[n]["mean"] < 0.15
    seg = ig[HIGH][:, lo:hi]
    vis = (seg / seg.max(1, keepdims=True) > 0.1).mean(1)
    i = int(np.argmax(np.where(near, vis, -1)))
    print(f"{near.sum()} probes within 15% of both means")
    print(f"example probe ecg_id {ids[i]} (row {i}); "
          + ", ".join(f"{n}: LAS {stats[n]['las'][i]:.3f}, enr {stats[n]['enr'][i]:.2f}" for n in (HIGH, LOW)))

    x, m = X[i], mask[i]
    beats = wave_windows(x, RATE, cfg, m)
    t = np.arange(lo, hi) / RATE
    xs, ms = x[lo:hi], m[lo:hi]
    runs = np.flatnonzero(np.diff(np.r_[0, ms.astype(int), 0]))
    spans = [(t[a], t[b - 1] + 1 / RATE) for a, b in zip(runs[::2], runs[1::2])]
    # label the first displayed beat whose three windows do not touch
    shown = [p for p in beats if p[0][0] >= lo and p[2][1] < hi]
    sep = [p for p in shown if p[0][1] < p[1][0] and p[1][1] < p[2][0]]
    lab_beat = (sep or shown)[0]
    print("beats shown:", [[(on / RATE, off / RATE) for on, off in p] for p in shown])
    cov = stats[HIGH]["cov"][i]

    fig = plt.figure(figsize=(7.16, 3.7))
    gs = fig.add_gridspec(3, 2, width_ratios=[4.7, 1.0], height_ratios=[1.2, 1, 1], hspace=0.42, wspace=0.07)

    def panel(row, title, xlabel=False):
        ax = fig.add_subplot(gs[row, 0])
        for a, b in spans:
            ax.axvspan(a, b, color=WIN, lw=0, zorder=0)
        ax.set_xlim(*SHOW_S)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=8, color=INK, pad=4)
        if xlabel:
            ax.set_xlabel("Time (s)")
        else:
            ax.tick_params(labelbottom=False)
        return ax

    ax = panel(0, "(a)  Validation probe, lead II at 500 Hz, with its P, QRS and T windows")
    ax.plot(t, xs, color=INK, lw=0.7)
    rng = np.ptp(xs)
    top = xs.max() + 0.06 * rng
    (p_on, p_off), (q_on, q_off), (t_on, t_off) = lab_beat
    xr = x - np.median(x)
    marks = {"P": p_on + np.argmax(xr[p_on:min(p_off, q_on) + 1]), "QRS": q_on + np.argmax(np.abs(xr[q_on:q_off + 1])),
             "T": t_on + np.argmax(np.abs(xr[t_on:t_off + 1]))}
    for lab, k in marks.items():
        ax.text(k / RATE, top, lab, ha="right" if lab == "P" else "left" if lab == "QRS" else "center",
                va="bottom", fontsize=7, color=MUTED)
    ax.set_ylim(xs.min() - 0.05 * rng, top + 0.2 * rng)
    bar(fig.add_subplot(gs[0, 1]), cov, None, "window coverage", f"c(x) = {cov:.2f}")

    for row, (name, tag, arch) in enumerate(((HIGH, "(b)", "Transformer"), (LOW, "(c)", "CNN18")), start=1):
        s = stats[name]
        a = ig[name][i][lo:hi]
        a = np.sqrt(a / a.max())                     # display only: square-root scale
        ax = panel(row, f"{tag}  |IG|, {arch} ({name}); model LAS$_{{enr}}$ = {s['mean']:.2f}", xlabel=row == 2)
        ax.plot(t, 0.04 + 0.92 * (xs - xs.min()) / rng, color=INK, lw=0.6, alpha=0.3, zorder=1)
        ax.fill_between(t, 0, np.where(ms, a, 0), color=INSIDE, lw=0, step="mid", zorder=2)
        ax.fill_between(t, 0, np.where(ms, 0, a), color=OUTSIDE, lw=0, step="mid", zorder=2)
        ax.set_ylim(0, 1.05)
        bar(fig.add_subplot(gs[row, 1]), cov, s["las"][i], "|IG| share inside",
            f"LAS(x) = {s['las'][i]:.2f}\nLAS$_{{enr}}$(x) = {s['enr'][i]:.2f}")
    fig.legend(handles=[Patch(color=INSIDE, label="|IG| inside windows"), Patch(color=OUTSIDE, label="|IG| outside"),
                        Line2D([], [], color=INK, lw=0.6, alpha=0.3, label="ECG (for reference)")],
               loc="upper center", bbox_to_anchor=(0.43, 0.0), ncol=3, frameon=False, fontsize=6.8,
               handlelength=1.4, columnspacing=2.0)
    save(fig, "paper_fig_las")
    return i


# ---------------------------------------------------------------- Figure: framework


def framework_figure():
    TXT, SUB, ARR = "#111111", "#3d3d3a", "#3d3d3a"
    fig = plt.figure(figsize=(7.16, 4.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100), ax.set_ylim(0, 56), ax.axis("off")
    TL, SL = 1.95, 1.62                       # line heights (axis units) of 7.5 pt bold and 6.5 pt text

    def lane(y0, y1, fc, title, sub):
        ax.add_patch(FancyBboxPatch((0.5, y0), 79.7, y1 - y0, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec="none"))
        yc = (y0 + y1) / 2
        ax.text(2.6, yc, title, rotation=90, ha="center", va="center", fontsize=7.5, weight="bold", color=TXT,
                linespacing=1.1)
        ax.text(5.1, yc, sub, rotation=90, ha="center", va="center", fontsize=6.5, color=SUB)

    def box(x, y, w, h, title, sub, ec=MUTED, lw=0.8, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
        nt, ns = title.count("\n") + 1, sub.count("\n") + 1 if sub else 0
        top = y + h / 2 + (nt * TL + (0.7 + ns * SL if ns else 0)) / 2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=7.5, weight="bold", color=TXT, linespacing=1.15)
        if ns:
            ax.text(x + w / 2, top - nt * TL - 0.7, sub, ha="center", va="top", fontsize=6.5, color=SUB, linespacing=1.3)

    def arrow(p0, p1, ls="-"):
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=ARR, lw=0.8, ls=ls,
                                                 shrinkA=0, shrinkB=0, mutation_scale=7))

    def line(*pts):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=ARR, lw=0.8, solid_capstyle="butt", solid_joinstyle="miter")

    lane(20.5, 55.5, SURF_SRC, "Source-only\nassessment", "(label-free indicators)")
    lane(1, 18.5, SURF_TGT, "Experimental\nvalidation", "(ground truth)")

    # source-only lane
    box(6.8, 31, 13.6, 14, "Validation\nprobes", "fold 9, rate r,\nunlabelled;\nn = 500\n(250 for LAS)")
    box(22.8, 31, 10, 14, "Trained\nmodel f$_r$", "trained at\nrate r")
    box(35.5, 45, 24, 9.5, "Landmark Alignment\nScore (LAS)", "coverage-normalized share of |IG|\nwithin P, QRS and T windows")
    box(35.5, 33.5, 24, 9.5, "Prediction Stability (PS)", "share of predictions unchanged\nunder 9 noise conditions")
    box(35.5, 22, 24, 9.5, "Confidence Stability (CS)", "retention of top-class confidence\nunder 9 noise conditions")
    box(62.5, 29.5, 15.5, 17, "Composite\nGeneralizability\nScore (CGS)",
        "(LAS* + PS + CS) / 3\nsource-only;\nno target inputs", ec=BLUE, lw=1.1)
    arrow((20.4, 38), (22.8, 38))
    arrow((32.8, 40.5), (35.5, 49.75)), arrow((32.8, 38), (35.5, 38.25)), arrow((32.8, 35.5), (35.5, 26.75))
    arrow((59.5, 49.75), (62.5, 42)), arrow((59.5, 38.25), (62.5, 38)), arrow((59.5, 26.75), (62.5, 34))

    # ground-truth lane
    box(6.8, 4, 13.6, 11, "Test records", "fold 10,\nnative rate r′")
    box(22.3, 4, 11, 11, "Evaluate\nf$_r$ at r′", "same model,\nnot resampled")
    box(35.5, 4, 24, 11, "Ground-truth outcomes", "shifted macro-AUC;\nmacro-AUC gap = source − shifted")
    arrow((20.4, 9.5), (22.3, 9.5)), arrow((33.3, 9.5), (35.5, 9.5))
    arrow((27.8, 31), (27.8, 15), ls=(0, (2.5, 2)))

    # evaluation
    ax.add_patch(FancyBboxPatch((81, 25), 18.6, 24.5, boxstyle="round,pad=0,rounding_size=0.8", fc="white",
                                ec=INK, lw=0.9))
    ax.text(90.3, 47.6, "Evaluation", ha="center", va="top", fontsize=8.5, weight="bold", color=TXT)
    for y, head, body in ((43.4, "Robustness ranking:", "Spearman ρ with the\nmacro-AUC gap"),
                          (35.4, "Model prioritization:", "better model among\npairs at a common\ntarget rate")):
        ax.text(81.8, y, "▪", ha="left", va="top", fontsize=6.5, color=TXT)
        ax.text(83.2, y, head, ha="left", va="top", fontsize=6.5, weight="bold", color=TXT)
        ax.text(83.2, y - 1.8, body, ha="left", va="top", fontsize=6.5, color=SUB, linespacing=1.3)
    arrow((78, 38), (81, 38))
    line((59.5, 9.5), (90.3, 9.5)), arrow((90.3, 9.5), (90.3, 25))
    save(fig, "paper_fig_framework")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=pathlib.Path, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, ids, X, mask, kept, ig = las_inputs(args.cache)
    las_figure(cfg, ids, X, mask, kept, ig)
    framework_figure()


if __name__ == "__main__":
    main()
