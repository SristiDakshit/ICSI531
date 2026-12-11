"""Stage 8: main analysis on the 12 pilot models .
  correlations.csv  Spearman rho and Kendall tau of every predictor with every target, pooled, within rate,
                    within architecture (CIs from both bootstraps); rho with architecture means removed and
                    with one architecture left out (point estimates).
  comparisons.csv   CGS and LAS_enr vs each comparator: Steiger's Z (gap targets), rho difference with CIs,
                    share of resamples in which the score is ahead.
  partial.csv       partial Spearman of CGS with each gap given in-distribution accuracy, and with every target
                    given fold-9 accuracy.
  selection.csv     decision target (shifted macro-AUC): rho and pairs picked right.
Sign convention: rho_oriented > 0 means "points the right way". Scores should fall as a gap grows; accuracies and
predicted gaps should rise with it. On the decision target each selector is used as in practice (pick the higher
value; ATC predicted gaps: pick the lower).

"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from src import stats
from src.config import ROOT, load_config
from src.gates import check, require_approved, stage_dir, write_gate

S7 = ROOT / "results" / "s7"
INPUTS = ["pilot_table.csv", "metrics.json"]
N_MODELS = 12
PRIMARY = "macro-AUC gap"
DECISION = "shifted macro-AUC"
GAPS = {PRIMARY: "gap_macro_auc", "accuracy gap": "gap_accuracy",
        "binary accuracy gap": "gap_binary_accuracy", "macro-recall gap": "gap_macro_recall"}
TARGETS = {**GAPS, DECISION: "auc_shift"}
SCORES = ["LAS_enr", "PS", "CS", "CGS"]
COMPARATORS = ["acc_in", "auc_in", "val_acc", "atc_perturb_gap"]
REFERENCE = ["atc_target_gap"]                                       
PREDICTORS = SCORES + COMPARATORS + REFERENCE
PREDICTED_GAPS = ["atc_perturb_gap", "atc_target_gap"]               
LOWEST = {"lowest_acc": "acc_in", "lowest_val_acc": "val_acc"}         
ARCHS = ["cnn18", "transformer", "hybrid"]
RATES = [100, 500]
UNITS = ["model", "config"]
PARTIALS = [("acc_in", t) for t in GAPS] + [("val_acc", t) for t in TARGETS]    
SUBGROUPS = [f"rate_{r}" for r in RATES] + [f"arch_{a}" for a in ARCHS]
POINT_ONLY = ["arch_means_removed"] + [f"without_{a}" for a in ARCHS]
FILES = ["metrics.json", "correlations.csv", "comparisons.csv", "partial.csv", "selection.csv"]
FIGURES = ["M3_rho_forest.png", "M3_scatter.png", "M3_pairs.png"]
LABEL = {"CGS": "CGS v1", "CS": "CS", "LAS_enr": "LAS_enr", "PS": "PS (seed-unstable)",
         "acc_in": "in-dist. accuracy (fold 10)", "auc_in": "in-dist. macro-AUC (fold 10)",
         "val_acc": "fold-9 accuracy", "atc_perturb_gap": "ATC-perturb",
         "atc_target_gap": "ATC-target (reference)", "lowest_acc": "lowest accuracy (check)",
         "lowest_val_acc": "lowest fold-9 accuracy (check)"}
POST_HOC = "post hoc, added after the first run (Dia, 2026-12-01)"
NOTE = {"lowest_val_acc": POST_HOC, "PS": "seed-unstable (A3, Stage 7)", "atc_target_gap": "reference only (sees unlabeled shifted signals)"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_table() -> pd.DataFrame:
    """The Stage 7 table in its saved row order, plus the Ch1 binary accuracy gap from metrics.json."""
    df = pd.read_csv(S7 / "pilot_table.csv")
    models = json.loads((S7 / "metrics.json").read_text())["models"]
    if len(df) != N_MODELS or set(df["model"]) != set(models):
        raise ValueError(f"expected the {N_MODELS} pilot models in both files, got {len(df)} / {len(models)}")
    gt = {n: models[n]["ground_truth"] for n in df["model"]}
    df["gap_binary_accuracy"] = [gt[n]["gap"]["ch1_binary_accuracy"] for n in df["model"]]
    for n, r in df.set_index("model").iterrows():                    # the two saved files must agree
        for col, v in (("gap_macro_auc", gt[n]["gap"]["macro_auc"]), ("gap_accuracy", gt[n]["gap"]["accuracy"]),
                       ("gap_macro_recall", gt[n]["gap"]["macro_recall"]),
                       ("auc_shift", gt[n]["shifted"]["macro_auc"]),
                       ("acc_in", gt[n]["in_distribution"]["accuracy"])):
            if abs(r[col] - v) > 1e-9:
                raise ValueError(f"{n} {col}: pilot_table {r[col]} vs metrics.json {v}")
    table = pd.DataFrame(json.loads((S7 / "metrics.json").read_text())["table"]).set_index("model").loc[df["model"]]
    for col in PREDICTORS + [c for c in TARGETS.values() if c != "gap_binary_accuracy"]:
        if not np.allclose(table[col].to_numpy(float), df[col].to_numpy(float), rtol=0, atol=1e-9):
            raise ValueError(f"{col}: pilot_table.csv and the table in metrics.json differ")
    for n, g in gt.items():
        d = g["in_distribution"]["ch1_binary_accuracy"] - g["shifted"]["ch1_binary_accuracy"]
        if abs(d - g["gap"]["ch1_binary_accuracy"]) > 1e-9:
            raise ValueError(f"{n}: binary accuracy gap is not in-distribution minus shifted")
    df["config"] = df["arch"] + "-" + df["rate"].astype(str)
    if df.groupby("config").size().ne(2).any() or df["config"].nunique() != 6:
        raise ValueError("expected 6 configurations with two seeds each")
    cols = list(TARGETS.values()) + PREDICTORS
    if not np.isfinite(df[cols].to_numpy(float)).all():
        raise ValueError("non-finite value in the Stage 7 table")
    return df


def sign(p: str, target: str) -> int:
    """Multiplier that makes rho positive when the predictor points the right way."""
    if target == DECISION:
        return -1 if p in PREDICTED_GAPS else 1
    return -1 if p in SCORES else 1


def subset(df: pd.DataFrame, group: str) -> pd.DataFrame:
    if group == "pooled":
        return df
    kind, _, val = group.partition("_")
    if kind == "rate":
        return df[df["rate"] == int(val)]
    if kind == "arch":
        return df[df["arch"] == val]
    if kind == "without":
        return df[df["arch"] != val]
    raise ValueError(group)


def draws(df: pd.DataFrame, unit: str, cfg: dict) -> np.ndarray:
    a = cfg["analysis"]
    if unit == "model":
        return stats.model_draws(len(df), a["bootstrap_resamples"], a["seed"])
    return stats.cluster_draws(df["config"], a["bootstrap_resamples"], a["seed"])


def correlations(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for group in ["pooled"] + SUBGROUPS:
        g = subset(df, group)
        idx = {u: draws(g, u, cfg) for u in UNITS}
        for target, tcol in TARGETS.items():
            y = g[tcol].to_numpy(float)
            for p in PREDICTORS:
                s, x = sign(p, target), g[p].to_numpy(float)
                r = {"target": target, "predictor": p, "group": group, "n": len(g), "rho": stats.spearman(x, y),
                     "rho_oriented": s * stats.spearman(x, y), "tau_oriented": s * stats.kendall(x, y),
                     "note": NOTE.get(p, ""),
                     "ci_note": "" if group == "pooled" else "too few units for a meaningful CI (Dia, 2026-12-01)"}
                for u in UNITS:
                    bx, by = x[idx[u]], y[idx[u]]
                    for stat, fn in (("rho", stats.spearman_rows), ("tau", stats.kendall_rows)):
                        c = stats.ci95(s * fn(bx, by))
                        r |= {f"{stat}_lo_{u}": c["lo"], f"{stat}_hi_{u}": c["hi"],
                              f"{stat}_undefined_{u}": c["n_undefined"]}
                rows.append(r)
    for target, tcol in TARGETS.items():
        for p in PREDICTORS:
            s = sign(p, target)
            
            dm = {c: (df[c] - df.groupby("arch")[c].transform("mean")).round(12) for c in (p, tcol)}
            vals = {"arch_means_removed": (stats.spearman(dm[p], dm[tcol]), stats.kendall(dm[p], dm[tcol]), len(df))}
            for a in ARCHS:
                g = subset(df, f"without_{a}")
                vals[f"without_{a}"] = (stats.spearman(g[p], g[tcol]), stats.kendall(g[p], g[tcol]), len(g))
            for group, (rho, tau, n) in vals.items():
                rows.append({"target": target, "predictor": p, "group": group, "n": n, "rho": rho,
                             "rho_oriented": s * rho, "tau_oriented": s * tau, "note": NOTE.get(p, "")})
    return pd.DataFrame(rows)


def comparisons(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    idx = {u: draws(df, u, cfg) for u in UNITS}
    rows = []
    for target, tcol in TARGETS.items():
        y = df[tcol].to_numpy(float)
        for sc in HEAD_SCORES:
            for cp in COMPARATORS:
                xs = sign(sc, target) * df[sc].to_numpy(float)
                xc = sign(cp, target) * df[cp].to_numpy(float)
                rs, rc, rsc = stats.spearman(xs, y), stats.spearman(xc, y), stats.spearman(xs, xc)
                r = {"target": target, "score": sc, "comparator": cp, "n": len(df), "rho_score": rs,
                     "rho_comparator": rc, "rho_score_comparator": rsc, "rho_diff": rs - rc}
                if target in GAPS:                                  
                    r["steiger_z"], r["steiger_p"] = stats.steiger_z(rs, rc, rsc, len(df))
                for u in UNITS:
                    bs = stats.spearman_rows(xs[idx[u]], y[idx[u]])
                    bc = stats.spearman_rows(xc[idx[u]], y[idx[u]])
                    c = stats.ci95(bs - bc)
                    ok = np.isfinite(bs) & np.isfinite(bc)
                    ahead = bs[ok] > bc[ok] + 1e-12
                    if target in GAPS:                               
                        ahead &= bs[ok] > 1e-12
                    r["ahead_rule"] = "rho larger and positive" if target in GAPS else "rho larger"
                    r |= {f"diff_lo_{u}": c["lo"], f"diff_hi_{u}": c["hi"], f"undefined_{u}": c["n_undefined"],
                          f"share_ahead_{u}": float(ahead.mean())}
                rows.append(r)
    return pd.DataFrame(rows)


def partials(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    idx = {u: draws(df, u, cfg) for u in UNITS}
    rows, x = [], df["CGS"].to_numpy(float)
    for given, target in PARTIALS:
        z, y, s = df[given].to_numpy(float), df[TARGETS[target]].to_numpy(float), sign("CGS", target)
        r = {"target": target, "predictor": "CGS", "given": given, "n": len(df),
             "note": POST_HOC if given == "val_acc" else "",
             "partial_rho_oriented": s * stats.partial_spearman(x, y, z)}
        for u in UNITS:
            c = stats.ci95(s * stats.partial_rows(x[idx[u]], y[idx[u]], z[idx[u]]))
            r |= {f"lo_{u}": c["lo"], f"hi_{u}": c["hi"], f"undefined_{u}": c["n_undefined"]}
        rows.append(r)
    return pd.DataFrame(rows)


def selection(df: pd.DataFrame) -> pd.DataFrame:
    y, arch = df[TARGETS[DECISION]].to_numpy(float), df["arch"].tolist()
    rules = [(p, p, sign(p, DECISION)) for p in PREDICTORS] + [(k, c, -1) for k, c in LOWEST.items()]
    rows = []
    for name, col, s in rules:
        x = df[col].to_numpy(float)
        r = {"selector": name, "rule": "pick higher" if s > 0 else "pick lower",
             "rho_oriented": s * stats.spearman(x, y), "note": NOTE.get(name, "")}
        for which, lab in (("all", "pooled"), ("same", "within_arch"), ("diff", "between_arch")):
            ok, n = stats.pairs_right(x, y, s, arch, which)
            r |= {f"right_{lab}": ok, f"pairs_{lab}": n, f"share_{lab}": ok / n}
        rows.append(r)
    return pd.DataFrame(rows)


def jsonable(df: pd.DataFrame) -> list[dict]:
    rec = df.to_dict(orient="records")
    return [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()} for r in rec]


def compute(cfg: dict) -> dict[str, pd.DataFrame]:
    df = load_table()
    return {"correlations": correlations(df, cfg), "comparisons": comparisons(df, cfg),
            "partial": partials(df, cfg), "selection": selection(df)}


def write_outputs(res: dict[str, pd.DataFrame], cfg: dict, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, d in res.items():
        d.to_csv(out / f"{k}.csv", index=False)
    a = cfg["analysis"]
    (out / "metrics.json").write_text(json.dumps(
        {"inputs_sha256": {f: sha256(S7 / f) for f in INPUTS},
         "bootstrap": {"resamples": a["bootstrap_resamples"], "seed": a["seed"], "units": UNITS},
         "sign_convention": "rho_oriented > 0: the predictor points the right way",
         **{k: jsonable(d) for k, d in res.items()}}, indent=1, allow_nan=False))


# ---------------------------------------------------------------- gate

KEYS = {"correlations": ["target", "predictor", "group"], "comparisons": ["target", "score", "comparator"],
        "partial": ["target", "predictor", "given"], "selection": ["selector"]}
CI_COLS = [f"{s}_{e}_{u}" for s in ("rho", "tau") for e in ("lo", "hi") for u in UNITS]


def required() -> dict[str, set]:
    """Every row PLAN.md Stage 8 asks for."""
    return {
        "correlations": {(t, p, g) for t in TARGETS for p in PREDICTORS for g in ["pooled"] + SUBGROUPS + POINT_ONLY},
        "comparisons": {(t, s, c) for t in TARGETS for s in HEAD_SCORES for c in COMPARATORS},
        "partial": {(t, "CGS", g) for g, t in PARTIALS},
        "selection": {(s,) for s in PREDICTORS + list(LOWEST)},
    }


def completeness(res: dict[str, pd.DataFrame]) -> list[str]:

    bad = []
    for k, need in required().items():
        got = [tuple(r) for r in res[k][KEYS[k]].itertuples(index=False, name=None)]
        if set(got) != need or len(got) != len(need):
            bad.append(f"{k}: {len(need - set(got))} missing, {len(set(got) - need)} unexpected, "
                       f"{len(got) - len(set(got))} duplicated rows")
    c, cmp_, par, sel = res["correlations"], res["comparisons"], res["partial"], res["selection"]
    finite = [
        ("correlations pooled", c[c["group"] == "pooled"], ["rho", "rho_oriented", "tau_oriented"] + CI_COLS),
        ("correlations within rate / architecture (point estimates)", c[c["group"].isin(SUBGROUPS)],
         ["rho", "rho_oriented", "tau_oriented"]),
        ("correlations architecture checks", c[c["group"].isin(POINT_ONLY)], ["rho", "rho_oriented", "tau_oriented"]),
        ("comparisons", cmp_, ["rho_score", "rho_comparator", "rho_diff"]
         + [f"{q}_{u}" for q in ("diff_lo", "diff_hi", "share_ahead") for u in UNITS]),
        ("comparisons Steiger", cmp_[cmp_["target"].isin(list(GAPS))], ["steiger_z", "steiger_p"]),
        ("partial", par, ["partial_rho_oriented"] + [f"{e}_{u}" for e in ("lo", "hi") for u in UNITS]),
        ("selection", sel, ["rho_oriented", "share_pooled", "share_within_arch", "share_between_arch"]),
    ]
    for lab, d, cols in finite:
        v = d[cols].to_numpy(float)
        if v.size == 0 or not np.isfinite(v).all():
            bad.append(f"{lab}: {int((~np.isfinite(v)).sum())} non-finite of {v.size}")
    return bad


def subgroup_flags(res: dict[str, pd.DataFrame]) -> list[str]:
    """Undefined values and undefined resamples; listed, not gated (the small groups are descriptive)."""
    c, flags = res["correlations"], []
    sub = c[c["group"].isin(SUBGROUPS)]
    cols = ["rho", "rho_oriented", "tau_oriented"] + CI_COLS
    nan = sub[~np.isfinite(sub[cols].to_numpy(float)).all(axis=1)]
    if len(nan):
        flags.append(f"{len(nan)} subgroup rows with an undefined value: "
                     + "; ".join(f"{r.target}/{r.predictor}/{r.group}" for r in nan.itertuples()))
    for u in UNITS:
        for g in ["pooled"] + SUBGROUPS:
            m = int(c.loc[c["group"] == g, [f"rho_undefined_{u}", f"tau_undefined_{u}"]].max().max())
            if m:
                flags.append(f"{g}: up to {m} undefined {u}-bootstrap resamples per correlation (left out of its CI)")
    for lab, d in (("comparisons", res["comparisons"]), ("partial", res["partial"])):
        for u in UNITS:
            m = int(d[f"undefined_{u}"].max())
            if m:
                flags.append(f"{lab}: up to {m} undefined {u}-bootstrap resamples per row (left out of its CI)")
    return flags


def reproducible(out: pathlib.Path) -> tuple[bool, str]:
    """Fresh process, same inputs: every output file byte-identical, and the inputs unchanged since the run."""
    saved = json.loads((out / "metrics.json").read_text())["inputs_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "stages.s08_main_analysis", "--recompute", tmp], cwd=ROOT, check=True)
        diff = [f for f in FILES if sha256(out / f) != sha256(pathlib.Path(tmp) / f)]
    changed = [f for f in INPUTS if sha256(S7 / f) != saved[f]]
    return not diff and not changed, f"differing outputs: {diff or 'none'}; changed inputs: {changed or 'none'}"


# ---------------------------------------------------------------- figures (saved analysis only)

def figures(df: pd.DataFrame, res: dict[str, pd.DataFrame], fig_dir: pathlib.Path) -> list[pathlib.Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from src.plots import BLUE, GRID, INK, MUTED, ORANGE

    markers = {"cnn18": "o", "transformer": "s", "hybrid": "^"}          # as in the M2 figures
    arch_label = {"cnn18": "CNN18", "transformer": "Transformer", "hybrid": "Hybrid"}
    fig_dir.mkdir(parents=True, exist_ok=True)

    def style(ax, axis="y"):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    # 1. forest: pooled rho with both CIs, primary and decision target
    c = res["correlations"]
    order = ["CGS", "LAS_enr", "CS", "PS", "acc_in", "auc_in", "val_acc", "atc_perturb_gap", "atc_target_gap"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, t in zip(axes, (PRIMARY, DECISION)):
        for k, p in enumerate(order):
            r = c[(c["target"] == t) & (c["predictor"] == p) & (c["group"] == "pooled")].iloc[0]
            for u, col, mk, dy in (("model", BLUE, "o", 0.15), ("config", ORANGE, "s", -0.15)):
                yv = len(order) - 1 - k + dy
                ax.plot([r[f"rho_lo_{u}"], r[f"rho_hi_{u}"]], [yv, yv], color=col, lw=2, solid_capstyle="round")
                ax.plot(r["rho_oriented"], yv, mk, ms=8, color=col, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.set_yticks(range(len(order)), [LABEL[p] for p in order][::-1])
        ax.set_title(f"{t} (n = {N_MODELS})", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("oriented Spearman rho (+ = points the right way)", fontsize=8, color=MUTED)
        style(ax, "x")
    handles = [Line2D([], [], color=col, lw=2, marker=mk, ms=8, markeredgecolor="white", label=lab)
               for col, mk, lab in ((BLUE, "o", "95% CI, resampling the 12 models"),
                                    (ORANGE, "s", "95% CI, resampling the 6 configurations"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Stage 8: each predictor against the two targets (exploratory)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(fig_dir / FIGURES[0], dpi=150)
    plt.close(fig)

    # 2. scatter: CGS, LAS_enr and accuracy against both targets
    cols = ["CGS", "LAS_enr", "acc_in", "val_acc"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for i, t in enumerate((PRIMARY, DECISION)):
        for j, p in enumerate(cols):
            ax = axes[i, j]
            for _, r in df.iterrows():
                ax.plot(r[p], r[TARGETS[t]], markers[r["arch"]], ms=8, color=BLUE if r["rate"] == 100 else ORANGE,
                        markeredgecolor="white", markeredgewidth=1.5)
            q = c[(c["target"] == t) & (c["predictor"] == p) & (c["group"] == "pooled")].iloc[0]
            ax.set_title(f"{LABEL[p]}: rho {q['rho']:+.2f}", fontsize=9, color=INK, loc="left")
            ax.set_xlabel(LABEL[p], fontsize=8, color=MUTED)
            ax.set_ylabel(t, fontsize=8, color=MUTED)
            style(ax)
    handles = ([Line2D([], [], ls="", marker="o", ms=8, color=cl, label=lb) for cl, lb in
                ((BLUE, "trained 100 Hz"), (ORANGE, "trained 500 Hz"))]
               + [Line2D([], [], ls="", marker=m, ms=8, color=MUTED, label=arch_label[a]) for a, m in markers.items()])
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Stage 8: CGS v1, LAS_enr and accuracy against the two targets (n = 12, unflipped rho; exploratory)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(fig_dir / FIGURES[1], dpi=150)
    plt.close(fig)

    # 3. pairs picked right on the decision target
    s = res["selection"].set_index("selector")
    order = ["CGS", "LAS_enr", "CS", "PS", "atc_perturb_gap", "atc_target_gap", "acc_in", "auc_in", "val_acc", "lowest_acc",
             "lowest_val_acc"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (lab, title) in zip(axes, (("pooled", "all pairs"), ("within_arch", "same architecture"),
                                       ("between_arch", "different architectures"))):
        for k, p in enumerate(order):
            yv, v = len(order) - 1 - k, s.loc[p, f"share_{lab}"]
            ax.barh(yv, v, height=0.6, color=BLUE)
            ax.text(v + 0.015, yv, f"{s.loc[p, f'right_{lab}']}/{s.loc[p, f'pairs_{lab}']}", va="center", fontsize=8,
                    color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        ax.axvline(0.5, color=MUTED, ls="--", lw=0.8)
        ax.set_xlim(0, 1.08)
        ax.set_yticks(range(len(order)), [LABEL[p] for p in order][::-1])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("share of pairs picked right (dashed: chance)", fontsize=8, color=MUTED)
        style(ax, "x")
    fig.suptitle("Stage 8: which model to deploy at the other rate (higher shifted macro-AUC; exploratory,"
                 " pairs share 12 models and are not independent)", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / FIGURES[2], dpi=150)
    plt.close(fig)
    return [fig_dir / f for f in FIGURES]





def main() -> None:
    require_approved(8)
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--recompute", metavar="DIR")
    args = ap.parse_args()
    cfg = load_config()
    if args.recompute:
        write_outputs(compute(cfg), cfg, pathlib.Path(args.recompute))
        return
    if args.smoke:
        cfg["analysis"]["bootstrap_resamples"] = 200
        tmp = pathlib.Path(tempfile.mkdtemp())
        res = compute(cfg)
        write_outputs(res, cfg, tmp)
        figures(load_table(), res, tmp)
        log(f"smoke outputs in {tmp}; completeness problems: {completeness(res) or 'none'}")
        return

    t0 = time.time()
    out, fig_dir = stage_dir(8), ROOT / "reports" / "figures"
    a = cfg["analysis"]
    log(f"Stage 8 analysis: {N_MODELS} models, {a['bootstrap_resamples']} resamples, seed {a['seed']}")
    res = compute(cfg)
    write_outputs(res, cfg, out)
    (out / "deviations.md").write_text(DEVIATIONS)
    log(f"analysis files written ({time.time() - t0:.1f} s)")
    figs = figures(load_table(), res, fig_dir)
    figs_ok = len(figs) == len(FIGURES) and all(
        f.exists() and f.stat().st_size > 0 and f.stat().st_mtime >= t0 - 1 for f in figs)
    log("recomputing in a fresh process")
    same, why = reproducible(out)
    problems = completeness(res)
    pd.set_option("display.width", 220, "display.max_columns", 50, "display.max_rows", 500)
    c = res["correlations"]
    print(c.loc[c["group"] == "pooled", ["target", "predictor", "rho_oriented", "tau_oriented", "rho_lo_model",
                                         "rho_hi_model", "rho_lo_config", "rho_hi_config"]].round(3).to_string(index=False))
    for k in ("comparisons", "partial", "selection"):
        print(res[k].round(3).to_string(index=False))
    n_rows = sum(len(v) for v in required().values())
    checks = [check("every analysis produced", not problems, "==", True,
                    "; ".join(problems) or f"{n_rows} required rows present, pooled values finite"),
              check("re-run from the saved Stage 7 files reproduces every number exactly", same, "==", True, why),
              check("figures saved", figs_ok, "==", True, ", ".join(FIGURES))]
    flags = subgroup_flags(res) + [
        "PS: seed-unstable (A3, Stage 7); reported with the flag, not used on its own",
        "exploratory: CGS v1 and both targets were chosen or changed on these 12 models",
        "post hoc: the fold-9 accuracy partials and the lowest-fold-9-accuracy rule were added after the first run"]
    artifacts = ([f"results/s8/{f}" for f in FILES + ["deviations.md", "gate.json"]]
                 + [f"reports/figures/{f}" for f in FIGURES])
    if (out / "run.log").exists() and (out / "run.log").stat().st_mtime >= t0 - 5:
        artifacts.append("results/s8/run.log")
    else:
        flags.append("results/s8/run.log missing or from an earlier run")
    log(f"runtime {time.time() - t0:.1f} s")
    write_gate(8, checks, flags, artifacts)


if __name__ == "__main__":
    main()
