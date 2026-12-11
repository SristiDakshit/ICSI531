"""Stage 7: pilot analysis.

Pilot = CNN18 and Transformer x {100, 500 Hz} x seeds {0, 1} (Stages 2, 5) + Hybrid x {100, 500 Hz}, seed 0
(Stage 6), seeds 0 and 1 (hybrid seed 1: stages/s06b_hybrid_seed1.py). For each model:
  ground truth (fold 10, labels used here only): in-distribution and shifted metrics at native length, gaps;
  indicators (fold-9 probes, training rate, no labels): LAS, LAS_enr, PS, CS, CGS v1 (config rule);
  baseline v0, ATC-MC: threshold fitted on fold 9 at the training rate (source labels); estimates on the
  perturbed PS/CS probes (ATC-perturb, head-to-head) and on unlabeled fold-9 signals at the other rate
  (ATC-target, reference only: it sees the shift);
  training features (exploratory) from the saved history and checkpoint.
Then Spearman correlations of every predictor with the gaps, pooled (n = 12) and within each training rate
(n = 6, descriptive), leave-one-model-out ranges, the A3-A5 gate and the M2 figures.

"""
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src import baselines, data, probes, protocol, train
from src.config import ROOT, load_config, native_length
from src.gates import check, require_approved, stage_dir, write_gate
from src.models.cnn18 import CNN18
from src.models.hybrid import Hybrid
from src.models.transformer import Transformer

# Gate thresholds
A3_FACTOR = 0.5             # median |s0 - s1| <= 0.5 x SD of the 6 configuration means
A4_RHO_MIN = 0.5            # at least one A3-eligible of LAS_enr, PS, CS, CGS: |Spearman rho| >= 0.5 with the accuracy gap
A5_RANGE_MIN = 10.0         # range of the accuracy gap >= 10 points

COLLAPSE_FLAG = 0.90        
ACC_PROXY_RHO = 0.8         # flag a training feature whose |rho| with in-distribution accuracy exceeds this
TOO_GOOD_RHO = 0.95         
S4_TOL = 0.005              # CNN-*-s0 gaps must match Stage 4 (MPS is not bit-deterministic)
IG_BATCH = 2
SMOKE_N = 50
LAST_K = 10                 # training feature: SD of val macro-AUC over the last 10 epochs

GATE_INDICATORS = ["LAS_enr", "PS", "CS", "CGS"]          # CGS = CGS v1, the frozen config rule
A3_GATED = "CGS"            
TARGETS = {"accuracy": "gap_accuracy", "macro_recall": "gap_macro_recall", "macro_auc": "gap_macro_auc"}

# (name, arch, rate, seed, checkpoint, history), checkpoints and histories as saved by Stages 2, 5, 6.
MODELS = [
    ("CNN-100-s0", "cnn18", 100, 0, "s2/cnn18_100.pt", "s2/history_100.csv"),
    ("CNN-100-s1", "cnn18", 100, 1, "s5/cnn18_100_s1.pt", "s5/history_cnn18_100_s1.csv"),
    ("CNN-500-s0", "cnn18", 500, 0, "s2/cnn18_500.pt", "s2/history_500.csv"),
    ("CNN-500-s1", "cnn18", 500, 1, "s5/cnn18_500_s1.pt", "s5/history_cnn18_500_s1.csv"),
    ("TF-100-s0", "transformer", 100, 0, "s5/transformer_100_s0.pt", "s5/history_transformer_100_s0.csv"),
    ("TF-100-s1", "transformer", 100, 1, "s5/transformer_100_s1.pt", "s5/history_transformer_100_s1.csv"),
    ("TF-500-s0", "transformer", 500, 0, "s5/transformer_500_s0.pt", "s5/history_transformer_500_s0.csv"),
    ("TF-500-s1", "transformer", 500, 1, "s5/transformer_500_s1.pt", "s5/history_transformer_500_s1.csv"),
    ("Hybrid-100-s0", "hybrid", 100, 0, "s6/hybrid_100_s0.pt", "s6/history_hybrid_100_s0.csv"),
    ("Hybrid-500-s0", "hybrid", 500, 0, "s6/hybrid_500_s0.pt", "s6/history_hybrid_500_s0.csv"),
    ("Hybrid-100-s1", "hybrid", 100, 1, "s6/hybrid_100_s1.pt", "s6/history_hybrid_100_s1.csv"),
    ("Hybrid-500-s1", "hybrid", 500, 1, "s6/hybrid_500_s1.pt", "s6/history_hybrid_500_s1.csv"),
]
BUILD = {"cnn18": CNN18, "transformer": Transformer, "hybrid": Hybrid}
A3_CONFIGS = [("cnn18", 100), ("cnn18", 500), ("transformer", 100), ("transformer", 500),
              ("hybrid", 100), ("hybrid", 500)]


TRAIN_FEATURES = ["best_epoch_frac", "auc_drop", "auc_sd_last10", "top_share_best", "train_loss_best",
                  "val_auc_best", "val_recall_best"]
ACCURACY_LIKE = {"val_auc_best", "val_recall_best"}       
COMPONENTS = {
    "LAS_enr*": "config rule (Stage 3)",
    "PS*": "config rule (Stage 3)",
    "CS*": "config rule (Stage 3)",
    "drop*": "1 - clip(auc_drop / 0.10, 0, 1): less overfitting after the kept epoch",
    "best_epoch*": "best_epoch / epochs: later peak",
    "top_share*": "1 - clip((top_share_best - 0.2) / 0.8, 0, 1): less concentrated validation predictions",
}
COMBOS = {
    "CGS v1 (LAS, PS, CS)": ["LAS_enr*", "PS*", "CS*"],
    "LAS, PS, drop": ["LAS_enr*", "PS*", "drop*"],
    "LAS, PS, best epoch": ["LAS_enr*", "PS*", "best_epoch*"],
    "LAS, CS, top share": ["LAS_enr*", "CS*", "top_share*"],
    "LAS, PS, CS, drop": ["LAS_enr*", "PS*", "CS*", "drop*"],
}



def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(arch: str, rate: int, seed: int, ckpt: str, cfg: dict) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(ROOT / "results" / ckpt, map_location="cpu")
    if (ck["arch"], ck["rate"], ck["seed"]) != (arch, rate, seed):
        raise ValueError(f"{ckpt}: checkpoint is {ck['arch']} {ck['rate']} Hz seed {ck['seed']}")
    model = BUILD[arch](cfg["training"]["output"], len(cfg["data"]["classes"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(train.device()).eval(), {"best_epoch": int(ck["best_epoch"])}


def training_features(hist: pd.DataFrame, best_epoch: int, epochs: int) -> dict:
    """Source-domain training-dynamics features (folds 1-9 at the training rate only)."""
    kept = int(hist.loc[hist["best"].eq(True), "epoch"].iloc[-1])
    if kept != best_epoch or int(hist["epoch"].max()) != epochs:
        raise ValueError(f"history disagrees with checkpoint: kept {kept} vs {best_epoch}, "
                         f"{hist['epoch'].max()} epochs vs {epochs}")
    b = hist.loc[hist["epoch"] == kept].iloc[0]
    auc = hist["val_macro_auc"].to_numpy()
    return {"best_epoch": kept, "best_epoch_frac": kept / epochs,
            "auc_drop": float(auc.max() - auc[-1]),
            "auc_sd_last10": float(np.std(auc[-LAST_K:], ddof=1)),
            "top_share_best": float(b["val_most_common_class_share"]),
            "train_loss_best": float(b["train_loss"]),
            "val_auc_best": float(b["val_macro_auc"]),
            "val_recall_best": float(b["val_macro_recall"])}


def components(row: dict) -> dict:
    """Fixed-bound [0, 1] components for the exploratory CGS candidates (never scaled across models)."""
    return {"LAS_enr*": row["LAS_enr*"], "PS*": row["PS*"], "CS*": row["CS*"],
            "drop*": 1 - float(np.clip(row["auc_drop"] / 0.10, 0, 1)),
            "best_epoch*": row["best_epoch_frac"],
            "top_share*": 1 - float(np.clip((row["top_share_best"] - 0.2) / 0.8, 0, 1))}


def smoke_subset(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.concatenate([np.flatnonzero(y == c)[:SMOKE_N // n_classes] for c in range(n_classes)])


def gap(ind: dict, sh: dict) -> dict:
    out = {k: ind[k] - sh[k] for k in ["accuracy", "macro_recall", "macro_auc", "ch1_binary_accuracy"]}
    out["per_class_accuracy"] = [a - b if a is not None and b is not None else None
                                 for a, b in zip(ind["per_class_accuracy"], sh["per_class_accuracy"])]
    return out


def gap_ci(pred_in: np.ndarray, pred_sh: np.ndarray, y: np.ndarray, cfg: dict) -> list[float]:
    """Paired bootstrap 95% CI of the accuracy gap over test records (as Stages 3-4)."""
    a = cfg["analysis"]
    d = (pred_in == y).astype(float) - (pred_sh == y).astype(float)
    idx = np.random.default_rng(a["seed"]).integers(0, len(d), size=(a["bootstrap_resamples"], len(d)))
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def loo_range(x, y) -> list[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = [rho(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    return [float(np.nanmin(r)), float(np.nanmax(r))] if np.isfinite(r).any() else [float("nan")] * 2


def correlations(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    rows = []
    for p in predictors:
        for tname, tcol in TARGETS.items():
            r = {"predictor": p, "target": tname, "rho_pooled": rho(df[p], df[tcol]),
                 "loo_min": np.nan, "loo_max": np.nan}
            r["loo_min"], r["loo_max"] = loo_range(df[p], df[tcol])
            for rate in (100, 500):
                s = df[df["rate"] == rate]
                r[f"rho_{rate}"] = rho(s[p], s[tcol])
            rows.append(r)
    return pd.DataFrame(rows)


def a3_eligible(a3: dict) -> dict:
    """A3 as amended (Dia, 2026-11-05): per indicator, True when median |s0 - s1| <= the limit."""
    return {ind: bool(a["median_abs_seed_diff"] <= a["limit"]) for ind, a in a3.items()}


def a4_pick(a4_vals: dict, eligible: dict) -> str | None:
    """Indicator with the largest finite |rho| among those that pass A3 (None if there is none)."""
    ok = {k: v for k, v in a4_vals.items() if eligible.get(k) and np.isfinite(v)}
    return max(ok, key=lambda k: abs(ok[k])) if ok else None


def a3_noise_floor(df: pd.DataFrame, ind: str) -> dict:
    diffs, means = [], []
    for arch, rate in A3_CONFIGS:
        s = df[(df["arch"] == arch) & (df["rate"] == rate)].set_index("seed")[ind]
        diffs.append(abs(float(s[0]) - float(s[1])))
        means.append(float((s[0] + s[1]) / 2))
    med, sd = float(np.median(diffs)), float(np.std(means, ddof=1))
    return {"median_abs_seed_diff": med, "sd_config_means": sd, "limit": A3_FACTOR * sd,
            "diffs": dict(zip([f"{a}-{r}" for a, r in A3_CONFIGS], diffs)),
            "config_means": dict(zip([f"{a}-{r}" for a, r in A3_CONFIGS], means))}


# ---------------------------------------------------------------- figures

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
MARKERS = {"cnn18": "o", "transformer": "s", "hybrid": "^"}
ARCH_LABEL = {"cnn18": "CNN18", "transformer": "Transformer", "hybrid": "Hybrid"}


def scatter_grid(df: pd.DataFrame, cols: list[tuple[str, str]], corr: pd.DataFrame, title: str,
                 path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(cols)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.0 * nrow + 0.6), squeeze=False)
    y = 100 * df["gap_accuracy"]
    for ax, (col, label) in zip(axes.ravel(), cols):
        for _, r in df.iterrows():
            ax.plot(r[col], 100 * r["gap_accuracy"], MARKERS[r["arch"]], ms=8,
                    color=BLUE if r["rate"] == 100 else ORANGE, markeredgecolor="white", markeredgewidth=1.5)
        c = corr[(corr["predictor"] == col) & (corr["target"] == "accuracy")].iloc[0]
        ax.set_title(f"{label}\nrho {c['rho_pooled']:+.2f} (100 Hz {c['rho_100']:+.2f}, 500 Hz {c['rho_500']:+.2f})",
                     fontsize=8, color=INK, loc="left")
        ax.set_xlabel(label, fontsize=8, color=MUTED)
        ax.set_ylabel("accuracy gap (points)", fontsize=8, color=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(min(0, y.min() - 5), y.max() + 5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles = ([Line2D([], [], ls="", marker="o", ms=8, color=c, label=l) for c, l in
                ((BLUE, "trained 100 Hz, tested 500 Hz"), (ORANGE, "trained 500 Hz, tested 100 Hz"))]
               + [Line2D([], [], ls="", marker=m, ms=8, color=MUTED, label=ARCH_LABEL[a]) for a, m in MARKERS.items()])
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records / probes, temp dir, no gate")
    args = ap.parse_args()

    require_approved(7)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    recipe = train.check_recipe(cfg)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s7_smoke_")) if args.smoke else stage_dir(7)
    fig_dir = out / "figures" if args.smoke else ROOT / "reports" / "figures"
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    rates = cfg["data"]["rates_hz"]
    pert_names = [p[0] for p in protocol.perturbation_list(cfg)]
    log(f"output {out}; device {train.device()}; perturbations {pert_names}" + ("  [SMOKE]" if args.smoke else ""))

    table = data.label_table(cfg)
    X = {r: data.load_rate(r, cfg, table) for r in rates}
    pr = probes.load_probes(ROOT / "results" / "s1" / "probe_ids.json")
    las_ids, ps_ids = pr["las_ecg_ids"], pr["ps_cs_ecg_ids"]
    if pr["fold"] != cfg["probes"]["fold"] or not (table.loc[ps_ids, "strat_fold"] == cfg["probes"]["fold"]).all() \
            or not set(las_ids) <= set(ps_ids):
        raise ValueError("probe ids are not the configured probe fold, or LAS probes are not inside PS/CS probes")
    test = {r: data.split_arrays(X[r], table, "test") for r in rates}
    val = {r: data.split_arrays(X[r], table, "val") for r in rates}
    if not np.array_equal(test[100][2], test[500][2]) or not np.array_equal(val[100][2], val[500][2]):
        raise ValueError("test or val records differ between rates")
    if set(cfg["data"]["folds"]["test"]) & {cfg["probes"]["fold"]} or set(val[100][2]) & set(test[100][2]):
        raise ValueError("probe/val fold overlaps the test fold")
    y_test, y_val = test[100][1], val[100][1]
    s1 = np.load(ROOT / "results" / "s1" / "probe_masks.npz")
    if not np.array_equal(s1["ecg_id"][:len(las_ids)], las_ids):
        raise ValueError("LAS probe order differs from Stage 1's probe_masks.npz")
    masks = {r: (s1[f"mask_{r}"][:len(las_ids)], s1[f"kept_{r}"][:len(las_ids)]) for r in rates}
    if args.smoke:
        las_ids, ps_ids = las_ids[:SMOKE_N], ps_ids[:SMOKE_N]
        masks = {r: (m[:SMOKE_N], k[:SMOKE_N]) for r, (m, k) in masks.items()}
        ts, vs = smoke_subset(y_test, n_classes), smoke_subset(y_val, n_classes)
        test = {r: (v[0][ts], v[1][ts], v[2][ts]) for r, v in test.items()}
        val = {r: (v[0][vs], v[1][vs], v[2][vs]) for r, v in val.items()}
        y_test, y_val = test[100][1], val[100][1]
    coverage = {r: protocol.probe_coverage(*masks[r]) for r in rates}
    X_las = {r: data.rows_for_ids(X[r], table, las_ids) for r in rates}
    X_ps = {r: data.rows_for_ids(X[r], table, ps_ids) for r in rates}
    log(f"test {test[100][0].shape}/{test[500][0].shape}, val {val[100][0].shape}/{val[500][0].shape}, "
        f"LAS probes {len(las_ids)}, PS/CS probes {len(ps_ids)}, coverage "
        + ", ".join(f"{r} Hz {coverage[r]:.3f}" for r in rates))
    (out / "deviations.md").write_text("# Stage 7 deviations and implementation choices\n\n"
                                       + "\n".join(DEVIATIONS) + "\n")

    # perturbed PS/CS probe inputs are model-independent: build once per rate
    t0 = time.time()
    pert_inputs = {r: protocol.perturbed_inputs(X_ps[r], r, cfg) for r in rates}
    log(f"perturbed probe inputs built in {time.time() - t0:.1f}s")

    s4_all = json.loads((ROOT / "results" / "s4" / "metrics.json").read_text())
    s4, s4_ind = s4_all["gap"], s4_all["indicators"]
    earlier = {}                                    # in-distribution test metrics saved by Stages 2, 5, 6
    for st, f, key_of in (("s2", "metrics.json", lambda n: n.rsplit("-s0", 1)[0]), ("s5", "metrics.json", lambda n: n),
                          ("s6", "metrics.json", lambda n: n), ("s6", "metrics_seed1.json", lambda n: n)):
        mm = json.loads((ROOT / "results" / st / f).read_text())["models"]
        for name, *_ in MODELS:
            if key_of(name) in mm and name not in earlier:
                earlier[name] = (st, mm[key_of(name)]["test_in_distribution"])
    rows, per_model, flags = [], {}, []
    for name, arch, rate, seed, ckpt, hist_file in MODELS:
        other = [r for r in rates if r != rate][0]
        model, info = load_model(arch, rate, seed, ckpt, cfg)
        t_m = time.time()

        # ground truth: fold 10, native length (labels used here only)
        p_in = protocol.predict_proba(model, test[rate][0], rate)
        p_sh = protocol.predict_proba(model, test[other][0], other)
        m_in, m_sh = protocol.metrics(p_in, y_test, n_classes), protocol.metrics(p_sh, y_test, n_classes)
        g = gap(m_in, m_sh)
        sh_counts = np.bincount(p_sh.argmax(1), minlength=n_classes)
        top_cls = int(sh_counts.argmax())
        gt = {"in_distribution": m_in, "shifted": m_sh, "gap": g,
              "gap_accuracy_ci95": gap_ci(p_in.argmax(1), p_sh.argmax(1), y_test, cfg),
              "shifted_pred_counts": sh_counts.tolist(), "shifted_top_class": classes[top_cls],
              "test_prevalence_of_shifted_top_class": float((y_test == top_cls).mean())}
        if m_sh["most_common_class_share"] > COLLAPSE_FLAG:
            flags.append(f"{name}: shifted-test collapse, {m_sh['most_common_class_share']:.3f} of predictions on "
                         f"{other} Hz input are {classes[top_cls]}")
        if name in earlier and not args.smoke:
            st, e = earlier[name]
            d_in = max(abs(m_in["accuracy"] - e["accuracy"]), abs(m_in["macro_auc"] - e["macro_auc"]))
            gt["matches_saved_in_distribution"] = {"stage": st, "max_abs_diff": d_in, "ok": bool(d_in <= S4_TOL)}
            if d_in > S4_TOL:
                flags.append(f"{name}: in-distribution test accuracy/AUC differ from {st} by {d_in:.4f} (> {S4_TOL})")
        elif not args.smoke:
            flags.append(f"{name}: no saved in-distribution metrics found to cross-check")
        s4_key = {"CNN-100-s0": "CNN-100", "CNN-500-s0": "CNN-500"}.get(name)
        if s4_key and not args.smoke:
            d = abs(g["accuracy"] - s4[s4_key]["gap"]["accuracy"])
            gt["matches_stage4_gap"] = bool(d <= S4_TOL)
            gt["stage4_gap_accuracy"] = s4[s4_key]["gap"]["accuracy"]
            if d > S4_TOL:
                flags.append(f"{name}: accuracy gap {g['accuracy']:.4f} differs from Stage 4 "
                             f"{s4[s4_key]['gap']['accuracy']:.4f} by more than {S4_TOL}")

        # indicators at the training rate, fold-9 probes (no labels)
        ig = protocol.ig_attributions(model, X_las[rate], rate, cfg, batch_size=IG_BATCH)
        las = protocol.las_model(ig, *masks[rate])
        p0 = protocol.predict_proba(model, X_ps[rate], rate)
        p_pert = {k: protocol.predict_proba(model, v, rate) for k, v in pert_inputs[rate].items()}
        pc = protocol.ps_cs_from_probs(p0, p_pert, cfg["indicators"]["cs_cap"])
        cg = protocol.cgs(las["LAS_enr"], coverage[rate], pc["PS"], pc["CS"], cfg)
        if s4_key and not args.smoke:                # Gaussian noise must be the Stage 4 noise
            gd = {k: max(abs(pc["per_perturbation"][k][m] - s4_ind[s4_key]["per_perturbation"][k][m])
                         for m in ("pred_unchanged", "conf_ratio"))
                  for k in pc["per_perturbation"] if k.startswith("noise ")}
            gt["gaussian_matches_stage4"] = {"max_abs_diff": gd, "ok": bool(max(gd.values()) <= S4_TOL)}
            if max(gd.values()) > S4_TOL:
                flags.append(f"{name}: Gaussian-noise PS/CS rows differ from Stage 4 ({gd}); noise not reproduced")

        # baseline v0: ATC-MC (threshold on fold 9 at the training rate, source labels)
        p_val = protocol.predict_proba(model, val[rate][0], rate)
        val_acc = float((p_val.argmax(1) == y_val).mean())
        t_atc = baselines.atc_threshold(baselines.confidence(p_val), p_val.argmax(1) == y_val)
        atc_self = baselines.atc_estimate(baselines.confidence(p_val), t_atc)
        if abs(atc_self - val_acc) > 0.01:
            flags.append(f"{name}: ATC threshold miscalibrated on fold 9 (estimate {atc_self:.4f} vs accuracy "
                         f"{val_acc:.4f}; ties in confidence)")
        est_pert = {k: baselines.atc_estimate(baselines.confidence(v), t_atc) for k, v in p_pert.items()}
        est_probe = baselines.atc_estimate(baselines.confidence(p0), t_atc)
        p_val_other = protocol.predict_proba(model, val[other][0], other)       # unlabeled, other rate
        est_target = baselines.atc_estimate(baselines.confidence(p_val_other), t_atc)
        atc = {"threshold": t_atc, "val_accuracy": val_acc, "self_estimate_fold9": atc_self, "estimate_clean_probes": est_probe,
               "estimate_per_perturbation": est_pert, "estimate_perturb": float(np.mean(list(est_pert.values()))),
               "estimate_target": est_target}

        # training features (exploratory; source domain only)
        hist = pd.read_csv(ROOT / "results" / hist_file)
        tf = training_features(hist, info["best_epoch"], recipe["epochs"])

        row = {"model": name, "arch": arch, "rate": rate, "seed": seed,
               "acc_in": m_in["accuracy"], "recall_in": m_in["macro_recall"], "auc_in": m_in["macro_auc"],
               "acc_shift": m_sh["accuracy"], "recall_shift": m_sh["macro_recall"], "auc_shift": m_sh["macro_auc"],
               "gap_accuracy": g["accuracy"], "gap_macro_recall": g["macro_recall"], "gap_macro_auc": g["macro_auc"],
               "shift_top_share": m_sh["most_common_class_share"], "shift_top_class": classes[top_cls],
               "LAS": las["LAS"], "LAS_enr": las["LAS_enr"], "LAS_n_used": las["n_used"],
               "PS": pc["PS"], "CS": pc["CS"], "LAS_enr*": cg["LAS_enr*"], "PS*": cg["PS*"], "CS*": cg["CS*"],
               "CGS": cg["CGS"], "val_acc": val_acc,
               "atc_perturb_gap": val_acc - atc["estimate_perturb"], "atc_target_gap": val_acc - est_target,
               **tf}
        comp = components(row)
        row.update({k: v for k, v in comp.items() if k not in row})
        for cname, parts in COMBOS.items():
            row[cname] = float(np.mean([comp[p] for p in parts]))
        rows.append(row)
        per_model[name] = {"arch": arch, "rate": rate, "seed": seed, "checkpoint": ckpt, "history": hist_file,
                           "ground_truth": gt, "LAS": las, "PS_CS": pc, "CGS_v1": cg, "ATC": atc,
                           "training_features": tf, "ig_finite": bool(np.isfinite(ig).all()),
                           "ig_all_retained_used": bool(las["n_used"] == masks[rate][1].sum()),
                           "seconds": round(time.time() - t_m, 1)}
        log(f"{name}: acc {m_in['accuracy']:.3f} -> {m_sh['accuracy']:.3f} (gap {100 * g['accuracy']:+.1f} pts, "
            f"shifted top {classes[top_cls]} {m_sh['most_common_class_share']:.2f}) | AUC {m_in['macro_auc']:.3f} -> "
            f"{m_sh['macro_auc']:.3f} | LAS_enr {las['LAS_enr']:.3f} PS {pc['PS']:.3f} CS {pc['CS']:.3f} "
            f"CGS {cg['CGS']:.3f} | ATC val {val_acc:.3f} perturb {atc['estimate_perturb']:.3f} target "
            f"{est_target:.3f} | best ep {tf['best_epoch']} drop {tf['auc_drop']:.3f} | {time.time() - t_m:.0f}s")
        log(f"{name}: per perturbation (unchanged / conf ratio) " + ", ".join(
            f"{k} {v['pred_unchanged']:.3f}/{v['conf_ratio']:.3f}" for k, v in pc["per_perturbation"].items()))
        del model
        if train.device().type == "mps":
            torch.mps.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out / "pilot_table.csv", index=False)

    # ------------------------------------------------ correlations
    main_preds = ["LAS_enr", "PS", "CS", "CGS", "acc_in", "val_acc", "atc_perturb_gap", "atc_target_gap"]
    combo_preds = list(COMBOS)
    corr = correlations(df, main_preds + TRAIN_FEATURES + ["drop*", "best_epoch*", "top_share*"]
                        + combo_preds[1:])
    corr.to_csv(out / "correlations.csv", index=False)
    feat_vs_acc = {f: rho(df[f], df["acc_in"]) for f in TRAIN_FEATURES + ["LAS_enr", "PS", "CS", "CGS"]}
    acc_corr = corr[corr["target"] == "accuracy"].set_index("predictor")
    log(f"Spearman rho with the accuracy gap (pooled n={len(df)} [LOO range] | 100 Hz | 500 Hz):")
    for p, r in acc_corr.iterrows():
        log(f"  {p:<24} {r['rho_pooled']:+.3f} [{r['loo_min']:+.2f}, {r['loo_max']:+.2f}] | "
            f"{r['rho_100']:+.3f} | {r['rho_500']:+.3f}")

    # ------------------------------------------------ flags (reported, never gate)
    flags.append(f"training features {sorted(ACCURACY_LIKE)} are in-distribution performance (fold 9); "
                 f"reported, but accuracy-like if used in CGS")
    for f in TRAIN_FEATURES:
        if abs(feat_vs_acc[f]) > ACC_PROXY_RHO:
            flags.append(f"training feature {f}: |rho| {abs(feat_vs_acc[f]):.2f} with in-distribution accuracy "
                         f"(> {ACC_PROXY_RHO}); treat as an accuracy proxy")
    for p, r in acc_corr.iterrows():
        if np.isfinite(r["rho_pooled"]) and abs(r["rho_pooled"]) >= TOO_GOOD_RHO:
            flags.append(f"{p}: pooled |rho| {abs(r['rho_pooled']):.2f} with the accuracy gap looks too good for "
                         f"n = {len(df)}; check for a rate or class-collapse confound")
        if p in GATE_INDICATORS + ["acc_in"]:
            w = [r["rho_100"], r["rho_500"]]
            if np.isfinite(r["rho_pooled"]) and abs(r["rho_pooled"]) >= A4_RHO_MIN and all(np.isfinite(w)) \
                    and all(np.sign(v) != np.sign(r["rho_pooled"]) or abs(v) < 0.3 for v in w):
                flags.append(f"{p}: pooled rho {r['rho_pooled']:+.2f} is not seen within either rate "
                             f"(100 Hz {w[0]:+.2f}, 500 Hz {w[1]:+.2f}); likely separates the two rates, "
                             f"not models")
    rate_sep = {p: float(df.loc[df["rate"] == 500, p].mean() - df.loc[df["rate"] == 100, p].mean())
                for p in GATE_INDICATORS + ["gap_accuracy"]}
    for name, pm in per_model.items():
        if not (pm["ig_finite"] and pm["ig_all_retained_used"]):
            flags.append(f"{name}: IG not finite or not every retained LAS probe used")
    finite = bool(np.isfinite(df[["LAS_enr", "PS", "CS", "CGS", "gap_accuracy", "atc_perturb_gap",
                                  "atc_target_gap"]].to_numpy(float)).all())
    if not finite:
        bad = df.loc[~np.isfinite(df[["LAS_enr", "PS", "CS", "CGS", "gap_accuracy", "atc_perturb_gap",
                                      "atc_target_gap"]].to_numpy(float)).all(1), "model"].tolist()
        raise RuntimeError(f"NaN or infinite indicator, baseline or gap for {bad}; no gate written")

    # ------------------------------------------------ figures
    fig_files = []
    figs = [
        ("M2_indicators_vs_gap.png", f"Stage 7 pilot (n = {len(df)}): predictors vs accuracy gap under the rate shift",
         [("LAS_enr", "LAS_enr"), ("PS", "PS"), ("CS", "CS"), ("CGS", "CGS v1"),
          ("acc_in", "in-distribution accuracy"), ("val_acc", "fold-9 accuracy (training rate)"),
          ("atc_perturb_gap", "ATC-perturb predicted gap"),
          ("atc_target_gap", "ATC-target predicted gap (reference)")]),
        ("M2_training_features_vs_gap.png", "Stage 7 pilot, exploratory: training features vs accuracy gap",
         [(f, f) for f in TRAIN_FEATURES]),
        ("M2_cgs_candidates_vs_gap.png", "Stage 7 pilot, exploratory: CGS candidates vs accuracy gap",
         [(c, c) for c in combo_preds]),
    ]
    corr_all = pd.concat([corr, correlations(df, [combo_preds[0]])])
    for fname, title, cols in figs:
        scatter_grid(df, cols, corr_all, title, fig_dir / fname)
        fig_files.append(str((fig_dir / fname).relative_to(ROOT)) if not args.smoke else str(fig_dir / fname))
    log(f"figures: {fig_files}")

    # ------------------------------------------------ gate
    a3 = {} if args.smoke else {ind: a3_noise_floor(df, ind) for ind in GATE_INDICATORS}
    for ind, a in a3.items():
        if a["sd_config_means"] == 0:
            flags.append(f"A3 {ind}: the {len(A3_CONFIGS)} configuration means are identical (SD 0), so A3 passes only trivially")
    eligible = a3_eligible(a3)
    for ind, ok in eligible.items():
        if not ok and ind != A3_GATED:
            flags.append(f"A3 {ind}: seed-unstable (median |s0-s1| {a3[ind]['median_abs_seed_diff']:.4f} > limit "
                         f"{a3[ind]['limit']:.4f}); not used on its own, excluded from A4 (A3 amended 2026-11-05)")
    a4_vals = {ind: acc_corr.loc[ind, "rho_pooled"] for ind in GATE_INDICATORS}
    a4_best = a4_pick(a4_vals, eligible)
    a5 = float(100 * (df["gap_accuracy"].max() - df["gap_accuracy"].min()))

    metrics_out = {"models": per_model, "table": rows, "perturbations": pert_names,
                   "coverage_ref": coverage, "correlations": corr.to_dict(orient="records"),
                   "rho_with_in_distribution_accuracy": feat_vs_acc, "rate_separation_500_minus_100": rate_sep,
                   "a3": a3, "a3_eligible": eligible, "a4_rhos": a4_vals, "a5_range_points": a5, "combos": COMBOS, "components": COMPONENTS,
                   "n_test": int(len(y_test)), "n_val": int(len(y_val)), "smoke": args.smoke,
                   "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics_out, indent=1, default=float))
    log(f"A5 range {a5:.1f} points; A4 rhos " + ", ".join(f"{k} {v:+.3f}" for k, v in a4_vals.items()))
    for ind, a in a3.items():
        log(f"A3 {ind}: median |s0-s1| {a['median_abs_seed_diff']:.4f} vs 0.5 x SD {a['limit']:.4f} "
            f"(diffs {', '.join(f'{k} {v:.4f}' for k, v in a['diffs'].items())})")
    log(f"runtime {(time.time() - t_all) / 60:.1f} min")
    if args.smoke:
        log(f"SMOKE done; no gate written. Output in {out}")
        return

    a = a3[A3_GATED]
    others = "; ".join(f"{k} {'eligible' if eligible[k] else 'SEED-UNSTABLE'} ({a3[k]['median_abs_seed_diff']:.4f} vs "
                       f"{a3[k]['limit']:.4f})" for k in GATE_INDICATORS if k != A3_GATED)
    checks = [check(f"A3 noise floor {A3_GATED} v1 (amended 2026-11-05): median |seed0 - seed1| over {len(A3_CONFIGS)} configs",
                    a["median_abs_seed_diff"], "<=", a["limit"],
                    note=f"limit = {A3_FACTOR} x SD (ddof 1) of the {len(A3_CONFIGS)} configuration means "
                         f"{a['sd_config_means']:.4f}. Eligibility, not gated: {others}. "
                         "Pre-amendment FAIL: results/s7/gate_prereg_fail.json")]
    checks.append(check(f"A4 indicator signal: max |Spearman rho| with accuracy gap among A3-eligible indicators (n={len(df)})",
                        abs(a4_vals[a4_best]) if a4_best else float("nan"), ">=", A4_RHO_MIN,
                        note=f"best {a4_best}; " + ", ".join(f"{k} {v:+.3f}" + ("" if eligible[k] else " (excluded, A3)")
                                                              for k, v in a4_vals.items())))
    checks.append(check(f"A5 spread: range of the accuracy gap across the {len(df)} models (points)", a5, ">=", A5_RANGE_MIN,
                        note=f"min {100 * df['gap_accuracy'].min():.1f}, max {100 * df['gap_accuracy'].max():.1f}"))
    artifacts = ["results/s7/" + f for f in ("gate.json", "metrics.json", "pilot_table.csv", "correlations.csv",
                                              "run.log", "deviations.md")] + fig_files
    write_gate(7, checks, flags, artifacts)


if __name__ == "__main__":
    main()
