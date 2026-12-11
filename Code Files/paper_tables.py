
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src import data
from src.config import ROOT, load_config

R = ROOT / "results"
ORDER = [f"{p}-{r}-s{s}" for p in ("CNN", "TF", "Hybrid") for r in (100, 500) for s in (0, 1)]
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def partial(x, y, z):
    rxy, rxz, ryz = sp(x, y), sp(x, z), sp(y, z)
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def pairs(s, y, sign, arch, which):
    ok = n = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            same = arch[i] == arch[j]
            if (which == "same" and not same) or (which == "diff" and same):
                continue
            ds, dy = s[i] - s[j], y[i] - y[j]
            if ds != 0 and dy != 0:
                n += 1
                ok += int(np.sign(ds) * sign == np.sign(dy))
    return [ok, n]


def main():
    cfg = load_config()
    df = pd.read_csv(R / "s7" / "pilot_table.csv").set_index("model").loc[ORDER].reset_index()
    m = json.loads((R / "s7" / "metrics.json").read_text())["models"]
    tc = json.loads((R / "s7" / "target_comparison.json").read_text())
    out = {}

    # dataset
    t = data.label_table(cfg)
    out["dataset"] = {sp_: {c: int(((t["split"] == sp_) & (t["superclass"] == c)).sum()) for c in CLASSES}
                      for sp_ in ("train", "val", "test")}

    # params
    params = {}
    for f in ("s5/metrics.json", "s6/metrics.json"):
        mm = json.loads((R / f).read_text())
        mm = mm.get("models", mm)
        for k, v in mm.items():
            if isinstance(v, dict) and v.get("params"):
                params[k.split("-")[0]] = v["params"]
    out["params"] = params

    rows_in, rows_cls, rows_sh, rows_ind, rows_pert = [], [], [], [], []
    for n in ORDER:
        g = m[n]["ground_truth"]
        i, s, gp = g["in_distribution"], g["shifted"], g["gap"]
        r = df.set_index("model").loc[n]
        rows_in.append([n, i["accuracy"], i["macro_recall"], i["macro_auc"], i["ch1_binary_accuracy"],
                        i["ch1_precision"], i["ch1_recall"], int(r["best_epoch"])])
        rows_cls.append([n] + i["per_class_accuracy"])
        ci = g["gap_accuracy_ci95"]
        rows_sh.append([n, s["accuracy"], s["macro_recall"], s["macro_auc"], s["ch1_binary_accuracy"],
                        g["shifted_top_class"], s["most_common_class_share"],
                        100 * gp["accuracy"], 100 * ci[0], 100 * ci[1], gp["macro_auc"], 100 * gp["ch1_binary_accuracy"]])
        rows_ind.append([n, m[n]["LAS"]["LAS"], m[n]["LAS"]["LAS_enr"], m[n]["PS_CS"]["PS"], m[n]["PS_CS"]["CS"],
                         m[n]["CGS_v1"]["CGS"], r["val_acc"], r["atc_perturb_gap"], r["atc_target_gap"]])
        pp = m[n]["PS_CS"]["per_perturbation"]
        rows_pert.append([n] + [pp[k]["pred_unchanged"] for k in pp])
    out["perturbations"] = list(m[ORDER[0]]["PS_CS"]["per_perturbation"])
    out["in_dist"], out["per_class"], out["shifted"], out["indicators"], out["ps_per_pert"] = \
        rows_in, rows_cls, rows_sh, rows_ind, rows_pert

    # seed stability
    a3 = json.loads((R / "s7" / "metrics.json").read_text())["a3"]
    out["seed"] = {ind: {"diffs": v["diffs"], "median": v["median_abs_seed_diff"], "sd": v["sd_config_means"]}
                   for ind, v in a3.items()}

    # correlations (oriented) from target_comparison + within-rate and partial
    corr = pd.DataFrame(tc["correlations"])
    out["corr"] = corr.to_dict(orient="records")
    df["gap_binary_accuracy"] = df["model"].map(lambda k: m[k]["ground_truth"]["gap"]["ch1_binary_accuracy"])
    within_rate, part = {}, {}
    for p in ["LAS_enr", "PS", "CS", "CGS", "acc_in", "auc_in", "val_acc", "atc_perturb_gap"]:
        sign = -1 if p in ("LAS_enr", "PS", "CS", "CGS") else 1
        for t_ in ("gap_macro_auc", "gap_accuracy", "gap_binary_accuracy"):
            within_rate[f"{p}|{t_}"] = [sign * sp(df.loc[df.rate == rr, p], df.loc[df.rate == rr, t_]) for rr in (100, 500)]
            if p in ("LAS_enr", "PS", "CS", "CGS"):
                part[f"{p}|{t_}"] = sign * partial(df[p], df[t_], df["acc_in"])
    out["within_rate"], out["partial"] = within_rate, part
    out["head"] = tc["head_to_head"]
    out["rho_between_targets"] = tc["rho_between_targets"]

    # decision target
    y = df["auc_shift"].to_numpy(float)
    arch = df["arch"].to_numpy()
    dec = {}
    for p in ["CGS", "LAS_enr", "CS", "PS", "atc_perturb_gap", "acc_in", "auc_in", "val_acc"]:
        sign = -1 if p == "atc_perturb_gap" else 1
        x = df[p].to_numpy(float)
        dec[p] = {"rho": sign * sp(x, y), "all": pairs(x, y, sign, arch, "all"),
                  "same": pairs(x, y, sign, arch, "same"), "diff": pairs(x, y, sign, arch, "diff")}
    dec["lowest_acc"] = {"all": pairs(df["acc_in"].to_numpy(float), y, -1, arch, "all")}
    sel = tc["selection_target_shifted_macro_auc"]
    dec["p_CGS_beats_acc_in"], dec["p_CGS_beats_auc_in"] = sel["p_CGS_beats_acc_in"], sel["p_CGS_beats_auc_in"]
    out["decision"] = dec

    # exploratory candidates and training features
    combos = ["CGS v1 (LAS, PS, CS)", "LAS, CS, top share", "LAS, PS, CS, drop", "LAS, PS, drop", "LAS, PS, best epoch"]
    feats = ["train_loss_best", "val_auc_best", "val_recall_best", "auc_sd_last10", "top_share_best", "best_epoch_frac", "auc_drop"]
    out["combos"] = {c: [sp(df[c], df[t_]) for t_ in ("gap_macro_auc", "gap_accuracy", "gap_macro_recall")] for c in combos}
    out["features"] = {f: [sp(df[f], df["gap_macro_auc"]), sp(df[f], df["gap_accuracy"]), abs(sp(df[f], df["acc_in"]))] for f in feats}
    (ROOT / "reports" / "paper_tables.json").write_text(json.dumps(out, indent=1, default=float))
    print("dataset", out["dataset"])
    print("params", params)
    print("decision", {k: v for k, v in dec.items()})


if __name__ == "__main__":
    main()
