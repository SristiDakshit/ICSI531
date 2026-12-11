"""Stage 2: port the Chapter 1 CNN; train CNN-100 and CNN-500 (seed 0).

Trains one CNN18 per rate on the full training folds with the frozen recipe, keeps the best
val-fold checkpoint, and checks each model in-distribution on the test fold. Shifted-rate
accuracy is Stage 3's job: here the other length is only checked to run and stay finite.

    python -m stages.s02_cnn18            # full run, writes results/s2
    python -m stages.s02_cnn18 --smoke    # 50 records per split, 1 epoch, temp dir, no gate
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

from src import data, probes, protocol, train
from src.config import ROOT, load_config, native_length
from src.gates import check, require_approved, stage_dir, write_gate
from src.models.cnn18 import CNN18, n_conv_layers, n_params

# Gate thresholds, copied from PLAN.md Stage 2 (tests/test_cnn18.py checks they still match).
AUC_MIN = 0.70
TOP_SHARE_MAX = 0.90

SEED = 0                    # PLAN.md Stage 2: seed 0
N_CHECK = 10                # LAS probes used for the forward-pass and IG checks
IG_BATCH = 2                # signals per IG call; Captum runs n_steps x this through the model at once
SMOKE_N = 50





def smoke_subset(X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.concatenate([np.flatnonzero(y == c)[:SMOKE_N // n_classes] for c in range(n_classes)])
    return X[idx], y[idx]


def length_checks(model, X_by_rate: dict, cfg: dict) -> dict:
    """Forward pass and IG at every native length. Finiteness only; no labels, no accuracy."""
    out = {}
    for rate, X in X_by_rate.items():
        p = protocol.predict_proba(model, X, rate)
        fwd_ok = bool(p.shape == (len(X), len(cfg["data"]["classes"])) and np.isfinite(p).all())
        attr = protocol.ig_attributions(model, X, rate, cfg, batch_size=IG_BATCH)
        ig_ok = bool(attr.shape == X.shape and np.isfinite(attr).all() and (attr.sum(1) > 0).all())
        out[rate] = {"length": native_length(rate), "forward_ok": fwd_ok, "ig_finite_nonzero": ig_ok,
                     "ig_mean_abs": float(np.nanmean(attr))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records per split, 1 epoch, no gate")
    args = ap.parse_args()

    require_approved(2)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    recipe = train.check_recipe(cfg)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s2_smoke_")) if args.smoke else stage_dir(2)
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    epochs = 1 if args.smoke else recipe["epochs"]
    log(f"output {out}; device {train.device()}; seed {SEED}; epochs {epochs}"
        + ("  [SMOKE]" if args.smoke else ""))

    table = data.label_table(cfg)
    X = {r: data.load_rate(r, cfg, table) for r in cfg["data"]["rates_hz"]}
    las_ids = probes.load_probes(ROOT / "results" / "s1" / "probe_ids.json")["las_ecg_ids"][:N_CHECK]
    X_check = {r: data.rows_for_ids(x, table, las_ids) for r, x in X.items()}

   
    results, checks, artifacts = {}, [], []
    flags = [] if args.smoke else [
        ""]
    for rate in cfg["data"]["rates_hz"]:
        name = f"CNN-{rate}"
        Xtr, ytr, _ = data.split_arrays(X[rate], table, "train")
        Xva, yva, _ = data.split_arrays(X[rate], table, "val")
        Xte, yte, _ = data.split_arrays(X[rate], table, "test")
        if args.smoke:                                # first SMOKE_N / n_classes records of each class
            Xtr, ytr = smoke_subset(Xtr, ytr, n_classes)
            Xva, yva = smoke_subset(Xva, yva, n_classes)
            Xte, yte = smoke_subset(Xte, yte, n_classes)
        log(f"{name}: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}")

        train.seed_everything(SEED)                   # seed before the weights are initialised
        model = CNN18(cfg["training"]["output"], n_classes)
        t0 = time.time()
        model, hist = train.train(model, Xtr, ytr, Xva, yva, rate, cfg, SEED, epochs=epochs, log=log)
        train_s = time.time() - t0
        best = [h for h in hist if h.get("best")][-1]   # the epoch train() kept

        ckpt = out / f"cnn18_{rate}.pt"
        torch.save({"arch": "cnn18", "rate": rate, "seed": SEED, "n_classes": n_classes,
                    "best_epoch": best["epoch"], "state_dict": model.state_dict()}, ckpt)
        pd.DataFrame(hist).to_csv(out / f"history_{rate}.csv", index=False)

        # gate measurements on the saved checkpoint, reloaded into a fresh model
        model = CNN18(cfg["training"]["output"], n_classes)
        model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
        model.to(train.device()).eval()
        val_reload = protocol.evaluate(model, Xva, yva, rate, n_classes)["macro_auc"]
        if abs(val_reload - best["val_macro_auc"]) > 1e-4:
            flags.append(f"{name}: reloaded checkpoint val macro-AUC {val_reload:.4f} != selected "
                         f"{best['val_macro_auc']:.4f}")
        test = protocol.evaluate(model, Xte, yte, rate, n_classes)
        lens = length_checks(model, X_check, cfg)
        results[name] = {"rate": rate, "params": n_params(model), "conv_layers": n_conv_layers(model),
                         "train_seconds": round(train_s, 1), "best_epoch": best["epoch"],
                         "val_macro_auc_reloaded": val_reload,
                         "val_at_best": {k: best[k] for k in best if k.startswith("val_")},
                         "test_in_distribution": test, "length_checks": lens,
                         "train_class_counts": np.bincount(ytr, minlength=n_classes).tolist()}
        log(f"{name}: test acc {test['accuracy']:.4f}  macro recall {test['macro_recall']:.4f}  "
            f"macro AUC {test['macro_auc']:.4f}  top-class share {test['most_common_class_share']:.3f}  "
            f"best epoch {best['epoch']}  train {train_s / 60:.1f} min")
        log(f"{name}: Ch1 metrics: binary acc {test['ch1_binary_accuracy']:.4f}  recall {test['ch1_recall']:.4f}  "
            f"precision {test['ch1_precision']:.4f}  pooled AUC {test['ch1_pooled_auc']:.4f}")
        log(f"{name}: per-class acc " + ", ".join(f"{c} {a:.3f}" for c, a in zip(classes, test["per_class_accuracy"])))
        log(f"{name}: length checks {lens}")

        checks += [check(f"{name} macro-AUC (test, in-distribution)", test["macro_auc"], ">=", AUC_MIN),
                   check(f"{name} most-common-class share (test)", test["most_common_class_share"], "<=",
                         TOP_SHARE_MAX),
                   check(f"{name} forward pass on 1000 and 5000 samples",
                         all(v["forward_ok"] for v in lens.values()), "==", True,
                         note=f"{N_CHECK} LAS probes at each native length"),
                   check(f"{name} IG attributions finite on both lengths",
                         all(v["ig_finite_nonzero"] for v in lens.values()), "==", True,
                         note="finite and non-zero for every probe")]

        if best["epoch"] == epochs and not args.smoke:
            flags.append(f"{name}: best val macro-AUC at the last epoch ({epochs}); may still be improving")
        if best["epoch"] <= 2 and not args.smoke:
            flags.append(f"{name}: best val macro-AUC at epoch {best['epoch']}; later epochs never improved")
        zero = [c for c, a in zip(classes, test["per_class_accuracy"]) if a is not None and a == 0]
        if zero:
            flags.append(f"{name}: per-class test accuracy 0 for {zero}")
        gap = best["val_macro_auc"] - test["macro_auc"]
        if abs(gap) > 0.05:
            flags.append(f"{name}: val vs test macro-AUC differ by {gap:+.3f}")
        artifacts += [ckpt, out / f"history_{rate}.csv"]

    checks.append(check("results/s2/deviations.md lists every difference from Chapter 1",
                        deviations_complete(out / "deviations.md"), "==", True,
                        note="re-read; checks that every required row exists, written by this script from its "
                             "DEVIATIONS list, so content correctness is the reviewer's job, not this check's"))
    summary = {"seed": SEED, "epochs": epochs, "device": str(train.device()), "models": results,
               "check_probe_ids": las_ids, "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    artifacts += [out / "run.log"]                    # written by tee around the full run
    artifacts = [str(p.relative_to(ROOT)) for p in [*artifacts, out / "metrics.json", out / "deviations.md"]
                 if p.is_relative_to(ROOT)]

    if args.smoke:
        for c in checks:
            print(f"  [{'ok  ' if c['pass'] else 'FAIL'}] {c['name']}: {c['value']!r} {c['op']} {c['threshold']!r}")
        for f in flags:
            print(f"  [flag] {f}")
        log(f"SMOKE done in {time.time() - t_all:.0f}s; no gate written ({out})")
        return
    log(f"total runtime {(time.time() - t_all) / 60:.1f} min")
    write_gate(2, checks, flags, artifacts)


if __name__ == "__main__":
    main()
