"""Stage 6: port the hybrid CNN-Transformer; train Hybrid-100 and Hybrid-500 (seed 0).

Both models train with the frozen recipe on the full training folds (1-8), keeping the best fold-9
macro-AUC checkpoint. Each is checked in-distribution on the test fold and at both native lengths.
Shifted-rate metrics and indicators are Stage 7's job. Pilot set for Stage 7 = the 8 Stage 5 models + these 2.

    python -m stages.s06_hybrid                      # full run, writes results/s6
    python -m stages.s06_hybrid --smoke              # 50 records per split, 1 epoch, temp dir, no gate
    python -m stages.s06_hybrid --reuse-checkpoints  # skip training if results/s6 checkpoints match
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from src import data, probes, protocol, train
from src.config import ROOT, load_config
from src.gates import check, require_approved, stage_dir, write_gate
from src.models import hybrid as hyb
from src.models.hybrid import Hybrid
from stages.s05_pilot import data_hash, file_sha256, length_checks, smoke_subset

# Gate thresholds, copied from PLAN.md Stage 6 (tests/test_stage6.py checks they still match).
AUC_MIN = 0.70
TOP_SHARE_MAX = 0.90

ARCH = "hybrid"
ORDER = [(100, 0), (500, 0)]                     # (rate, seed)
SMOKE_N = 50
IG_N = 4                    # probes per length for the reported IG check
IG_BATCH = 2
# Ch1 Table I, hybrid at 100 Hz, Ch1's Keras metrics (direction and size only)
CH1_TABLE1 = {"ch1_binary_accuracy": 0.5603, "ch1_precision": 0.7005, "ch1_recall": 0.5219, "ch1_pooled_auc": 0.8396}

# Every assumption behind the hybrid and every difference from Ch1, written to results/s6/deviations.md.
DEVIATIONS = [
    ("source", "Source", "Ch1 hybrid code not found (the Ch1 CNN code folders StackedGen/Code and Research/"
     "Resampling notebooks are no longer under ~/Documents; no Keras attention layer found on disk)",
     "Reconstructed from docs/ch1_sampling_rate.pdf Sec. III-B4", "PLAN.md Stage 6; Dia's go 2026-11-05"),
    ("cnn", "CNN module", "Eight 1D convolutional layers with max pooling, global average pooling and dropout; "
     "kernel, filters, activation not stated",
     f"8 x Conv1d(kernel {hyb.KERNEL}, valid) -> BatchNorm -> tanh, filters {hyb.FILTERS}, MaxPool1d({hyb.POOL}) "
     f"after every {hyb.POOL_EVERY} convs, Dropout({hyb.CNN_DROPOUT}) after the module",
     "assumption (design C, Dia 2026-11-05): kernel, filters, tanh and valid padding follow Ch1's own CNN code "
     "(CNN18 block 1); pooling after each pair keeps 500 Hz feasible (measured 4.7 GB, ~32 min; CNN18 block 1 "
     "with one MaxPool(3) measured 32.8 GB, ~210 min)"),
    ("bn", "BatchNorm", "Not listed for the hybrid", "BatchNorm after every conv (conv -> BN -> tanh)",
     "assumption (Dia 2026-11-05): same as CNN18 (Dia 2026-10-29). Eval-mode BN applies training-rate "
     "statistics, so part of a Stage 7 gap may come from BN, as for CNN18"),
    ("gap", "Global average pooling", "Listed in the CNN module", "Used as the pooled head after the Transformer",
     "assumption: pooling over time before the Transformer would leave one token and make attention trivial"),
    ("tokens", "Tokens", "Not stated", f"{hyb.n_tokens(1000)} tokens at 1000 samples, {hyb.n_tokens(5000)} at 5000; "
     f"one token spans {2 ** (len(hyb.FILTERS) // hyb.POOL_EVERY)} samples of stride (160 ms at 100 Hz, 32 ms at "
     f"500 Hz); each token's receptive field is 526 samples (5.3 s at 100 Hz, 1.05 s at 500 Hz)",
     "fixed in samples, so the model is never told the rate (as the Stage 5 Transformer). A Hybrid-100 token "
     "already sees half the record, which matters when reading LAS and the shift"),
    ("gradcam", "Grad-CAM layer (Stage 12)", "n/a", "The last pool gives 16-sample bins (160 ms at 100 Hz); the "
     "second pool gives 4-sample bins (40 ms at 100 Hz, receptive field 106 samples)",
     "CLAUDE.md: Grad-CAM at 100 Hz only at block <= 2; Stage 12 must use the second pool or earlier at 100 Hz"),
    ("embedding", "Embeddings", "Listed in the Transformer block, not described",
     f"1x1 Conv1d(256, {hyb.D_MODEL}) projection, then sinusoidal positional code by token index",
     "assumption: as the Stage 5 Transformer; defined at any length, so 5000-sample input sees token indices "
     f"{hyb.n_tokens(1000)}-{hyb.n_tokens(5000) - 1} never seen by a 100 Hz model (part of the shift)"),
    ("block", "Transformer block", "One block: multi-head attention, layer normalization, dense, dropout",
     f"{hyb.BLOCKS} pre-LN block (Stage 5 Block): d_model {hyb.D_MODEL}, {hyb.HEADS} heads, feed-forward {hyb.FF}, "
     f"dropout {hyb.DROPOUT}", "assumption: the paper says 'the Transformer block' (one); sizes as Stage 5. "
     "Initialization differs from Stage 5 (Glorot on every Linear here; see init)"),
    ("head", "Head", "Flatten -> Dense -> Dropout", f"Final LayerNorm -> mean over tokens -> Linear({hyb.D_MODEL}, "
     f"{hyb.HEAD_UNITS}) -> ReLU -> Dropout({hyb.HEAD_DROPOUT}) -> Linear({hyb.HEAD_UNITS}, 5) logits",
     "CLAUDE.md: flatten head -> global average pool, so one model accepts 1000 and 5000 samples (Dia 2026-11-05); "
     "same head as the Stage 5 Transformer"),
    ("layers", "Layer count", "26 layers", "8 conv + 8 BN + 8 tanh + 4 max-pool + dropout + embedding + 1 block + "
     "LayerNorm + pool + 2 dense + dropout", "Keras layer counting is not recoverable from the paper; not matched"),
    ("output", "Output", "Not stated for the hybrid (Ch1 CNN: Dense(5, sigmoid), BinaryCrossentropy)",
     "Linear logits; sigmoid applied by the protocol; BCE on one-hot targets", "config training.output / loss"),
    ("recipe", "Training", "50 epochs, batch 32 (stated); optimizer and loss presumably as the CNN; 100 Hz only",
     "Frozen recipe: Adam lr 1e-3, cosine to 1e-5, 40 epochs, batch 128, best fold-9 macro-AUC; 100 and 500 Hz",
     "frozen recipe shared by the zoo"),
    ("init", "Initialization", "Keras defaults (Glorot uniform, zero bias) presumably",
     "Glorot uniform, zero bias for every Conv1d and Linear (incl. attention out-projection); PyTorch xavier "
     "in-projection; BN and LayerNorm defaults", "assumption; as CNN18"),
    ("norm", "Normalization", "Layer normalization in the block", "BN inside the CNN module, LayerNorm inside the "
     "block and before the pool; the input itself is raw mV with no per-record normalization",
     "CLAUDE.md invariant: raw mV input. BN and LayerNorm can make the model partly amplitude-invariant, which "
     "matters for amplitude-based PS/CS (Stage 7 perturbation decision)"),
    ("framework", "Framework", "Keras / TensorFlow", "PyTorch, MPS", "pipeline (Captum IG)"),
    ("ch1_table1", "Ch1 reference numbers", "Table I, 100 Hz, Ch1's Keras metrics: acc 0.5603, precision 0.7005, "
     "recall 0.5219, AUC 0.8396", "Compared with ch1_* metrics of Hybrid-100 in metrics.json (direction and size "
     "only)", "Ch1 labels, lead, split and checkpointing differ (results/s2/deviations.md)"),
    ("length", "Input length", "1000 samples (100 Hz)", "Native length, 1000 or 5000; an input too short to leave "
     "one token raises an error", "native-length protocol"),
    ("labels_split_lead", "Labels, split, lead", "As Ch1 CNN (see results/s2/deviations.md: multi-label, folds 1-9 "
     "/ 10, lead I in code)", "Single-superclass records, folds 1-8 / 9 / 10, lead II", "protocol"),
    ("seed", "Seeds", "One model", "Seed 0 only", "PLAN.md Stage 6 (Dia 2026-11-05): A3 keeps its 4 two-seed "
     "configurations"),
]
REQUIRED_IDS = {"source", "cnn", "bn", "gap", "tokens", "gradcam", "embedding", "block", "head", "layers", "output",
                "recipe", "init", "norm", "framework", "ch1_table1", "length", "labels_split_lead", "seed"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def model_name(rate: int, seed: int) -> str:
    return f"Hybrid-{rate}-s{seed}"


def build(cfg: dict) -> torch.nn.Module:
    return Hybrid(cfg["training"]["output"], len(cfg["data"]["classes"]))


def write_deviations(path: pathlib.Path) -> None:
    lines = ["# Stage 6 deviations from Chapter 1 (hybrid CNN-Transformer reconstruction)", "",
             "Deviations from PLAN.md Stage 6: none. Design (CNN module C, GAP head, BatchNorm, reconstruction",
             "from the paper) chosen with Dia on 2026-11-05 (PLAN.md 'Decide with Dia'). Every row marked",
             "'assumption' is a reconstruction choice the paper does not fix.", "",
             "| id | item | Chapter 1 | here | why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {i} | {item} | {ch1} | {here} | {why} |" for i, item, ch1, here, why in DEVIATIONS]
    path.write_text("\n".join(lines) + "\n")


def deviations_complete(path: pathlib.Path) -> bool:
    if not path.exists():
        return False
    ids = {l.split("|")[1].strip() for l in path.read_text().splitlines() if l.startswith("| ")}
    return REQUIRED_IDS <= ids


def code_hash() -> str:
    """Hash of the code that shapes training, so --reuse-checkpoints never reuses a stale model."""
    h = hashlib.sha256()
    for f in ("src/train.py", "src/protocol.py", "src/data.py", "src/models/hybrid.py", "src/models/transformer.py"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def ig_check(model, X_by_rate: dict, cfg: dict) -> dict:
    """Reported, not gated: IG finite and non-zero on a few probes at both lengths (Stage 7 needs it)."""
    out = {}
    for rate, X in X_by_rate.items():
        attr = protocol.ig_attributions(model, X[:IG_N], rate, cfg, batch_size=IG_BATCH)
        out[rate] = bool(np.isfinite(attr).all() and (attr.sum(1) > 0).all())
    return out


def fit(rate: int, seed: int, Xtr, ytr, Xva, yva, cfg: dict, out: pathlib.Path, epochs: int,
        reuse: bool) -> tuple[torch.nn.Module, dict]:
    name = model_name(rate, seed)
    ckpt = out / f"{ARCH}_{rate}_s{seed}.pt"
    meta = {"arch": ARCH, "rate": rate, "seed": seed, "n_classes": len(cfg["data"]["classes"]),
            "epochs": epochs, "n_train": int(len(Xtr)),
            "recipe": {k: cfg["training"][k] for k in ("lr", "lr_schedule", "batch_size", "loss", "output")},
            "code_hash": code_hash(), "data_hash": data_hash(Xtr, ytr, Xva, yva)}
    if reuse and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu")
        if all(ck.get(k) == v for k, v in meta.items()):
            log(f"{name}: reusing {ckpt.name} (best epoch {ck['best_epoch']})")
            model = build(cfg)
            model.load_state_dict(ck["state_dict"])
            return model.to(train.device()).eval(), {**ck["train_info"], "reused_checkpoint": str(ckpt.name)}
        log(f"{name}: {ckpt.name} does not match this run's settings; retraining")
    train.seed_everything(seed)                       # seed before the weights are initialised, as Stages 2 and 5
    model = build(cfg)
    t0 = time.time()
    model, hist = train.train(model, Xtr, ytr, Xva, yva, rate, cfg, seed, epochs=epochs, log=log)
    train_s = time.time() - t0
    best = [h for h in hist if h.get("best")][-1]     # the epoch train() kept
    info = {"train_seconds": round(train_s, 1), "best_epoch": best["epoch"],
            "val_at_best": {k: best[k] for k in best if k.startswith("val_")}, "reused_checkpoint": False}
    torch.save({**meta, "best_epoch": best["epoch"], "train_info": info, "state_dict": model.state_dict()}, ckpt)
    pd.DataFrame(hist).to_csv(out / f"history_{ARCH}_{rate}_s{seed}.csv", index=False)
    log(f"{name}: trained {train_s / 60:.1f} min, best epoch {best['epoch']} (val AUC {best['val_macro_auc']:.4f})")
    model = build(cfg)                                # reload the saved checkpoint into a fresh model
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    return model.to(train.device()).eval(), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records per split, 1 epoch, no gate")
    ap.add_argument("--reuse-checkpoints", action="store_true", help="load matching results/s6 checkpoints")
    args = ap.parse_args()

    require_approved(6)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    recipe = train.check_recipe(cfg)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s6_smoke_")) if args.smoke else stage_dir(6)
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    epochs = 1 if args.smoke else recipe["epochs"]
    log(f"output {out}; device {train.device()}; epochs {epochs}" + ("  [SMOKE]" if args.smoke else ""))

    table = data.label_table(cfg)
    X = {r: data.load_rate(r, cfg, table) for r in cfg["data"]["rates_hz"]}
    las_ids = probes.load_probes(ROOT / "results" / "s1" / "probe_ids.json")["las_ecg_ids"]
    if args.smoke:
        las_ids = las_ids[:SMOKE_N]
    X_check = {r: data.rows_for_ids(x, table, las_ids) for r, x in X.items()}   # fold-9 probes, both lengths
    splits = {}
    for rate in cfg["data"]["rates_hz"]:
        s = {k: data.split_arrays(X[rate], table, k)[:2] for k in ("train", "val", "test")}
        if args.smoke:                                # first SMOKE_N / n_classes records of each class
            s = {k: smoke_subset(*v, n_classes) for k, v in s.items()}
        splits[rate] = s
        log(f"{rate} Hz: " + ", ".join(f"{k} {v[0].shape}" for k, v in s.items()))

    write_deviations(out / "deviations.md")
    results, checks, artifacts, flags = {}, [], [], []
    for rate, seed in ORDER:
        name = model_name(rate, seed)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (splits[rate][k] for k in ("train", "val", "test"))
        log(f"{name}: training ({ARCH}, {rate} Hz, seed {seed}; {hyb.n_tokens(Xtr.shape[1])} tokens)")
        model, info = fit(rate, seed, Xtr, ytr, Xva, yva, cfg, out, epochs, args.reuse_checkpoints)
        if info["reused_checkpoint"]:
            flags.append(f"{name}: checkpoint reused from an earlier run (--reuse-checkpoints)")
        stem = f"{ARCH}_{rate}_s{seed}"
        info["checkpoint"], info["checkpoint_sha256"] = f"{stem}.pt", file_sha256(out / f"{stem}.pt")
        artifacts += [p for p in (out / f"{stem}.pt", out / f"history_{stem}.csv") if p.exists()]

        val_reload = protocol.evaluate(model, Xva, yva, rate, n_classes)["macro_auc"]
        if not args.smoke and abs(val_reload - info["val_at_best"]["val_macro_auc"]) > 1e-4:
            flags.append(f"{name}: reloaded checkpoint val macro-AUC {val_reload:.4f} != selected "
                         f"{info['val_at_best']['val_macro_auc']:.4f}")
        test = protocol.evaluate(model, Xte, yte, rate, n_classes)
        lens = length_checks(model, X_check, n_classes)
        ig_ok = ig_check(model, X_check, cfg)
        if not all(ig_ok.values()):
            flags.append(f"{name}: IG not finite / non-zero on some probes {ig_ok} (reported, not gated; Stage 7 needs IG)")
        results[name] = {"arch": ARCH, "rate": rate, "seed": seed, "params": hyb.n_params(model),
                         "conv_layers_cnn_module": hyb.n_conv_layers(model), **info,
                         "val_macro_auc_reloaded": val_reload, "test_in_distribution": test, "length_checks": lens,
                         "ig_finite_nonzero": ig_ok, "tokens": {L: hyb.n_tokens(L) for L in (1000, 5000)},
                         "train_class_counts": np.bincount(ytr, minlength=n_classes).tolist()}
        if rate == 100:
            results[name]["ch1_table1"] = CH1_TABLE1
        log(f"{name}: test acc {test['accuracy']:.4f}  macro recall {test['macro_recall']:.4f}  "
            f"macro AUC {test['macro_auc']:.4f}  top-class share {test['most_common_class_share']:.3f}  "
            f"best epoch {info['best_epoch']}  train {info['train_seconds'] / 60:.1f} min")
        log(f"{name}: Ch1 metrics: binary acc {test['ch1_binary_accuracy']:.4f}  recall {test['ch1_recall']:.4f}  "
            f"precision {test['ch1_precision']:.4f}  pooled AUC {test['ch1_pooled_auc']:.4f}")
        log(f"{name}: per-class acc " + ", ".join(f"{c} {a:.3f}" for c, a in zip(classes, test["per_class_accuracy"])))
        log(f"{name}: length checks {lens}; IG finite/non-zero {ig_ok}")

        checks += [check(f"{name} macro-AUC (test, in-distribution)", test["macro_auc"], ">=", AUC_MIN),
                   check(f"{name} most-common-class share (test, in-distribution)",
                         test["most_common_class_share"], "<=", TOP_SHARE_MAX),
                   check(f"{name} accepts 1000- and 5000-sample inputs", all(v["ok"] for v in lens.values()),
                         "==", True, note=f"{len(las_ids)} LAS probes at each native length: finite, shape (n, 5)")]

        if not args.smoke:
            if info["best_epoch"] == epochs:
                flags.append(f"{name}: best val macro-AUC at the last epoch ({epochs}); may still be improving")
            if info["best_epoch"] <= 2:
                flags.append(f"{name}: best val macro-AUC at epoch {info['best_epoch']}; later epochs never improved")
            gap = info["val_at_best"]["val_macro_auc"] - test["macro_auc"]
            if abs(gap) > 0.05:
                flags.append(f"{name}: val vs test macro-AUC differ by {gap:+.3f}")
        zero = [c for c, a in zip(classes, test["per_class_accuracy"]) if a is not None and a == 0]
        if zero:
            flags.append(f"{name}: per-class in-distribution test accuracy 0 for {zero}")
        if train.device().type == "mps":
            torch.mps.empty_cache()

    dev_ok = deviations_complete(out / "deviations.md")
    if not dev_ok:
        flags.append("results/s6/deviations.md is missing a required row")
    summary = {"seeds": sorted({s for _, s in ORDER}), "epochs": epochs, "device": str(train.device()),
               "models": results, "check_probe_ids": las_ids,
               "hybrid": {k: getattr(hyb, k) for k in ("KERNEL", "FILTERS", "POOL_EVERY", "POOL", "CNN_DROPOUT",
                                                       "D_MODEL", "HEADS", "FF", "BLOCKS", "DROPOUT", "HEAD_UNITS",
                                                       "HEAD_DROPOUT")},
               "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    if (out / "run.log").exists():                    # written by tee around the full run
        artifacts += [out / "run.log"]
    elif not args.smoke:
        flags.append("results/s6/run.log missing (run without tee)")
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
    write_gate(6, checks, flags, artifacts)


if __name__ == "__main__":
    main()
