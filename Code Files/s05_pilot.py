"""Stage 5: port the Transformer; train the pilot set.

Pilot = {CNN18, Transformer} x {100 Hz, 500 Hz} x seeds {0, 1} = 8 models. CNN-100-s0 and CNN-500-s0 are
the Stage 2 checkpoints (re-evaluated, not retrained); the other 6 train here with the frozen recipe on the
full training folds, keeping the best val-fold checkpoint. Each model is checked in-distribution on the
test fold and at both native lengths. 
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
from src.config import ROOT, load_config, native_length
from src.gates import check, require_approved, stage_dir, write_gate
from src.models import transformer as tfm
from src.models.cnn18 import CNN18
from src.models.transformer import Transformer

# Gate thresholds, copied from PLAN.md Stage 5 (tests/test_stage5.py checks they still match).
AUC_MIN = 0.70
TOP_SHARE_MAX = 0.90

SEEDS = [0, 1]
ARCHS = {"TF": ("transformer", Transformer), "CNN": ("cnn18", CNN18)}
ORDER = [("TF", 100, 0), ("TF", 100, 1), ("TF", 500, 0), ("TF", 500, 1),      # fast models first
         ("CNN", 100, 0), ("CNN", 500, 0), ("CNN", 100, 1), ("CNN", 500, 1)]
REUSED = {("CNN", 100, 0), ("CNN", 500, 0)}       # Stage 2 checkpoints
SMOKE_N = 50
DRIFT_TOL = 1e-6
IG_N = 4                    # probes per length for the reported IG check
IG_BATCH = 2

# Every assumption behind the Transformer and every difference from Ch1, written to results/s5/deviations.md.
DEVIATIONS = [
    ("source", "Source", "Ch1 Transformer code not available (not in the Hearts or Multimodal Viz folders)",
     "Reconstructed from docs/ch1_sampling_rate.pdf Sec. III-B3", "CLAUDE.md"),
    ("blocks", "Blocks", "Two Transformer blocks, eight layers each: layer normalization, multi-head attention, "
     "residual connections, dense, dropout", "2 pre-LN blocks: LN -> MHA -> Dropout -> +x -> LN -> Linear -> ReLU "
     "-> Dropout -> Linear -> Dropout -> +x", "assumption: the paper gives no order; pre-LN Keras time-series "
     "Transformer block plus one dropout after the second dense (not in the Keras block)"),
    ("tokens", "Tokens", "Not stated; the matching Keras design uses one token per sample (1000 tokens at 100 Hz)",
     f"Patch embedding Conv1d(1, {tfm.D_MODEL}, kernel={tfm.PATCH}, stride={tfm.PATCH}): 100 tokens at 1000 "
     f"samples, 500 at 5000. A token is {tfm.PATCH} samples at any rate (100 ms at 100 Hz, 20 ms at 500 Hz)",
     "Dia 2026-10-30: one token per sample does not fit at 500 Hz (measured 25 GB at batch 8, ~16 h per model); "
     "patch 10 measured 5.4 GB, ~13 min per 500 Hz model. Fixed in samples so the model is never told the rate"),
    ("width", "Width", "Not stated", f"d_model {tfm.D_MODEL}, {tfm.HEADS} heads (head dim "
     f"{tfm.D_MODEL // tfm.HEADS}), feed-forward {tfm.FF}", "assumption (Dia 2026-10-30)"),
    ("posenc", "Positional encoding", "Not stated (the matching Keras design has none)",
     "Sinusoidal by token index, added after the patch embedding", "with a pooled head and no position code "
     "the model would ignore token order; sinusoidal needs no parameters and is defined at any length, so "
     "5000-sample input sees token indices 100-499 never seen by a 100 Hz model (part of the shift)"),
    ("head", "Head", "Flatten -> Dense -> Dropout", f"Final LayerNorm -> mean over tokens -> Linear({tfm.D_MODEL}, "
     f"{tfm.HEAD_UNITS}) -> ReLU -> Dropout({tfm.HEAD_DROPOUT}) -> Linear({tfm.HEAD_UNITS}, 5) logits",
     "CLAUDE.md: flatten head -> global average pool, so one model accepts 1000 and 5000 samples; "
     "head sizes assumed"),
    ("dropout", "Dropout", "Present in blocks and head; rates not stated", f"{tfm.DROPOUT} in blocks (attention "
     f"weights, after attention, inside and after the feed-forward), {tfm.HEAD_DROPOUT} in the head",
     "assumption: rates follow the Keras time-series Transformer example; the dropout after the second "
     "feed-forward dense is an addition"),
    ("output", "Output", "Not stated for the Transformer (Ch1 CNN: Dense(5, sigmoid), BinaryCrossentropy)",
     "Linear logits; sigmoid applied by the protocol; BCE on one-hot targets", "config training.output / loss"),
    ("recipe", "Training", "50 epochs, batch 32 (stated); optimizer and loss presumably as the CNN (Adam, "
     "BCE; not stated); Ch1 100 Hz only",
     "Frozen recipe: Adam lr 1e-3, cosine to 1e-5, 40 epochs, batch 128, best fold-9 macro-AUC; 100 and 500 Hz",
     "frozen recipe shared by the zoo; no warmup (none in the recipe)"),
    ("init", "Initialization", "Keras defaults (Glorot uniform) presumably", "PyTorch defaults for Conv1d, Linear, "
     "MultiheadAttention (xavier uniform in-projection), LayerNorm", "assumption; not stated in Ch1"),
    ("norm", "Normalization", "Layer normalization inside blocks", "LayerNorm acts on embedded tokens inside the "
     "network; the input itself is raw mV with no per-record normalization; LayerNorm eps 1e-5 (PyTorch; "
     "Keras 1e-6)", "CLAUDE.md invariant: raw mV input. Caveat for Stage 6: per-token LayerNorm can make a trained "
     "Transformer partly amplitude-invariant, so amplitude-scaling PS/CS may favour it by construction"),
    ("framework", "Framework", "Keras / TensorFlow", "PyTorch, MPS", "pipeline (Captum IG)"),
    ("ch1_table1", "Ch1 reference numbers", "Table I, 100 Hz, Ch1's Keras metrics: acc 0.5342, precision 0.6922, "
     "recall 0.4760, AUC 0.8262", "Compared with ch1_* metrics of TF-100 in metrics.json (direction and size only)",
     "Ch1 labels, lead, split and checkpointing differ (results/s2/deviations.md)"),
    ("length", "Input length", "1000 samples (100 Hz)", f"Native length, 1000 or 5000; a length that is not a "
     f"multiple of {tfm.PATCH} raises an error instead of silently dropping samples", "native-length protocol"),
    ("labels_split_lead", "Labels, split, lead", "As Ch1 CNN (see results/s2/deviations.md: multi-label, folds 1-9 "
     "/ 10, lead I in code)", "Single-superclass records, folds 1-8 / 9 / 10, lead II", "protocol"),
    ("cnn_seed1", "CNN18 seed 1", "Ch1 trained one CNN per rate", "CNN-100-s1 and CNN-500-s1: Stage 2 code and "
     "recipe (BatchNorm, valid padding, BCE) with seed 1; every Stage 2 deviation applies "
     "(results/s2/deviations.md)", "PLAN.md Stage 5 pilot: seeds {0, 1}"),
    ("cnn_seed0", "CNN18 seed 0", "n/a", "CNN-100-s0 and CNN-500-s0 are the Stage 2 checkpoints, re-evaluated "
     "here and compared with results/s2/metrics.json", "PLAN.md Stage 5: reuse"),
]
REQUIRED_IDS = {"source", "blocks", "tokens", "width", "posenc", "head", "dropout", "output", "recipe", "init",
                "norm", "length", "cnn_seed1", "cnn_seed0", "framework", "ch1_table1"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def model_name(arch: str, rate: int, seed: int) -> str:
    return f"{arch}-{rate}-s{seed}"


def build(arch: str, cfg: dict) -> torch.nn.Module:
    return ARCHS[arch][1](cfg["training"]["output"], len(cfg["data"]["classes"]))


def write_deviations(path: pathlib.Path) -> None:
    lines = ["# Stage 5 deviations from Chapter 1 (Transformer reconstruction; CNN18 seeds)", "",
             "Deviations from PLAN.md Stage 5: none. Transformer input design (patch 10) chosen with Dia on",
             "2026-10-30 (PLAN.md 'Decide with Dia'). Every row below marked 'assumption' is a reconstruction",
             "choice the paper does not fix.", "",
             "| id | item | Chapter 1 | here | why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {i} | {item} | {ch1} | {here} | {why} |" for i, item, ch1, here, why in DEVIATIONS]
    path.write_text("\n".join(lines) + "\n")


def deviations_complete(path: pathlib.Path) -> bool:
    if not path.exists():
        return False
    ids = {l.split("|")[1].strip() for l in path.read_text().splitlines() if l.startswith("| ")}
    return REQUIRED_IDS <= ids


def smoke_subset(X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.concatenate([np.flatnonzero(y == c)[:SMOKE_N // n_classes] for c in range(n_classes)])
    return X[idx], y[idx]


def length_checks(model, X_by_rate: dict, n_classes: int) -> dict:
    """Forward pass at every native length: right shape, finite. No labels, no accuracy."""
    out = {}
    for rate, X in X_by_rate.items():
        p = protocol.predict_proba(model, X, rate)
        out[rate] = {"length": native_length(rate), "n": len(X),
                     "ok": bool(p.shape == (len(X), n_classes) and np.isfinite(p).all())}
    return out


def code_hash(arch: str) -> str:
    """Hash of the code that shapes training, so --reuse-checkpoints never reuses a stale model."""
    h = hashlib.sha256()
    for f in ("src/train.py", "src/protocol.py", "src/data.py", f"src/models/{ARCHS[arch][0]}.py"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def load_s2(rate: int, cfg: dict) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(ROOT / "results" / "s2" / f"cnn18_{rate}.pt", map_location="cpu")
    if ck["rate"] != rate or ck["seed"] != 0:
        raise ValueError(f"Stage 2 checkpoint mismatch: {ck['rate']} Hz seed {ck['seed']}")
    model = build("CNN", cfg)
    model.load_state_dict(ck["state_dict"])
    s2 = json.loads((ROOT / "results" / "s2" / "metrics.json").read_text())["models"][f"CNN-{rate}"]
    info = {"train_seconds": s2["train_seconds"], "best_epoch": ck["best_epoch"], "val_at_best": s2["val_at_best"],
            "reused_checkpoint": "results/s2", "s2_test": s2["test_in_distribution"]}
    return model.to(train.device()).eval(), info


def data_hash(*arrays: np.ndarray) -> str:
    """Hash of the training and validation arrays and labels, part of the --reuse-checkpoints key."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ig_check(model, X_by_rate: dict, cfg: dict) -> dict:
    """Reported, not gated: IG finite and non-zero on a few probes at both lengths (Stage 6 needs it)."""
    out = {}
    for rate, X in X_by_rate.items():
        attr = protocol.ig_attributions(model, X[:IG_N], rate, cfg, batch_size=IG_BATCH)
        out[rate] = bool(np.isfinite(attr).all() and (attr.sum(1) > 0).all())
    return out


def fit(arch: str, rate: int, seed: int, Xtr, ytr, Xva, yva, cfg: dict, out: pathlib.Path, epochs: int,
        reuse: bool) -> tuple[torch.nn.Module, dict]:
    name = model_name(arch, rate, seed)
    ckpt = out / f"{ARCHS[arch][0]}_{rate}_s{seed}.pt"
    meta = {"arch": ARCHS[arch][0], "rate": rate, "seed": seed, "n_classes": len(cfg["data"]["classes"]),
            "epochs": epochs, "n_train": int(len(Xtr)),
            "recipe": {k: cfg["training"][k] for k in ("lr", "lr_schedule", "batch_size", "loss", "output")},
            "code_hash": code_hash(arch), "data_hash": data_hash(Xtr, ytr, Xva, yva)}
    if reuse and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu")
        if all(ck.get(k) == v for k, v in meta.items()):
            log(f"{name}: reusing {ckpt.name} (best epoch {ck['best_epoch']})")
            model = build(arch, cfg)
            model.load_state_dict(ck["state_dict"])
            return model.to(train.device()).eval(), {**ck["train_info"], "reused_checkpoint": str(ckpt.name)}
        log(f"{name}: {ckpt.name} does not match this run's settings; retraining")
    train.seed_everything(seed)                       # seed before the weights are initialised, as Stage 2
    model = build(arch, cfg)
    t0 = time.time()
    model, hist = train.train(model, Xtr, ytr, Xva, yva, rate, cfg, seed, epochs=epochs, log=log)
    train_s = time.time() - t0
    best = [h for h in hist if h.get("best")][-1]     # the epoch train() kept
    info = {"train_seconds": round(train_s, 1), "best_epoch": best["epoch"],
            "val_at_best": {k: best[k] for k in best if k.startswith("val_")}, "reused_checkpoint": False}
    torch.save({**meta, "best_epoch": best["epoch"], "train_info": info, "state_dict": model.state_dict()}, ckpt)
    pd.DataFrame(hist).to_csv(out / f"history_{ARCHS[arch][0]}_{rate}_s{seed}.csv", index=False)
    log(f"{name}: trained {train_s / 60:.1f} min, best epoch {best['epoch']} (val AUC {best['val_macro_auc']:.4f})")
    model = build(arch, cfg)                          # reload the saved checkpoint into a fresh model
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    return model.to(train.device()).eval(), info


def seed_spread(results: dict) -> dict:
    """|seed 0 - seed 1| per configuration on in-distribution test metrics (descriptive)."""
    out = {}
    for arch in ARCHS:
        for rate in (100, 500):
            a, b = (results.get(model_name(arch, rate, s)) for s in SEEDS)
            if a and b:
                out[f"{arch}-{rate}"] = {k: abs(a["test_in_distribution"][k] - b["test_in_distribution"][k])
                                         for k in ("accuracy", "macro_recall", "macro_auc")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records per split, 1 epoch, no gate")
    ap.add_argument("--reuse-checkpoints", action="store_true", help="load matching results/s5 checkpoints")
    args = ap.parse_args()

    require_approved(5)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    recipe = train.check_recipe(cfg)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s5_smoke_")) if args.smoke else stage_dir(5)
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    epochs = 1 if args.smoke else recipe["epochs"]
    log(f"output {out}; device {train.device()}; seeds {SEEDS}; epochs {epochs}" + ("  [SMOKE]" if args.smoke else ""))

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
    results, checks, artifacts = {}, [], []
    flags = [] if args.smoke else [
        "CNN-100-s0 and CNN-500-s0 are the Stage 2 checkpoints and inherit its flag: fold 10 was seen twice before "
        "they were fixed (results/s2/gate.json; Progress.md 2026-10-29). The seed-1 CNNs and all Transformers "
        "were trained after no fold-10 look at their own results"]
    for arch, rate, seed in ORDER:
        name = model_name(arch, rate, seed)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (splits[rate][k] for k in ("train", "val", "test"))
        if (arch, rate, seed) in REUSED:
            model, info = load_s2(rate, cfg)
            ck2 = ROOT / "results" / "s2" / f"cnn18_{rate}.pt"
            info["checkpoint"], info["checkpoint_sha256"] = str(ck2.relative_to(ROOT)), file_sha256(ck2)
            artifacts.append(ck2)
            log(f"{name}: Stage 2 checkpoint (best epoch {info['best_epoch']}, sha256 {info['checkpoint_sha256'][:12]})")
        else:
            log(f"{name}: training ({ARCHS[arch][0]}, {rate} Hz, seed {seed})")
            model, info = fit(arch, rate, seed, Xtr, ytr, Xva, yva, cfg, out, epochs, args.reuse_checkpoints)
            if info["reused_checkpoint"]:
                flags.append(f"{name}: checkpoint reused from an earlier run (--reuse-checkpoints)")
            stem = f"{ARCHS[arch][0]}_{rate}_s{seed}"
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
            flags.append(f"{name}: IG not finite / non-zero on some probes {ig_ok} (reported, not gated; Stage 6 needs IG)")
        if "s2_test" in info and not args.smoke:      # drift check: reused checkpoints must match Stage 2
            s2 = info.pop("s2_test")
            drift = max(abs(test[k] - s2[k]) for k in ("accuracy", "macro_recall", "macro_auc"))
            info["stage2_drift"] = drift
            if drift > DRIFT_TOL:
                flags.append(f"{name}: test metrics differ from results/s2/metrics.json by {drift:.2e}")
        info.pop("s2_test", None)
        results[name] = {"arch": ARCHS[arch][0], "rate": rate, "seed": seed,
                         "params": sum(p.numel() for p in model.parameters()), **info,
                         "val_macro_auc_reloaded": val_reload, "test_in_distribution": test, "length_checks": lens,
                         "ig_finite_nonzero": ig_ok,
                         "train_class_counts": np.bincount(ytr, minlength=n_classes).tolist()}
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
        flags.append("results/s5/deviations.md is missing a required row")
    summary = {"seeds": SEEDS, "epochs": epochs, "device": str(train.device()), "models": results,
               "seed_spread": seed_spread(results), "check_probe_ids": las_ids,
               "transformer": {k: getattr(tfm, k) for k in ("PATCH", "D_MODEL", "HEADS", "FF", "BLOCKS", "DROPOUT",
                                                             "HEAD_UNITS", "HEAD_DROPOUT")},
               "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    log("seed spread |s0 - s1|: " + json.dumps({k: {m: round(v, 4) for m, v in d.items()}
                                                 for k, d in summary["seed_spread"].items()}))
    if (out / "run.log").exists():                    # written by tee around the full run
        artifacts += [out / "run.log"]
    else:
        flags.append("results/s5/run.log missing (run without tee)")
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
    write_gate(5, checks, flags, artifacts)


if __name__ == "__main__":
    main()
