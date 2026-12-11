"""Stage 4: rate-robustness pilot (time-scale augmentation) and stronger PS/CS perturbations.

Trains CNN-100-augM and CNN-100-augS (CNN18, 100 Hz, seed 0, frozen recipe, time-scale augmentation on
training batches only), then measures all four CNN18 models (CNN-100 and CNN-500 from Stage 2, plus the
two augmented models): in-distribution and shifted metrics at native length, and LAS, LAS_enr, PS, CS,
CGS with the Stage 4 perturbations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from src import data, probes, protocol, train
from src.augment import TimeScale, stretch
from src.config import ROOT, load_config, native_length
from src.gates import check, require_approved, stage_dir, write_gate
from src.models.cnn18 import CNN18

# Gate thresholds and decision rule
AUC_MIN = 0.70              # each augmented model: in-distribution test macro-AUC
TOP_SHARE_MAX = 0.90        # each augmented model: share of in-distribution predictions in one class
SPAN_MIN = 0.10             # decision rule: accuracy gaps of {CNN-100, augM, augS} span >= 10 points
SHIFT_AUC_MIN = 0.60        # decision rule: one augmented model keeps shifted macro-AUC >= 0.60
PS_CEILING = 0.90           # "off the ceiling" if PS < 0.90 for at least one model
COLLAPSE_FLAG = 0.90        

AUG = {"CNN-100-augM": (0.67, 1.5), "CNN-100-augS": (0.5, 3.0)}
RATE = 100                  # augmented models train at 100 Hz
QUANTUM = 10                
SEED = 0
IG_BATCH = 2                
SMOKE_N = 50
TEST_FILE = "tests/test_stage4.py"



def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_s2(rate: int, cfg: dict) -> CNN18:
    ck = torch.load(ROOT / "results" / "s2" / f"cnn18_{rate}.pt", map_location="cpu")
    if ck["rate"] != rate or ck["seed"] != SEED:
        raise ValueError(f"checkpoint mismatch: {ck['rate']} Hz seed {ck['seed']}")
    model = CNN18(cfg["training"]["output"], ck["n_classes"])
    model.load_state_dict(ck["state_dict"])
    return model.to(train.device()).eval()


def smoke_subset(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.concatenate([np.flatnonzero(y == c)[:SMOKE_N // n_classes] for c in range(n_classes)])


def gap(ind: dict, sh: dict) -> dict:
    keys = ["accuracy", "macro_recall", "macro_auc", "ch1_binary_accuracy"]
    out = {k: ind[k] - sh[k] for k in keys}
    out["per_class_accuracy"] = [a - b if a is not None and b is not None else None
                                 for a, b in zip(ind["per_class_accuracy"], sh["per_class_accuracy"])]
    return out


def gap_ci(pred_in: np.ndarray, pred_sh: np.ndarray, y: np.ndarray, cfg: dict) -> list[float]:
    """Paired bootstrap 95% CI of the accuracy gap over test records (resamples and seed from config)."""
    a = cfg["analysis"]
    d = (pred_in == y).astype(float) - (pred_sh == y).astype(float)
    rng = np.random.default_rng(a["seed"])
    idx = rng.integers(0, len(d), size=(a["bootstrap_resamples"], len(d)))
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def all_finite(d: dict) -> bool:
    vals = [v for v in d.values() if isinstance(v, (int, float))]
    return bool(vals) and bool(np.isfinite(vals).all())


def length_checks(model, X_by_rate: dict, n_classes: int) -> dict:
    """Forward pass at every native length: right shape, finite. No labels."""
    out = {}
    for rate, X in X_by_rate.items():
        p = protocol.predict_proba(model, X, rate)
        out[rate] = bool(p.shape == (len(X), n_classes) and np.isfinite(p).all())
    return out


@torch.no_grad()
def shortest_input_ok(model, lo: float, n_classes: int) -> bool:
    """The shortest augmented training input still yields finite logits (receptive field 445 samples)."""
    model.eval()
    x = torch.zeros(2, 1, native_length(RATE), device=next(model.parameters()).device)
    z = model(stretch(x, lo))
    return bool(z.shape == (2, n_classes) and torch.isfinite(z).all())


def run_tests() -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", TEST_FILE], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:])


def code_hash() -> str:
    """Hash of the code that shapes training, so --reuse-checkpoints never reuses a stale model."""
    h = hashlib.sha256()
    for f in ("src/augment.py", "src/train.py", "src/models/cnn18.py"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def train_aug(name: str, lo: float, hi: float, Xtr, ytr, Xva, yva, cfg: dict, out: pathlib.Path,
              epochs: int, reuse: bool) -> tuple[CNN18, dict]:
    n_classes = len(cfg["data"]["classes"])
    ckpt = out / f"cnn18_100_{name.split('-')[-1]}.pt"
    meta = {"arch": "cnn18", "rate": RATE, "seed": SEED, "n_classes": n_classes, "time_scale": [lo, hi],
            "quantum": QUANTUM, "epochs": epochs, "n_train": int(len(Xtr)),
            "recipe": {k: cfg["training"][k] for k in ("lr", "lr_schedule", "batch_size", "loss", "output")},
            "code_hash": code_hash()}
    if reuse and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu")
        if all(ck.get(k) == v for k, v in meta.items()):
            log(f"{name}: reusing {ckpt.name} (best epoch {ck['best_epoch']})")
            model = CNN18(cfg["training"]["output"], n_classes)
            model.load_state_dict(ck["state_dict"])
            return model.to(train.device()).eval(), {**ck["train_info"], "reused_checkpoint": True}
        log(f"{name}: {ckpt.name} does not match this run's settings; retraining")
    train.seed_everything(SEED)                       # seed before the weights are initialised, as Stage 2
    model = CNN18(cfg["training"]["output"], n_classes)
    aug = TimeScale(lo, hi, SEED, QUANTUM)
    t0 = time.time()
    model, hist = train.train(model, Xtr, ytr, Xva, yva, RATE, cfg, SEED, epochs=epochs, log=log, augment=aug)
    train_s = time.time() - t0
    best = [h for h in hist if h.get("best")][-1]
    f = np.array(aug.factors)
    info = {"train_seconds": round(train_s, 1), "best_epoch": best["epoch"],
            "val_at_best": {k: best[k] for k in best if k.startswith("val_")},
            "n_batches_augmented": int(len(f)), "s_min": float(f.min()), "s_max": float(f.max()),
            "s_geomean": float(np.exp(np.log(f).mean())), "mean_train_length": float(np.mean(np.round(1000 * f))),
            "distinct_lengths": int(len(np.unique(np.round(1000 * f)))),
            "expected_batches": int(epochs * np.ceil(len(Xtr) / cfg["training"]["batch_size"])),
            "reused_checkpoint": False}
    torch.save({**meta, "best_epoch": best["epoch"], "train_info": info, "state_dict": model.state_dict()}, ckpt)
    pd.DataFrame(hist).to_csv(out / f"history_100_{name.split('-')[-1]}.csv", index=False)
    log(f"{name}: trained {train_s / 60:.1f} min, best epoch {best['epoch']} (val AUC "
        f"{best['val_macro_auc']:.4f}); s in [{info['s_min']:.3f}, {info['s_max']:.3f}], geomean "
        f"{info['s_geomean']:.3f}, mean length {info['mean_train_length']:.0f}, {info['distinct_lengths']} lengths")
    model = CNN18(cfg["training"]["output"], n_classes)  # reload the saved checkpoint into a fresh model
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    return model.to(train.device()).eval(), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records / probes, 1 epoch, no gate")
    ap.add_argument("--reuse-checkpoints", action="store_true", help="load matching results/s4 checkpoints")
    args = ap.parse_args()

    require_approved(4)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    recipe = train.check_recipe(cfg)
    train.seed_everything(SEED)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s4_smoke_")) if args.smoke else stage_dir(4)
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    rates = cfg["data"]["rates_hz"]
    epochs = 1 if args.smoke else recipe["epochs"]
    log(f"output {out}; device {train.device()}; seed {SEED}; epochs {epochs}; perturbations "
        f"{[p[0] for p in protocol.perturbation_list(cfg)]}" + ("  [SMOKE]" if args.smoke else ""))

    table = data.label_table(cfg)
    X = {r: data.load_rate(r, cfg, table) for r in rates}
    pr = probes.load_probes(ROOT / "results" / "s1" / "probe_ids.json")
    las_ids, ps_ids = pr["las_ecg_ids"], pr["ps_cs_ecg_ids"]
    if pr["fold"] != cfg["probes"]["fold"] or not (table.loc[ps_ids, "strat_fold"] == cfg["probes"]["fold"]).all() \
            or not set(las_ids) <= set(ps_ids):
        raise ValueError("probe ids are not the configured probe fold, or LAS probes are not inside PS/CS probes")
    test = {r: data.split_arrays(X[r], table, "test") for r in rates}
    if not np.array_equal(test[100][2], test[500][2]):
        raise ValueError("test records differ between rates")
    y_test = test[100][1]
    Xtr, ytr, _ = data.split_arrays(X[RATE], table, "train")
    Xva, yva, _ = data.split_arrays(X[RATE], table, "val")
    if args.smoke:
        las_ids, ps_ids = las_ids[:SMOKE_N], ps_ids[:SMOKE_N]
        sel = smoke_subset(y_test, n_classes)
        test = {r: (v[0][sel], v[1][sel], v[2][sel]) for r, v in test.items()}
        y_test = y_test[sel]
        i, j = smoke_subset(ytr, n_classes), smoke_subset(yva, n_classes)
        Xtr, ytr, Xva, yva = Xtr[i], ytr[i], Xva[j], yva[j]
    log(f"train {Xtr.shape}, val {Xva.shape}, test {test[RATE][0].shape} / {test[500][0].shape}")

    # ------------------------------------------------ landmark masks on the LAS probes (no labels)
    s1 = np.load(ROOT / "results" / "s1" / "probe_masks.npz")
    if not np.array_equal(s1["ecg_id"][:len(las_ids)], las_ids):
        raise ValueError("LAS probe order differs from Stage 1's probe_masks.npz")
    X_las = {r: data.rows_for_ids(X[r], table, las_ids) for r in rates}
    masks, delin = {}, {}
    for r in rates:
        m, kept = protocol.landmark_masks(X_las[r], r, cfg)
        same = bool(np.array_equal(m, s1[f"mask_{r}"][:len(las_ids)])
                    and np.array_equal(kept, s1[f"kept_{r}"][:len(las_ids)]))
        masks[r] = (m, kept)
        delin[r] = {"retention": float(kept.mean()), "n_kept": int(kept.sum()), "n": int(len(kept)),
                    "coverage": protocol.probe_coverage(m, kept), "matches_stage1": same}
        log(f"delineation {r} Hz: retention {delin[r]['retention']:.3f}, coverage {delin[r]['coverage']:.3f}, "
            f"matches Stage 1 {same}")

    # ------------------------------------------------ train the augmented models
    (out / "deviations.md").write_text("# Stage 4 deviations and implementation choices\n\n" + "\n".join(DEVIATIONS) + "\n")
    models, train_info = {}, {}
    for name, (lo, hi) in AUG.items():
        log(f"{name}: training, s log-uniform in [{lo}, {hi}]")
        models[name], train_info[name] = train_aug(name, lo, hi, Xtr, ytr, Xva, yva, cfg, out, epochs,
                                                   args.reuse_checkpoints)
        val = protocol.evaluate(models[name], Xva, yva, RATE, n_classes)["macro_auc"]
        train_info[name]["val_macro_auc_reloaded"] = val
        if train.device().type == "mps":
            torch.mps.empty_cache()

    # ------------------------------------------------ measure all four models
    order = ["CNN-100", "CNN-500", *AUG]
    results, ind_out, flags, checks = {}, {}, [], []
    for name in order:
        rate = 500 if name == "CNN-500" else 100
        other = [r for r in rates if r != rate][0]
        model = models[name] if name in models else load_s2(rate, cfg)

        # ground truth: gap at native length (labels used here only)
        p_in = protocol.predict_proba(model, test[rate][0], rate)
        p_sh = protocol.predict_proba(model, test[other][0], other)
        m_in = protocol.metrics(p_in, y_test, n_classes)
        m_sh = protocol.metrics(p_sh, y_test, n_classes)
        res = {"rate": rate, "shifted_rate": other, "shifted_length": native_length(other),
               "in_distribution": m_in, "shifted": m_sh, "gap": gap(m_in, m_sh),
               "gap_accuracy_ci95": gap_ci(p_in.argmax(1), p_sh.argmax(1), y_test, cfg),
               "shifted_pred_counts": np.bincount(p_sh.argmax(1), minlength=n_classes).tolist()}
        if name in AUG:
            res["length_checks"] = length_checks(model, X_las, n_classes)
            res["shortest_train_input_ok"] = shortest_input_ok(model, AUG[name][0], n_classes)
        results[name] = res
        log(f"{name}: in-dist acc {m_in['accuracy']:.4f} recall {m_in['macro_recall']:.4f} AUC {m_in['macro_auc']:.4f} "
            f"top {m_in['most_common_class_share']:.3f} | on {other} Hz ({native_length(other)} samples): acc "
            f"{m_sh['accuracy']:.4f} recall {m_sh['macro_recall']:.4f} AUC {m_sh['macro_auc']:.4f} top "
            f"{m_sh['most_common_class_share']:.3f} | gap acc {100 * res['gap']['accuracy']:+.2f} "
            f"[{100 * res['gap_accuracy_ci95'][0]:+.2f}, {100 * res['gap_accuracy_ci95'][1]:+.2f}]")
        log(f"{name}: per-class acc in / shifted " + ", ".join(
            f"{c} {a:.3f}/{b:.3f}" for c, a, b in zip(classes, m_in["per_class_accuracy"], m_sh["per_class_accuracy"])
            if a is not None and b is not None))
        if m_sh["most_common_class_share"] > COLLAPSE_FLAG:
            flags.append(f"{name}: shifted-test collapse, {m_sh['most_common_class_share']:.3f} of predictions on "
                         f"{other} Hz input in one class ({classes[int(np.argmax(res['shifted_pred_counts']))]})")

        # indicators at the training rate (no labels)
        Xl, (mk, kept) = X_las[rate], masks[rate]
        t0 = time.time()
        ig = protocol.ig_attributions(model, Xl, rate, cfg, batch_size=IG_BATCH)
        t_ig = time.time() - t0
        las = protocol.las_model(ig, mk, kept)
        cov = delin[rate]["coverage"]
        pc = protocol.ps_cs(model, data.rows_for_ids(X[rate], table, ps_ids), rate, cfg)
        cg = protocol.cgs(las["LAS_enr"], cov, pc["PS"], pc["CS"], cfg)
        ind = {"LAS": las["LAS"], "LAS_enr": las["LAS_enr"], "LAS_enr*": cg["LAS_enr*"],
               "PS": pc["PS"], "CS": pc["CS"], "PS*": cg["PS*"], "CS*": cg["CS*"], "CGS": cg["CGS"],
               "coverage_ref": cov, "LAS_n_used": las["n_used"], "LAS_n_probes": las["n_probes"],
               "PS_CS_n_probes": len(ps_ids), "per_perturbation": pc["per_perturbation"],
               "ig_finite": bool(np.isfinite(ig).all()), "ig_all_retained_used": bool(las["n_used"] == kept.sum()),
               "ig_seconds": round(t_ig, 1)}
        ind_out[name] = ind
        log(f"{name}: LAS {ind['LAS']:.4f}  LAS_enr {ind['LAS_enr']:.4f}  LAS_enr* {ind['LAS_enr*']:.4f}  "
            f"PS {ind['PS']:.4f}  CS {ind['CS']:.4f}  CGS {ind['CGS']:.4f}  (LAS n={las['n_used']}, IG {t_ig:.0f}s)")
        log(f"{name}: per perturbation (unchanged / conf ratio) " + ", ".join(
            f"{k} {v['pred_unchanged']:.3f}/{v['conf_ratio']:.3f}" for k, v in pc["per_perturbation"].items()))
        del model
        models.pop(name, None)
        if train.device().type == "mps":
            torch.mps.empty_cache()

    # ------------------------------------------------ gate (validity only)
    for name in AUG:
        r, m_in = results[name], results[name]["in_distribution"]
        checks += [check(f"{name} macro-AUC (test, in-distribution)", m_in["macro_auc"], ">=", AUC_MIN),
                   check(f"{name} most-common-class share (test, in-distribution)", m_in["most_common_class_share"],
                         "<=", TOP_SHARE_MAX),
                   check(f"{name} accepts 1000- and 5000-sample inputs",
                         all(r["length_checks"].values()) and r["shortest_train_input_ok"], "==", True,
                         note=f"{len(las_ids)} LAS probes at each native length: finite, shape (n, {n_classes}); "
                              f"and a {round(1000 * AUG[name][0])}-sample input (shortest in training)")]
    log("running " + TEST_FILE)
    tests_ok, tests_tail = run_tests()
    log(f"{TEST_FILE} {'passed' if tests_ok else 'FAILED'}: {tests_tail}")
    checks.append(check("tests show augmentation never touches validation or test signals", tests_ok, "==", True,
                        note=f"{TEST_FILE}: {tests_tail.splitlines()[-1] if tests_tail else ''}"))
    finite = {n: all_finite({k: v for k, v in o.items() if k != "per_perturbation"})
              and all_finite({f"{p}_{k}": v for p, d in o["per_perturbation"].items() for k, v in d.items()})
              and o["ig_finite"] and o["ig_all_retained_used"]
              for n, o in ind_out.items()}
    checks.append(check("no NaN or infinite value in any indicator", all(finite.values()), "==", True,
                        note="LAS, LAS_enr, LAS_enr*, PS, CS, PS*, CS*, CGS and per-perturbation PS/CS for all four "
                             "models; every IG value finite; IG LAS uses every retained probe; "
                             + ", ".join(f"{n} {v}" for n, v in finite.items())))

    # ------------------------------------------------ decision rule
    trio = ["CNN-100", *AUG]
    gaps = {n: results[n]["gap"]["accuracy"] for n in trio}
    span = max(gaps.values()) - min(gaps.values())
    sh_auc = {n: results[n]["shifted"]["macro_auc"] for n in AUG}
    ps = {n: ind_out[n]["PS"] for n in order}
    decision = {"accuracy_gaps_points": {n: 100 * g for n, g in gaps.items()}, "gap_span_points": 100 * span,
                "span_ok": span >= SPAN_MIN, "shifted_macro_auc_augmented": sh_auc,
                "shifted_auc_ok": any(v >= SHIFT_AUC_MIN for v in sh_auc.values()),
                "PS": ps, "PS_off_ceiling": any(v < PS_CEILING for v in ps.values())}
    decision["axis_viable"] = decision["span_ok"] and decision["shifted_auc_ok"]
    log(f"decision rule: gap span {100 * span:.2f} points (>= {100 * SPAN_MIN:g}: {decision['span_ok']}); "
        f"shifted AUC {', '.join(f'{n} {v:.3f}' for n, v in sh_auc.items())} (>= {SHIFT_AUC_MIN}: "
        f"{decision['shifted_auc_ok']}); axis viable {decision['axis_viable']}; PS off ceiling (< {PS_CEILING}) "
        f"{decision['PS_off_ceiling']}")

    # ------------------------------------------------ flags
    for name in AUG:
        info, r = train_info[name], results[name]
        best_ep = info["best_epoch"]
        if best_ep == epochs and not args.smoke:
            flags.append(f"{name}: best val macro-AUC at the last epoch ({epochs}); may still be improving")
        if best_ep <= 2 and not args.smoke:
            flags.append(f"{name}: best val macro-AUC at epoch {best_ep}; later epochs never improved")
        if abs(info["val_macro_auc_reloaded"] - info["val_at_best"]["val_macro_auc"]) > 1e-4:
            flags.append(f"{name}: reloaded checkpoint val macro-AUC {info['val_macro_auc_reloaded']:.4f} != "
                         f"selected {info['val_at_best']['val_macro_auc']:.4f}")
        d = info["val_at_best"]["val_macro_auc"] - r["in_distribution"]["macro_auc"]
        if abs(d) > 0.05:
            flags.append(f"{name}: val vs test macro-AUC differ by {d:+.3f}")
        if info["n_batches_augmented"] != info["expected_batches"]:
            flags.append(f"{name}: {info['n_batches_augmented']} augmented batches, expected "
                         f"{info['expected_batches']} (epochs x training batches)")
        if info.get("reused_checkpoint"):
            flags.append(f"{name}: checkpoint reused from an earlier run (--reuse-checkpoints)")
        lo, hi = AUG[name]
        if not (lo <= info["s_min"] and info["s_max"] <= hi):
            flags.append(f"{name}: drawn s outside [{lo}, {hi}]: [{info['s_min']:.3f}, {info['s_max']:.3f}]")
    for name in order:
        zero = [c for c, a in zip(classes, results[name]["in_distribution"]["per_class_accuracy"])
                if a is not None and a == 0]
        if zero:
            flags.append(f"{name}: per-class in-distribution test accuracy 0 for {zero}")
    for r in rates:
        if not delin[r]["matches_stage1"]:
            flags.append(f"landmark masks at {r} Hz differ from Stage 1's probe_masks.npz")
    s3 = json.loads((ROOT / "results" / "s3" / "metrics.json").read_text())
    for name in ("CNN-100", "CNN-500"):             # same checkpoints, probes and code: only PS/CS/CGS may move
        if args.smoke:
            break
        pairs = {"gap accuracy": (results[name]["gap"]["accuracy"], s3["gap"][name]["gap"]["accuracy"]),
                 "shifted macro-AUC": (results[name]["shifted"]["macro_auc"], s3["gap"][name]["shifted"]["macro_auc"]),
                 "LAS": (ind_out[name]["LAS"], s3["indicators"][name]["indicators"]["LAS"]),
                 "LAS_enr": (ind_out[name]["LAS_enr"], s3["indicators"][name]["indicators"]["LAS_enr"])}
        off = {k: v for k, v in pairs.items() if abs(v[0] - v[1]) > 1e-6}
        if off:
            flags.append(f"{name}: differs from Stage 3: " + ", ".join(f"{k} {a:.6f} vs {b:.6f}" for k, (a, b) in off.items()))

    summary = {"seed": SEED, "epochs": epochs, "device": str(train.device()), "n_test": int(len(y_test)),
               "time_scale_ranges": AUG, "length_quantum": QUANTUM,
               "perturbations": [p[0] for p in protocol.perturbation_list(cfg)],
               "delineation": delin, "train": train_info, "gap": results, "indicators": ind_out,
               "decision_rule": decision, "tests_tail": tests_tail, "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    artifacts = [out / "metrics.json", out / "deviations.md", out / "run.log",
                 *[out / f"cnn18_100_{n.split('-')[-1]}.pt" for n in AUG],
                 *[out / f"history_100_{n.split('-')[-1]}.csv" for n in AUG]]
    artifacts = [str(p.relative_to(ROOT)) for p in artifacts if p.is_relative_to(ROOT)]

    if args.smoke:
        for c in checks:
            print(f"  [{'ok  ' if c['pass'] else 'FAIL'}] {c['name']}: {c['value']!r} {c['op']} {c['threshold']!r}")
        for f in flags:
            print(f"  [flag] {f}")
        log(f"SMOKE done in {time.time() - t_all:.0f}s; no gate written ({out})")
        return
    log(f"total runtime {(time.time() - t_all) / 60:.1f} min")
    write_gate(4, checks, flags, artifacts)


if __name__ == "__main__":
    main()
