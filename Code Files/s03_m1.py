
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from src import data, probes, protocol, train
from src.config import ROOT, load_config, native_length
from src.gates import check, require_approved, stage_dir, write_gate
from src.models.cnn18 import CNN18


GAP_MIN = 0.05              
RETENTION_MIN = 0.80        
COLLAPSE_FLAG = 0.90        

SEED = 0
IG_BATCH = 2                
SMOKE_N = 50
CH1_CROP = 1000             
FIG_DIR = ROOT / "reports" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"




def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(rate: int, cfg: dict) -> CNN18:
    ck = torch.load(ROOT / "results" / "s2" / f"cnn18_{rate}.pt", map_location="cpu")
    if ck["rate"] != rate or ck["seed"] != SEED:
        raise ValueError(f"checkpoint mismatch: {ck['rate']} Hz seed {ck['seed']}")
    model = CNN18(cfg["training"]["output"], ck["n_classes"])
    model.load_state_dict(ck["state_dict"])
    return model.to(train.device()).eval()


def last_tanh_index(model: CNN18) -> int:
    return max(i for i, m in enumerate(model.features) if isinstance(m, torch.nn.Tanh))


@torch.no_grad()
def ch1_crop_proba(model: CNN18, X500: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Ch1's reference input: the first CH1_CROP samples of each 500 Hz record. Report-only; this
    bypasses the native-length check on purpose and never feeds the gate."""
    if X500.shape[1] != native_length(500):
        raise ValueError("expects native 500 Hz records")
    act = protocol._activation(model)
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X500), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X500[i:i + batch_size, :CH1_CROP], dtype=np.float32))
        out.append(act(model(xb.unsqueeze(1).to(dev))).float().cpu())
    return torch.cat(out).numpy()


def gap_ci(pred_in: np.ndarray, pred_sh: np.ndarray, y: np.ndarray, cfg: dict) -> list[float]:
    """Paired bootstrap 95% CI of the accuracy gap over test records (resamples and seed from config)."""
    a = cfg["analysis"]
    d = (pred_in == y).astype(float) - (pred_sh == y).astype(float)
    rng = np.random.default_rng(a["seed"])
    idx = rng.integers(0, len(d), size=(a["bootstrap_resamples"], len(d)))
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def central(n: int, grid: dict) -> np.ndarray:
    """Input samples between the first and last Grad-CAM bin centres (no edge-bin fill)."""
    t = np.arange(n)
    return (t >= grid["first_centre"]) & (t <= grid["last_centre"])


def gap(ind: dict, sh: dict) -> dict:
    keys = ["accuracy", "macro_recall", "macro_auc", "ch1_binary_accuracy"]
    out = {k: ind[k] - sh[k] for k in keys}
    out["per_class_accuracy"] = [a - b if a is not None and b is not None else None
                                 for a, b in zip(ind["per_class_accuracy"], sh["per_class_accuracy"])]
    return out


def per_signal_enr(attrs: np.ndarray, masks: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Per-signal LAS_enr, NaN where the signal is unusable (failed delineation or empty map)."""
    out = np.full(len(attrs), np.nan)
    for i, (a, m, k) in enumerate(zip(attrs, masks, kept)):
        r = protocol.las_signal(a, m) if k else None
        if r is not None:
            out[i] = r[2]
    return out


def all_finite(d: dict) -> bool:
    vals = [v for v in d.values() if isinstance(v, (int, float))]
    return bool(vals) and bool(np.isfinite(vals).all())


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_ig_vs_gradcam(path: pathlib.Path, ex: dict, enr: dict, grids: dict) -> None:
    """Row per model: one probe with landmark windows, |IG| and Grad-CAM (each scaled to its max),
    then the per-signal LAS_enr of both methods."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [3, 1.2]})
    for row, (name, e) in enumerate(ex.items()):
        ax = axes[row, 0]
        rate, sig, mask = e["rate"], e["signal"], e["mask"]
        n = min(len(sig), 4 * rate)                       # first 4 s for legibility
        t = np.arange(n) / rate
        for on, off in runs(mask[:n]):
            ax.axvspan(on / rate, off / rate, color=GRID, lw=0)
        ax.plot(t, sig[:n] / np.abs(sig[:n]).max(), color=MUTED, lw=1, label="ECG (scaled)")
        ax.plot(t, e["ig"][:n] / e["ig"].max(), color=BLUE, lw=1.2, label="|IG|")
        ax.plot(t, e["cam"][:n] / max(e["cam"].max(), 1e-12), color=ORANGE, lw=2, label="Grad-CAM")
        g = grids[name]
        ax.set_title(f"{name} at {rate} Hz, probe ecg_id {e['ecg_id']}  (Grad-CAM bin {g['bin_ms']:.0f} ms, "
                     f"receptive field {g['receptive_field_samples'] / rate:.2f} s)", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("time (s); grey = P, QRS, T windows", fontsize=8, color=MUTED)
        _style(ax)
        if row == 0:
            ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
        ax = axes[row, 1]
        vals = [enr[name]["IG"], enr[name]["Grad-CAM"]]
        vals = [v[np.isfinite(v)] for v in vals]
        bp = ax.boxplot(vals, widths=0.5, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], (BLUE, ORANGE)):
            patch.set(facecolor=c, alpha=0.35, edgecolor=c)
        for med in bp["medians"]:
            med.set(color=INK, lw=1.5)
        ax.axhline(1, color=MUTED, ls="--", lw=0.8)
        ax.set_xticks([1, 2], [f"IG\nn={len(vals[0])}", f"Grad-CAM\nn={len(vals[1])}"])
        ax.set_title("per-signal LAS_enr (1 = uniform)", fontsize=9, color=INK, loc="left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def fig_gap(path: pathlib.Path, res: dict, classes: list[str]) -> None:
    """Left: accuracy, macro recall, macro-AUC in-distribution vs shifted. Right: per-class accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    names = list(res)
    w = 0.38
    ax = axes[0]
    labels = [f"{n}\n{m}" for n in names for m in ("accuracy", "macro recall", "macro-AUC")]
    ind = [res[n]["in_distribution"][k] for n in names for k in ("accuracy", "macro_recall", "macro_auc")]
    sh = [res[n]["shifted"][k] for n in names for k in ("accuracy", "macro_recall", "macro_auc")]
    x = np.arange(len(labels))
    ax.bar(x - w / 2 - 0.01, ind, w, color=BLUE, label="in-distribution")
    ax.bar(x + w / 2 + 0.01, sh, w, color=ORANGE, label="shifted rate (native length)")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("in-distribution vs shifted test (fold 10)", fontsize=9, color=INK, loc="left")
    _style(ax)
    ax = axes[1]
    labels = [f"{n}\n{c}" for n in names for c in classes]
    ind = [res[n]["in_distribution"]["per_class_accuracy"][i] for n in names for i in range(len(classes))]
    sh = [res[n]["shifted"]["per_class_accuracy"][i] for n in names for i in range(len(classes))]
    x = np.arange(len(labels))
    ax.bar(x - w / 2 - 0.01, ind, w, color=BLUE)
    ax.bar(x + w / 2 + 0.01, sh, w, color=ORANGE)
    ax.set_xticks(x, classes * len(names), fontsize=7)
    for g, n in enumerate(names):                     # model name under each group of classes
        ax.text(g * len(classes) + (len(classes) - 1) / 2, -0.16, n, ha="center", fontsize=8, color=INK,
                transform=ax.get_xaxis_transform())
        if g:
            ax.axvline(g * len(classes) - 0.5, color=MUTED, lw=0.6)
    ax.set_ylim(0, 1)
    ax.set_title("per-class accuracy (recall)", fontsize=9, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="50 records / probes, no gate")
    args = ap.parse_args()

    require_approved(3)
    t_all = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    train.seed_everything(SEED)
    out = pathlib.Path(tempfile.mkdtemp(prefix="s3_smoke_")) if args.smoke else stage_dir(3)
    fig_dir = out if args.smoke else FIG_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    classes = cfg["data"]["classes"]
    n_classes = len(classes)
    rates = cfg["data"]["rates_hz"]
    log(f"output {out}; device {train.device()}" + ("  [SMOKE]" if args.smoke else ""))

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
    if args.smoke:
        las_ids, ps_ids = las_ids[:SMOKE_N], ps_ids[:SMOKE_N]
        sel = np.concatenate([np.flatnonzero(y_test == c)[:SMOKE_N // n_classes] for c in range(n_classes)])
        test = {r: (v[0][sel], v[1][sel], v[2][sel]) for r, v in test.items()}
        y_test = y_test[sel]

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

    results, ind_out, grids, examples, enr_sig = {}, {}, {}, {}, {}
    flags, checks = [], []
    for rate in rates:
        other = [r for r in rates if r != rate][0]
        name = f"CNN-{rate}"
        model = load_model(rate, cfg)

        # ---------------------------------------- ground truth: gap both ways (labels used here only)
        p_in = protocol.predict_proba(model, test[rate][0], rate)
        p_sh = protocol.predict_proba(model, test[other][0], other)       # native length of the other rate
        m_in = protocol.metrics(p_in, y_test, n_classes)
        m_sh = protocol.metrics(p_sh, y_test, n_classes)
        res = {"rate": rate, "shifted_rate": other, "shifted_length": native_length(other),
               "in_distribution": m_in, "shifted": m_sh, "gap": gap(m_in, m_sh),
               "shifted_pred_counts": np.bincount(p_sh.argmax(1), minlength=n_classes).tolist()}
        if rate == 100:                                # Ch1's 2 s crop reference (report-only)
            m_crop = protocol.metrics(ch1_crop_proba(model, test[500][0]), y_test, n_classes)
            res["ch1_crop_reference"] = {"shifted": m_crop, "gap": gap(m_in, m_crop)}
        res["gap_accuracy_ci95"] = gap_ci(p_in.argmax(1), p_sh.argmax(1), y_test, cfg)
        results[name] = res
        log(f"{name}: in-dist acc {m_in['accuracy']:.4f} recall {m_in['macro_recall']:.4f} "
            f"AUC {m_in['macro_auc']:.4f} | on {other} Hz ({native_length(other)} samples): "
            f"acc {m_sh['accuracy']:.4f} recall {m_sh['macro_recall']:.4f} AUC {m_sh['macro_auc']:.4f} | "
            f"gap acc {res['gap']['accuracy']:+.4f}; shifted top-class share {m_sh['most_common_class_share']:.3f}")
        log(f"{name}: shifted per-class acc " + ", ".join(f"{c} {a if a is None else round(a, 3)}" for c, a in
                                                         zip(classes, m_sh["per_class_accuracy"])))
        if "ch1_crop_reference" in res:
            c = res["ch1_crop_reference"]["shifted"]
            log(f"{name}: Ch1 2 s crop reference: acc {c['accuracy']:.4f}, binary acc {c['ch1_binary_accuracy']:.4f} "
                f"(in-dist binary acc {m_in['ch1_binary_accuracy']:.4f})")
        if m_sh["most_common_class_share"] > COLLAPSE_FLAG:
            flags.append(f"{name}: shifted-test collapse, {m_sh['most_common_class_share']:.3f} of predictions on "
                         f"{other} Hz input in one class "
                         f"({classes[int(np.argmax(res['shifted_pred_counts']))]})")

        # ---------------------------------------- indicators at the training rate (no labels)
        Xl, (mk, kept) = X_las[rate], masks[rate]
        t0 = time.time()
        ig = protocol.ig_attributions(model, Xl, rate, cfg, batch_size=IG_BATCH)
        t_ig = time.time() - t0
        layer = last_tanh_index(model)
        cam, grid = protocol.gradcam_attributions(model, Xl, rate, layer)
        grids[name] = {**grid, "layer_index": layer}
        cov = delin[rate]["coverage"]
        las_ig = protocol.las_model(ig, mk, kept)
        las_cam = protocol.las_model(cam, mk, kept)
        X_ps = data.rows_for_ids(X[rate], table, ps_ids)                  # probe_ids.json order
        pc = protocol.ps_cs(model, X_ps, rate, cfg)
        cg = protocol.cgs(las_ig["LAS_enr"], cov, pc["PS"], pc["CS"], cfg)
        e_ig, e_cam = per_signal_enr(ig, mk, kept), per_signal_enr(cam, mk, kept)
        c = central(Xl.shape[1], grid)                  # both methods on the centre only (no edge fill)
        mk_c = mk & c[None]
        kept_c = kept & mk_c.any(1)
        central_cmp = {m: {k: v for k, v in protocol.las_model(a[:, c], mk_c[:, c], kept_c).items()
                           if k in ("LAS", "LAS_enr", "n_used")} for m, a in (("IG", ig), ("Grad-CAM", cam))}
        attr_finite = {"IG": bool(np.isfinite(ig).all()), "Grad-CAM": bool(np.isfinite(cam).all())}
        both = np.isfinite(e_ig) & np.isfinite(e_cam)
        rho = float(spearmanr(e_ig[both], e_cam[both]).statistic) if both.sum() > 2 else float("nan")
        enr_sig[name] = {"IG": e_ig, "Grad-CAM": e_cam}
        ind = {"LAS": las_ig["LAS"], "LAS_enr": las_ig["LAS_enr"], "LAS_enr*": cg["LAS_enr*"],
               "PS": pc["PS"], "CS": pc["CS"], "PS*": cg["PS*"], "CS*": cg["CS*"], "CGS": cg["CGS"],
               "coverage_ref": cov, "LAS_n_used": las_ig["n_used"], "LAS_n_probes": las_ig["n_probes"],
               "PS_CS_n_probes": len(ps_ids), "per_perturbation": pc["per_perturbation"],
               "ig_seconds": round(t_ig, 1)}
        keys = ("LAS", "LAS_enr", "LAS_enr_sd", "n_used")
        cam_cmp = {"IG": {k: las_ig.get(k, float("nan")) for k in keys},
                   "Grad-CAM": {k: las_cam.get(k, float("nan")) for k in keys},
                   "central_samples_only": central_cmp, "attributions_finite": attr_finite,
                   "IG_all_retained_used": bool(las_ig["n_used"] == kept.sum()),
                   "Grad-CAM_empty_maps": int(kept.sum() - las_cam["n_used"]),
                   "spearman_per_signal_LAS_enr": rho, "n_both": int(both.sum()), "grid": grids[name]}
        ind_out[name] = {"indicators": ind, "ig_vs_gradcam": cam_cmp}
        log(f"{name}: LAS {ind['LAS']:.4f}  LAS_enr {ind['LAS_enr']:.4f}  LAS_enr* {ind['LAS_enr*']:.4f}  "
            f"PS {ind['PS']:.4f}  CS {ind['CS']:.4f}  CGS {ind['CGS']:.4f}  (LAS n={las_ig['n_used']}, IG {t_ig:.0f}s)")
        log(f"{name}: Grad-CAM LAS {las_cam['LAS']:.4f} LAS_enr {las_cam['LAS_enr']:.4f} (n={las_cam['n_used']}); "
            f"Spearman IG vs Grad-CAM per-signal LAS_enr {rho:.3f}; bin {grid['bin_ms']:.1f} ms, "
            f"receptive field {grid['receptive_field_samples']:.0f} samples")
        log(f"{name}: centre samples only: IG LAS_enr {central_cmp['IG']['LAS_enr']:.4f}, Grad-CAM LAS_enr "
            f"{central_cmp['Grad-CAM']['LAS_enr']:.4f}; gap acc 95% CI "
            f"[{100 * res['gap_accuracy_ci95'][0]:+.2f}, {100 * res['gap_accuracy_ci95'][1]:+.2f}] points")
        if attr_finite["Grad-CAM"] and las_cam["n_used"] < kept.sum():
            flags.append(f"{name}: Grad-CAM map all zero after ReLU for {int(kept.sum() - las_cam['n_used'])} "
                         f"retained probes (excluded from Grad-CAM LAS)")

        i = int(np.flatnonzero(kept)[0])                  # first retained LAS probe, fixed by probe order
        examples[name] = {"rate": rate, "ecg_id": int(las_ids[i]), "signal": Xl[i], "mask": mk[i],
                          "ig": ig[i], "cam": cam[i]}
        del model
        if train.device().type == "mps":
            torch.mps.empty_cache()

    # ------------------------------------------------ figures
    fig_cam = fig_dir / "m1_ig_vs_gradcam.png"
    fig_ig_vs_gradcam(fig_cam, examples, enr_sig, grids)
    fig_g = fig_dir / "m1_gap.png"
    fig_gap(fig_g, results, classes)

    # ------------------------------------------------ gate
    gaps = {n: r["gap"]["accuracy"] for n, r in results.items()}
    best = max(gaps, key=gaps.get)
    checks.append(check("accuracy gap (points) in at least one direction", 100 * gaps[best], ">=", 100 * GAP_MIN,
                        note="max over models of in-distribution minus shifted accuracy; "
                             + ", ".join(f"{n} {100 * g:+.2f}" for n, g in gaps.items())))
    for r in rates:
        checks.append(check(f"delineation retention on the LAS probes at {r} Hz", delin[r]["retention"], ">=",
                            RETENTION_MIN, note=f"{delin[r]['n_kept']}/{delin[r]['n']}; "
                                                f"matches Stage 1 masks: {delin[r]['matches_stage1']}"))
    finite = {n: all_finite({k: v for k, v in o["indicators"].items() if k != "per_perturbation"})
              and all_finite({f"{m}_{k}": v for m in ("IG", "Grad-CAM")
                              for k, v in o["ig_vs_gradcam"][m].items()})
              and all(o["ig_vs_gradcam"]["attributions_finite"].values())
              and o["ig_vs_gradcam"]["IG_all_retained_used"]
              for n, o in ind_out.items()}
    for n, o in ind_out.items():
        if not np.isfinite(o["ig_vs_gradcam"]["spearman_per_signal_LAS_enr"]):
            flags.append(f"{n}: Spearman IG vs Grad-CAM per-signal LAS_enr is NaN")
    checks.append(check("no NaN or infinite value in any indicator", all(finite.values()), "==", True,
                        note="LAS, LAS_enr, LAS_enr*, PS, CS, PS*, CS*, CGS and IG / Grad-CAM LAS for both models; "
                             "every IG and Grad-CAM value finite; IG LAS uses every retained probe; "
                             + ", ".join(f"{n} {v}" for n, v in finite.items())))
    checks.append(check("IG vs Grad-CAM figure saved", fig_cam.exists() and fig_cam.stat().st_size > 10_000
                        and fig_cam.stat().st_mtime >= t_all,
                        "==", True, note=str(fig_cam.relative_to(ROOT)) if fig_cam.is_relative_to(ROOT) else str(fig_cam)))
    for r in rates:
        if not delin[r]["matches_stage1"]:
            flags.append(f"landmark masks at {r} Hz differ from Stage 1's probe_masks.npz")

    (out / "deviations.md").write_text("# Stage 3 deviations and implementation choices\n\n"
                                       + "\n".join(DEVIATIONS) + "\n")
    summary = {"seed": SEED, "device": str(train.device()), "n_test": int(len(y_test)),
               "delineation": delin, "gap": results, "indicators": ind_out,
               "las_probe_ids_shown": {n: e["ecg_id"] for n, e in examples.items()},
               "runtime_s": round(time.time() - t_all, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    artifacts = [out / "metrics.json", out / "deviations.md", out / "run.log", fig_cam, fig_g]
    artifacts = [str(p.relative_to(ROOT)) for p in artifacts if p.is_relative_to(ROOT)]

    if args.smoke:
        for c in checks:
            print(f"  [{'ok  ' if c['pass'] else 'FAIL'}] {c['name']}: {c['value']!r} {c['op']} {c['threshold']!r}")
        for f in flags:
            print(f"  [flag] {f}")
        log(f"SMOKE done in {time.time() - t_all:.0f}s; no gate written ({out})")
        return
    log(f"total runtime {(time.time() - t_all) / 60:.1f} min")
    write_gate(3, checks, flags, artifacts)


if __name__ == "__main__":
    main()
