
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

from src import data, probes, protocol
from src.config import ROOT, load_config
from src.gates import check, require_approved, stage_dir, write_gate

# Gate thresholds, copied from PLAN.md Stage 1 (tests/test_protocol.py checks they still match).
N_SINGLE = 16244
N_SPLIT = {"train": 12957, "val": 1637, "test": 1650}

# Reported, never gated here: Stage 3 gates retention >= 0.80; Stage 0 measured r ~ 0.995.
RETENTION_FLAG = 0.80
ALIGN_FLAG_R = 0.98
N_ALIGN = 20


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rate_alignment(x100: np.ndarray, x500: np.ndarray) -> float:

    from scipy.signal import resample_poly
    rs = [np.corrcoef(a, resample_poly(b, 1, 5))[0, 1] for a, b in zip(x100, x500)]
    return float(np.median(rs))


def validate_probe_file(path: pathlib.Path, table, cfg: dict) -> dict:
    p = cfg["probes"]
    out = {"exists": path.exists()}
    if not out["exists"]:
        return {**out, "ok": False, "las_subset": False}
    pr = probes.load_probes(path)
    ps, las = pr.get("ps_cs_ecg_ids", []), pr.get("las_ecg_ids", [])
    in_table = set(ps) <= set(table.index)
    out.update(n_ps_cs=len(ps), n_las=len(las), n_ps_cs_unique=len(set(ps)), n_las_unique=len(set(las)),
               all_in_table=in_table,
               all_in_probe_fold=bool(in_table and (table.loc[ps, "strat_fold"] == p["fold"]).all()))
    out["ok"] = bool(len(set(ps)) == len(ps) == p["ps_cs_n"] and len(set(las)) == len(las) == p["las_n"]
                     and out["all_in_probe_fold"])
    out["las_subset"] = bool(len(las) > 0 and set(las) <= set(ps))
    return out


def run_tests() -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
    return r.returncode == 0, tail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="<= 50 records, no cache, no gate")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    require_approved(1)
    t0 = time.time()
    cfg = load_config()
    protocol.check_protocol(cfg)
    if args.smoke and args.out is None:
        import tempfile
        args.out = pathlib.Path(tempfile.mkdtemp(prefix="s1_smoke_"))   # never into results/s1
    out = args.out or stage_dir(1)
    out.mkdir(parents=True, exist_ok=True)
    classes = cfg["data"]["classes"]

    table = data.label_table(cfg)
    n_single = int(len(table))
    n_split = {k: int((table["split"] == k).sum()) for k in N_SPLIT}
    log(f"single-superclass records {n_single}; splits {n_split}")
    log("class counts: " + str(table["superclass"].value_counts().reindex(classes).to_dict()))

    if args.smoke:
        fold9 = table.index[table["strat_fold"] == cfg["probes"]["fold"]]
        table_used = table.loc[np.sort(fold9.to_numpy())[:50]]
        cfg["probes"].update(ps_cs_n=20, las_n=10)
        log("SMOKE: 50 fold-9 records, probes 20/10, no cache, no gate")
    else:
        table_used = table

    X = {}
    for rate in cfg["data"]["rates_hz"]:
        t = time.time()
        X[rate] = data.load_rate(rate, cfg, table_used, use_cache=not args.smoke)
        log(f"{rate} Hz signals {X[rate].shape} {X[rate].dtype} in {time.time() - t:.0f}s")
    nonfinite = {r: int((~np.isfinite(x)).sum()) for r, x in X.items()}
    rec_nonfinite = {r: int((~np.isfinite(x)).any(1).sum()) for r, x in X.items()}
    log(f"non-finite samples {nonfinite}; records with any {rec_nonfinite}")

    pr = probes.draw_probes(table_used, cfg)
    probe_path = out / "probe_ids.json"
    probes.save_probes(pr, probe_path)
    pf = validate_probe_file(probe_path, table_used, cfg)
    log(f"probe file check {pf}")

    las_ids = pr["las_ecg_ids"]
    las_X = {r: data.rows_for_ids(x, table_used, las_ids) for r, x in X.items()}
    align_r = rate_alignment(las_X[100][:N_ALIGN], las_X[500][:N_ALIGN])
    log(f"100 Hz vs decimated 500 Hz, median r over {min(N_ALIGN, len(las_ids))} probes: {align_r:.4f}")

    las_labels = table_used.loc[las_ids, "label"].to_numpy()       # reporting only
    masks, delin = {}, {}
    for rate, x in las_X.items():
        t = time.time()
        m, kept = protocol.landmark_masks(x, rate, cfg)
        masks[rate] = (m, kept)
        delin[rate] = {"retention": float(kept.mean()), "n_kept": int(kept.sum()), "n": int(len(kept)),
                       "coverage": protocol.probe_coverage(m, kept) if kept.any() else None,
                       "retention_by_class": {c: (float(kept[las_labels == i].mean()), int((las_labels == i).sum()))
                                              for i, c in enumerate(classes) if (las_labels == i).any()}}
        log(f"delineation {rate} Hz: retention {delin[rate]['retention']:.3f} "
            f"({delin[rate]['n_kept']}/{len(kept)}), coverage {delin[rate]['coverage']}  "
            f"[{time.time() - t:.0f}s]")
    np.savez_compressed(out / "probe_masks.npz", ecg_id=np.array(las_ids),
                        mask_100=masks[100][0], kept_100=masks[100][1],
                        mask_500=masks[500][0], kept_500=masks[500][1])

    log("running pytest")
    tests_ok, tests_tail = run_tests()
    log(f"pytest {'passed' if tests_ok else 'FAILED'}:\n{tests_tail}")

    def mix(ids):
        return table_used.loc[ids, "superclass"].value_counts().reindex(classes, fill_value=0).to_dict()

    summary = {"n_single": n_single, "n_split": n_split,
               "class_counts": table["superclass"].value_counts().reindex(classes).to_dict(),
               "class_counts_by_split": {s: table[table["split"] == s]["superclass"].value_counts()
                                         .reindex(classes, fill_value=0).to_dict() for s in N_SPLIT},
               "nonfinite_samples": nonfinite, "records_with_nonfinite": rec_nonfinite,
               "rate_alignment_median_r": align_r, "probe_file": pf,
               "probe_class_mix": {"ps_cs": mix(pr["ps_cs_ecg_ids"]), "las": mix(las_ids)},
               "delineation_las_probes": {str(k): v for k, v in delin.items()},
               "pytest_tail": tests_tail, "runtime_s": round(time.time() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))

    checks = [check("single-superclass records", n_single, "==", N_SINGLE),
              *[check(f"{k} records", n_split[k], "==", v) for k, v in N_SPLIT.items()],
              check("all tests pass", tests_ok, "==", True),
              check("probe_ids.json written", pf["ok"], "==", True,
                    note="re-read from disk: ps_cs_n and las_n unique ids, all in the probe fold"),
              check("LAS probe ids subset of PS/CS probe ids", pf["las_subset"], "==", True)]

    flags = []
    if any(nonfinite.values()):
        flags.append(f"non-finite samples in signals: {nonfinite} (records: {rec_nonfinite})")
    for rate, d in delin.items():
        if d["retention"] < RETENTION_FLAG:
            flags.append(f"LAS-probe delineation retention at {rate} Hz is {d['retention']:.3f} "
                         f"(< {RETENTION_FLAG}, the Stage 3 gate)")
    if not align_r > ALIGN_FLAG_R:
        flags.append(f"100 Hz vs decimated 500 Hz median r = {align_r:.4f} (<= {ALIGN_FLAG_R}): "
                     f"caches may be misaligned")

    artifacts = [str(p.relative_to(ROOT)) for p in (probe_path, out / "probe_masks.npz", out / "metrics.json")
                 if p.is_relative_to(ROOT)]
    artifacts += [str(data.cache_path(r).relative_to(ROOT)) for r in cfg["data"]["rates_hz"]] if not args.smoke else []

    if args.smoke:
        for c in checks:
            print(f"  [{'ok  ' if c['pass'] else 'FAIL'}] {c['name']}: {c['value']!r} {c['op']} {c['threshold']!r}")
        for f in flags:
            print(f"  [flag] {f}")
        log("SMOKE done; no gate written")
        return
    log(f"total runtime {time.time() - t0:.0f}s")
    write_gate(1, checks, flags, artifacts)


if __name__ == "__main__":
    main()
