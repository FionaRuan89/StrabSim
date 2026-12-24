"""Parameter recovery with less favourable measurements (post hoc): the 120 virtual patients are fitted again after
  duction       error in the duction scores: -1, 0 or +1 grade with probability 0.25, 0.5, 0.25, independent for each muscle and eye
  duction_corr  the same duction errors, and errors of the deviations that are correlated between the nine gaze positions (r = 0.5,
                separately for the horizontal and the vertical deviation; the standard deviation is unchanged)
The fit is unchanged and does not know about these errors.
usage: python scripts/revision_noise_fits.py fit [processes] [case prefix]     -> benchmark/fits_<scenario>/ (finished cases are skipped)
       python scripts/revision_noise_fits.py summary                          -> validation/revision/noise_fits.csv"""
import json, os, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np
SCEN = ("duction", "duction_corr"); RHO = 0.5

def perturb(rec, scen):
    from sim.measure import noise_sigma
    rng = np.random.default_rng(zlib.crc32(rec["case_id"].encode()) + 90210)
    for e in ("R", "L"):
        for m, s in rec["measured"]["motility"][e].items():
            d = int(rng.choice([-1, 0, 1], p=[.25, .5, .25]))
            if s is not None: rec["measured"]["motility"][e][m] = int(np.clip(s + d, -4, 4))
    if scen == "duction_corr":
        t = np.array(rec["true"]["dev_fix_" + rec["fixing_eye"]], float)[:, :2]; y = np.array(rec["measured"]["hv_pd"], float)
        sg = noise_sigma(np.nan_to_num(t)); z = (y - t) / sg                      # the original independent errors are one component
        y = t + sg * (np.sqrt(1 - RHO) * z + np.sqrt(RHO) * rng.normal(size=(1, 2)))
        rec["measured"]["hv_pd"] = [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in y]
    return rec

def run(a):
    from sim.benchmark import visible
    from sim.fit import fit_case
    scen, path = a; out = ROOT / "benchmark" / f"fits_{scen}" / Path(path).name
    if out.exists(): return f"{scen} {out.stem}: present"
    rec = perturb(json.loads(Path(path).read_text()), scen); t = time.time(); res = fit_case(visible(rec), n_starts=5, max_evals=5000)
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps({"case_id": rec["case_id"], "class": rec["class"], "severity": rec["severity"], "anatomy_index": rec["anatomy_index"],
        "measured": rec["measured"], "fit": res, "true_pathology": rec["pathology"], "seconds": time.time() - t}, indent=1)); tmp.replace(out)
    return f"{scen} {out.stem}: {time.time() - t:.0f} s"

def summary():
    import pandas as pd
    from summarize_fits import true_vector
    from sim import fast
    from sim.binocular import GAZE9
    from sim.fit import PARAMS, affected_side, fitting_eye, make_patient
    rows = []
    for scen in ("baseline",) + SCEN:
        for f in sorted((ROOT / "benchmark" / ("fits" if scen == "baseline" else f"fits_{scen}")).glob("*.json")):
            d = json.loads(f.read_text()); rec = json.loads((ROOT / "benchmark/cases" / f.name).read_text()); cls = d["class"]
            meas = np.array((rec if scen == "baseline" else d)["measured"]["hv_pd"], float); t = np.array(rec["true"]["dev_fix_" + rec["fixing_eye"]], float)[:, :2]
            x = np.array(d["fit"]["best"]); p = make_patient(cls, x, fitting_eye(rec), affected_side(rec))
            s = fast.deviations(*fast.pack_patient(p), rec["fixing_eye"] == "R", np.array(GAZE9), np.zeros(6))[:, :2]; q = lambda u: float(np.sqrt(np.nanmean(u ** 2)))
            rows.append(dict(scenario=scen, case=f.stem, cls=cls, sev=d["severity"], rms_true=q(s - t), noise=q(meas - t),
                             **{f"err_{n[0]}": abs(a - b) for n, a, b in zip(PARAMS[cls], x, true_vector(cls, rec["pathology"]))}))
    (ROOT / "validation/revision").mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows); r.to_csv(ROOT / "validation/revision/noise_fits.csv", index=False)
    print(r.groupby("scenario", sort=False).apply(lambda g: pd.Series({"n": len(g), "median rms": g.rms_true.median(), "p90 rms": g.rms_true.quantile(.9), "median noise": g.noise.median(), "closer than noise": (g.rms_true < g.noise).sum()}), include_groups=False).round(2))
    for c, g in r.groupby("cls"):
        e = [k for k in g if k.startswith("err_") and g[k].notna().any()]
        print(c); print(g.groupby("scenario", sort=False)[["rms_true", "noise"] + e].agg(["median", lambda v: v.quantile(.9)]).round(2).to_string())

if __name__ == "__main__":
    if sys.argv[1] == "summary": summary()
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 4; pre = sys.argv[3] if len(sys.argv) > 3 else ""
        for s in SCEN: (ROOT / "benchmark" / f"fits_{s}").mkdir(exist_ok=True)
        t0 = time.time(); cases = [str(p) for p in (ROOT / "benchmark/cases").glob(f"{pre}*.json")]
        cases.sort(key=lambda p: -json.loads((ROOT / "benchmark/fits" / Path(p).name).read_text())["seconds"])      # longest first
        with Pool(n) as pool:
            for m in pool.imap_unordered(run, [(s, c) for s in SCEN for c in cases]): print(m, flush=True)
        print(f"done {time.time() - t0:.0f} s", flush=True)
