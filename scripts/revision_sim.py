"""Model runs for the revision (all post hoc). The frozen model L1 is not changed.
usage: python scripts/revision_sim.py [n_processes]     -> validation/revision/*.csv, sim.txt
"""
import os, sys, json
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from scipy.optimize import brentq, least_squares
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import validate_ixt1 as V, validate_vpattern as VP
from sim import calibrate as C, anatomy as an, pathology as pa, surgery as su, fast, benchmark as B
from sim.model import load_eye, muscle_paths
from sim.binocular import normal_patient
OUT = ROOT / "validation/revision"; OUT.mkdir(parents=True, exist_ok=True)

def cohort_pred(eye, h=None):
    c = V.load_cohort(); h = c.H_pre.to_numpy() if h is None else h
    return np.array([V.safe(V.predict_one, eye, hh, V.plan_of(r), V.fix_eye(r)) for hh, r in zip(h, c.itertuples())])

# ---- 1. alternative inputs and derivative d(post)/d(pre)
def job_input(name):
    c = V.load_cohort(); e = V.read("IXT1OcuAlign"); e = e[e.Visit == "Enrollment"].set_index("PtID")
    H = {k: c.PtID.map(V.signed_h(e[f"PACTHSize{k}"], e[f"PACTHType{k}"])) for k in ("Di", "Nr", "RDi")}
    r = V.read("IXT1Rand").set_index("PtID"); rand = -c.PtID.map(pd.to_numeric(r.DevHSize))
    s = pd.to_numeric(c.DevMeasSize, errors="coerce")
    closest = rand.where(s.isna(), -s)                      # 3 patients re-measured before surgery
    h = {"largest": pd.concat(list(H.values()), axis=1).min(axis=1), "dose_basis": closest, "remote": H["RDi"],
         "plus1": c.H_pre + 1, "minus1": c.H_pre - 1}[name].to_numpy(float)
    return name, h, cohort_pred(load_eye(), h)

# ---- 2. calibration: leave-one-out, reweighting, curvature constant
LO, HI = [0.1, 20.0, 0.2], [10.0, 200.0, 5.0]
def job_cal(a):
    name, w, ra = a
    base = load_eye(calibrated=False)
    if ra: base = base.with_(ra=ra)
    w = np.array(w)
    def f(x):
        try: return C.residuals(tuple(x), base) * w
        except Exception: return np.full(9, 30.0)
    best = min((least_squares(f, x0, bounds=(LO, HI), diff_step=1e-3, xtol=1e-10, ftol=1e-10)
                for x0 in ((1.0, 60.0, 1.0), (0.5, 45.0, 1.0), (2.0, 80.0, 1.5))), key=lambda r: r.cost)
    eye = C.make_eye(*best.x, base=base)
    z = C.residuals(tuple(best.x), base)
    J = best.jac
    return dict(name=name, x=best.x.tolist(), z=z.tolist(), jac=J.tolist(), pred=cohort_pred(eye).tolist())

# ---- 3. anatomy: one at a time and joint propagation
def vary(eye, axial=24.0, passive=1.0, ap=0.0, pul_v=0.0, pul_h=0.0, ins=None, orig=0.0, contact=None):
    """axial (mm); passive scale; rectus pulleys: AP, vertical, horizontal(temporal) shift (mm);
    ins: (6,) shift of the insertions along the muscle path (mm, + posterior); orig: AP shift of the origins (mm)."""
    e = an.apply(eye, an.Anatomy(axial, passive, ap))
    l0, _ = muscle_paths(e, np.zeros(3))
    p, o = e.pulley.copy(), e.origin.copy()
    p[:4, 1] += pul_v * 1e-3; p[:4, 2] += pul_h * 1e-3; o[:4, 0] += orig * 1e-3
    e2 = e.with_(pulley=p, origin=o)
    if ins is not None:
        for m, d in zip(("LR", "MR"), ins):
            if d: e2 = su.recess(e2, m, d)
    # the path length in primary position is that of the new anatomy: rescale the reference length Lp as well
    l1, _ = muscle_paths(e2, np.zeros(3))
    return e2.with_(l_opt=l1 - 0.0, l_tendon=np.zeros(6))

DOSE = {"BLR": ([("R", "LR", "recess", 6.7), ("L", "LR", "recess", 6.7)], "R"),
        "RR": ([("L", "LR", "recess", 6.6), ("L", "MR", "resect", 5.3)], "R")}
def two(eye, h=-28.1): return [V.safe(V.predict_one, eye, h, *DOSE[k]) for k in DOSE]
OAT = [("Axial length 21.0 / 24.2 mm (6-year-olds, about ±2 SD)", dict(axial=21.0), dict(axial=24.2)),
       ("Axial length 28 mm (high myopia)", dict(), dict(axial=28.0)),
       ("Passive muscle stiffness × 0.7 / 1.4", dict(passive=.7), dict(passive=1.4)),
       ("Rectus pulleys, anteroposterior −2 / +2 mm", dict(ap=-2.0), dict(ap=2.0)),
       ("Rectus pulleys, vertical −1 / +1 mm", dict(pul_v=-1.0), dict(pul_v=1.0)),
       ("Rectus pulleys, horizontal (nasal/temporal) −1 / +1 mm", dict(pul_h=-1.0), dict(pul_h=1.0)),   # at -2 mm a pulley would lie inside the globe
       ("Horizontal rectus insertions −1 / +1 mm", dict(ins=(-1, -1)), dict(ins=(1, 1))),
       ("Rectus origins (orbital depth) −3 / +3 mm", dict(orig=-3.0), dict(orig=3.0))]
def job_mc(a):
    """joint draws; kind 'anat' anatomy only, 'cal' calibrated parameters only, 'both'"""
    seed, kind, x, cov = a
    g = np.random.default_rng(seed)
    for _ in range(200):
        eye = load_eye()
        if kind != "anat":
            q = g.multivariate_normal(x, cov)
            if np.any(q <= np.array([.2, 25, .3])): continue
            base = load_eye(calibrated=False); eye = C.make_eye(*q, base=base)
        if kind != "cal":
            eye = vary(eye, axial=g.normal(22.61, .8), passive=np.exp(g.uniform(np.log(.7), np.log(1.4))),
                       ap=g.uniform(-2, 2), pul_v=g.normal(0, 1), pul_h=g.normal(0, 1), ins=g.normal(0, .7, 2), orig=g.normal(0, 1.5))
        return kind, cohort_pred(eye)
    return kind, np.full(263, np.nan)      # all-NaN rows: anatomies with a rectus pulley inside the globe (excluded in revision_tables.py)

# ---- 4. V pattern: vertical gaze angle
def job_vp(deg):
    a = np.radians(deg)
    def patt(p, fix="R"):
        d = B._dev(p, fix, [(0.0, a), (0.0, -a)]); return d[0, 0] - d[1, 0]
    VP._pattern = patt
    c = VP.load_cohort(); eye = load_eye(); rows = []
    for r in c.itertuples():
        plan, fix = VP.plan_of(r, "base")
        try:
            pre, cc = VP.preop(eye, r.H_pre, r.P_pre, fix); post = su.apply_plan(pre, plan)
            rows.append((deg, r.pt, r.io, cc, VP._primary(post, fix, 0), patt(post), r.P_pre, r.H_first, r.P_first))
        except Exception:
            rows.append((deg, r.pt, r.io, *[np.nan] * 3, r.P_pre, r.H_first, r.P_first))
    return pd.DataFrame(rows, columns="deg pt io c H P P_pre H_first P_first".split())

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    c = V.load_cohort()
    ref = pd.read_csv(ROOT / "validation/ixt1/predictions.csv")
    assert np.allclose(cohort_pred(load_eye()), ref.pred_L1, atol=1e-6), "frozen predictions not reproduced"
    print("frozen predictions reproduced", flush=True)
    with Pool(n) as pool:
        d = c[["PtID", "proc", "H_pre"]].copy()
        for name, h, p in pool.imap(job_input, ["largest", "dose_basis", "remote", "plus1", "minus1"]):
            d[f"H_{name}"], d[f"pred_{name}"] = h, p
        d.to_csv(OUT / "inputs.csv", index=False); print("inputs", d.isna().sum().sum(), flush=True)
        N = ["LR rec. bilateral", "LR rec. unilateral", "MR rec. bilateral", "minimum tension", "adduction", "abduction",
             "LR 8 mm ratio", "LR 12 mm ratio", "MR 8.5 mm ratio"]
        S = [("all", np.ones(9), None)] + [(f"without {k}", 1.0 - (np.arange(9) == i), None) for i, k in enumerate(N)]
        S += [("without the 3 rotation ratios", np.r_[np.ones(6), 0, 0, 0], None),
              ("without the 3 dose-responses", np.r_[0, 0, 0, np.ones(6)], None),
              ("SD of dose-responses x2", np.r_[[.5] * 3, np.ones(6)], None),
              ("SD of rotation ratios x2", np.r_[np.ones(6), [.5] * 3], None),
              ("curvature a = 6.24 g (6.93 %)", np.ones(9), 6.24 * 2 / 1.8)]
        cal = pool.map(job_cal, S, chunksize=1)
        json.dump(cal, open(OUT / "calibration.json", "w")); print("calibration", flush=True)
        J = np.array(cal[0]["jac"]); cov = np.linalg.inv(J.T @ J); x = np.array(cal[0]["x"])
        eye = load_eye(); b = two(eye); rows = [("standard", *b, *b)]
        assert np.allclose(two(vary(eye)), b, atol=1e-6)
        for k, lo, hi in OAT: rows.append((k, *two(vary(eye, **lo)), *two(vary(eye, **hi))))
        pd.DataFrame(rows, columns=["factor", "BLR_lo", "RR_lo", "BLR_hi", "RR_hi"]).to_csv(OUT / "anat_oat.csv", index=False)
        print("oat", flush=True)
        jobs = [(1000 * i + s, k, x, cov) for i, k in enumerate(("anat", "cal", "both")) for s in range(300)]
        res = pool.map(job_mc, jobs, chunksize=5)
        np.savez(OUT / "mc.npz", **{k: np.array([p for q, p in res if q == k]) for k in ("anat", "cal", "both")}); print("mc", flush=True)
        pd.concat(pool.map(job_vp, [15, 20, 25, 30, 35], chunksize=1)).to_csv(OUT / "vp_angle.csv", index=False)
    print("done")
