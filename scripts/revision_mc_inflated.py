"""Propagation of the calibration uncertainty with the covariance inflated for the misfit (reduced sum of squares).
usage: python scripts/revision_mc_inflated.py [n_processes]   (after revision_sim.py) -> validation/revision/mc_inflated.npz"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import revision_sim as R
import numpy as np
from multiprocessing import Pool
if __name__ == "__main__":
    cal = json.load(open(R.OUT / "calibration.json"))[0]
    J = np.array(cal["jac"]); x = np.array(cal["x"]); s2 = np.sum(np.square(cal["z"])) / 6; cov = np.linalg.inv(J.T @ J) * s2
    q = np.random.default_rng(0).multivariate_normal(x, cov, 100000)
    print("s2", s2, "share of draws rejected by the lower bounds", np.mean(np.any(q <= np.array([.2, 25, .3]), axis=1)), flush=True)
    jobs = [(5000 + 1000 * i + s, k, x, cov) for i, k in enumerate(("cal", "both")) for s in range(300)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p: res = p.map(R.job_mc, jobs, chunksize=5)
    np.savez(R.OUT / "mc_inflated.npz", **{k: np.array([v for q_, v in res if q_ == k]) for k in ("cal", "both")})
    pre = R.V.load_cohort(); b = (pre.proc == "BLR").to_numpy(); h = pre.H_pre.to_numpy()
    for k in ("cal", "both"):
        m = np.array([v for q_, v in res if q_ == k]); m = m[~np.isnan(m).any(1)]; c = m - h
        w = np.percentile(m, 97.5, 0) - np.percentile(m, 2.5, 0)
        print(k, len(m), "median SD all/BLR/RR", *[np.median(m.std(0, ddof=1)[i]).round(2) for i in (b | ~b, b, ~b)], "median width all/BLR/RR", *[np.median(w[i]).round(2) for i in (b | ~b, b, ~b)],
              "mean correction 95%", np.percentile(c[:, b].mean(1), [2.5, 50, 97.5]).round(1), np.percentile(c[:, ~b].mean(1), [2.5, 50, 97.5]).round(1), "RR-BLR", np.percentile(c[:, ~b].mean(1) - c[:, b].mean(1), [2.5, 50, 97.5]).round(1))
    print("done")
