"""换种子重拟合：检查多起点 CMA-ES 的结果与随机种子无关。建议多进程运行（28 例，32 进程约 10 分钟）。
用法：python scripts/refit_seed_check.py [进程数]
病例：12 个代表病例（标准解剖）+ 每类中度档解剖 1–4 共 16 例。种子 = case_seed + 1（与 benchmark/fits 不同）。
输出：每例与 benchmark/fits 的最优代价差、最优参数差（原始单位），以及全体最大值。结果不写文件。
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

N_STARTS, MAX_EVALS = 5, 5000
CASE_IDS = ([f"{c}-{s}-A0" for c in ("C1", "C2", "C3", "C4") for s in ("mild", "moderate", "severe")]
            + [f"{c}-moderate-A{a}" for c in ("C1", "C2", "C3", "C4") for a in (1, 2, 3, 4)])


def run(cid):
    import numpy as np
    from sim.benchmark import visible
    from sim.fit import case_seed, fit_case
    rec = json.loads((ROOT / "benchmark" / "cases" / f"{cid}.json").read_text())
    old = json.loads((ROOT / "benchmark" / "fits" / f"{cid}.json").read_text())["fit"]
    new = fit_case(visible(rec), n_starts=N_STARTS, max_evals=MAX_EVALS, seed=case_seed(cid) + 1)
    return cid, abs(new["best_cost"] - old["best_cost"]), float(np.max(np.abs(np.array(new["best"]) - old["best"])))


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("NCPUS", "1"))
    with Pool(nproc) as pool:
        res = sorted(pool.map(run, CASE_IDS))
    for cid, dc, dx in res:
        print(f"{cid}: Δcost {dc:.2e}  Δx {dx:.2e}")
    print(f"{len(res)} 例：代价最大差 {max(r[1] for r in res):.2e}，参数最大差 {max(r[2] for r in res):.2e}")
