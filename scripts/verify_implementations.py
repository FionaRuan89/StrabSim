"""冻结模型（L1）上编译实现（numba）与参考实现（numpy/scipy）的一致性：随机病人，各有无手术两种情况。
输出 validation/verify/implementation_check.txt。
用法：python3 scripts/verify_implementations.py [病人数，默认 50]；并行进程数取环境变量 NCPUS（默认 1）。
参考实现在不可达注视位上很慢，建议多进程运行（NCPUS）。
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from sim import binocular, fast, surgery as su  # noqa: E402
from test_fast import random_patient  # noqa: E402

PLANS = [("LR", "recess", (4.0, 10.0)), ("MR", "recess", (3.0, 7.0)), ("MR", "resect", (3.0, 7.0)),
         ("LR", "resect", (3.0, 8.0)), ("IO", "recess", (8.0, 14.0)), ("SR", "recess", (2.0, 5.0))]


def one(seed):
    rng = np.random.default_rng(1000 + seed)
    base = random_patient(seed)
    m, op, (lo, hi) = PLANS[seed % len(PLANS)]
    plan = [("L" if rng.random() < 0.5 else "R", m, op, round(float(rng.uniform(lo, hi)) * 4) / 4)]
    out = []
    for label, pr in (("no surgery", base), ("surgery " + str(plan[0]), su.apply_plan(base, plan))):
        ref, got = binocular.deviations9(pr), fast.deviations9(pr)
        same = bool(np.array_equal(np.isnan(ref), np.isnan(got)))
        d = float(np.nanmax(np.abs(ref - got))) if np.isfinite(ref).any() else 0.0
        out.append((seed, label, d, same, int(np.isfinite(ref).sum()), int(np.isnan(ref).sum())))
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    with Pool(int(os.environ.get("NCPUS", 1))) as pool:
        res = [r for rs in pool.map(one, range(N)) for r in rs]
    rows = [f"seed {s:3d}  {lab:40s}  max |diff| = {d:.2e}  NaN positions identical: {same}"
            for s, lab, d, same, _, _ in res]
    txt = [f"compiled vs. reference implementation, frozen model L1, {N} random patients x (no surgery, surgery)",
           f"evaluated deviation components: {sum(r[4] for r in res)} finite, {sum(r[5] for r in res)} undefined "
           "(unreachable)",
           f"maximum absolute difference: {max(r[2] for r in res):.2e} (prism dioptres / degrees)",
           f"undefined positions identical in all cases: {all(r[3] for r in res)}", ""] + rows
    out = ROOT / "validation/verify"
    out.mkdir(parents=True, exist_ok=True)
    (out / "implementation_check.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt[:4]))
