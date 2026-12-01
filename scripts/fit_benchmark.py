"""对基准集全部病例做病理参数拟合（多起点 CMA-ES），结果写到 benchmark/fits/。耗时数小时，建议多进程运行。
用法：python scripts/fit_benchmark.py [进程数] [病例 id 前缀过滤] [病例目录名，默认 cases]
拟合总是用主模型 L1；cases_L1prime 的结果写到 fits_L1prime/（模型失配实验）。
环境变量 NOISEFREE=1：以真值（习惯注视眼的九方位）代替测量值，结果目录加后缀 _noisefree
（用于把结构失配与测量噪声分开）。
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

N_STARTS, MAX_EVALS = 5, 5000   # 5 个起点 × 至多 5,000 次


CASE_DIR = sys.argv[3] if len(sys.argv) > 3 else "cases"
FIT_DIR = "fits" if CASE_DIR == "cases" else CASE_DIR.replace("cases", "fits")
NOISEFREE = os.environ.get("NOISEFREE") == "1"
if NOISEFREE:
    FIT_DIR += "_noisefree"


def run(path):
    from sim.benchmark import visible
    from sim.fit import fit_case
    rec = json.loads(Path(path).read_text())
    if NOISEFREE:
        key = "dev_fix_R" if rec["fixing_eye"] == "R" else "dev_fix_L"
        rec["measured"]["hv_pd"] = [row[:2] for row in rec["true"][key]]
    t = time.time()
    res = fit_case(visible(rec), n_starts=N_STARTS, max_evals=MAX_EVALS)   # 只给可见字段；种子由病例编号确定（sim.fit.case_seed）
    out = {"case_id": rec["case_id"], "class": rec["class"], "severity": rec["severity"],
           "anatomy_index": rec["anatomy_index"], "fit": res, "true_pathology": rec["pathology"],
           "seconds": time.time() - t}
    (ROOT / "benchmark" / FIT_DIR / f"{rec['case_id']}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return rec["case_id"], out["seconds"], res["n_eval"]


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("NCPUS", "1"))
    prefix = sys.argv[2] if len(sys.argv) > 2 else ""
    (ROOT / "benchmark" / FIT_DIR).mkdir(parents=True, exist_ok=True)
    cases = sorted(str(p) for p in (ROOT / "benchmark" / CASE_DIR).glob(f"{prefix}*.json"))
    print(f"{len(cases)} 例，{nproc} 进程", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        for cid, sec, nev in pool.imap_unordered(run, cases):
            print(f"{cid}: {sec:.0f}s, {nev} 次仿真", flush=True)
    print(f"完成，用时 {time.time() - t0:.0f}s", flush=True)
