"""生成虚拟病例基准集（L1 120 例到 benchmark/cases/，L1′ 代表病例 12 例到 benchmark/cases_L1prime/），并写 benchmark/index.csv。
约 2–3 分钟（含导入与 numba 编译约 45 s）。
用法：python scripts/make_benchmark.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.benchmark import generate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
l1p = generate(ROOT / "benchmark" / "cases_L1prime", variant="L1prime", representative_only=True)
print(f"L1′ 失配病例 {len(l1p)} 例 → benchmark/cases_L1prime/")
recs = generate(ROOT / "benchmark" / "cases")
with open(ROOT / "benchmark" / "index.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case_id", "class", "severity", "anatomy_index", "representative", "fixing_eye",
                "axial_mm", "passive_scale", "pulley_ap_mm", "pathology", "measured_nan", "true_primary_H", "true_primary_V"])
    for r in recs:
        fi = "dev_fix_R" if r["fixing_eye"] == "R" else "dev_fix_L"
        prim = r["true"][fi][4]
        nan = sum(x is None for row in r["measured"]["hv_pd"] for x in row)
        w.writerow([r["case_id"], r["class"], r["severity"], r["anatomy_index"], r["representative"], r["fixing_eye"],
                    round(r["anatomy"]["axial_mm"], 2), round(r["anatomy"]["passive_scale"], 3),
                    round(r["anatomy"]["pulley_ap_mm"], 2),
                    ";".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r["pathology"].items()),
                    nan, prim[0], prim[1]])
print(f"写出 {len(recs)} 例")
