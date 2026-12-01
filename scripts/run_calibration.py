"""复现校准（Robinson 型肌肉模型）。约 30 s。
用法：python scripts/run_calibration.py [L1|L1prime]

1. 拟合 3 个全局参数：眶组织刚度比例、神经支配上限 e_max（%）、全局肌力比例；
   9 个约束：3 项剂量效应、Collins 最低张力、正常内转 / 外转范围、3 项术后转动。
2. 在此基础上拟合斜肌无剂量术式的总张力保留比例（Elhusseiny 2020、Sun 2021）。
3. 输出未参与拟合的检查。结果需手工写入 sim/params/standard_eye.yaml 对应变体的 calibration 段。
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import calibrate as C  # noqa: E402
from sim import fast, pathology as pa, surgery as su  # noqa: E402
from sim.binocular import normal_patient  # noqa: E402
from sim.model import load_eye  # noqa: E402

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "L1"
X0S = ((1.0, 60.0, 1.0), (0.5, 45.0, 1.0), (2.0, 80.0, 1.5))
LO, HI = [0.1, 20.0, 0.2], [10.0, 200.0, 5.0]


def fit_global(base):
    def f(x):
        try:
            return C.residuals(tuple(x), base)
        except Exception:
            return np.full(len(C.RESIDUAL_NAMES), 30.0)
    best = None
    for x0 in X0S:
        r = least_squares(f, x0, bounds=(LO, HI), diff_step=1e-3, xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    return best


def main():
    print(f"== 模型变体 {VARIANT}")
    base = load_eye(calibrated=False, variant=VARIANT)
    r = fit_global(base)
    sd = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)))
    for n, v, s in zip(("眶组织刚度比例", "e_max（%）", "全局肌力比例"), r.x, sd):
        print(f"  {n} = {v:.4f} ± {s:.4f}")
    print(f"  条件数 {np.linalg.cond(r.jac):.0f}，代价 {r.cost:.3f}")
    for n, z in zip(C.RESIDUAL_NAMES, r.fun):
        print(f"  {n}: z = {z:+.2f}")
    eye = C.make_eye(*r.x, base=base)
    print("  预测剂量效应（按总量 PD/mm）:", np.round(C.predict(eye), 2), "目标 [2.05 2.10 2.91]")
    print("  术后转动比:", np.round(C.duction_ratios(eye), 3), "目标", [d[3] for d in C.DUCTION_TARGETS])

    r_io, r_so = C.fit_io_ratio(eye), C.fit_so_ratio(eye)
    e = C.io_myectomy_effects(eye, r_io)
    sl, ic = np.polyfit(e[:, 0], e[:, 1], 1)
    print(f"\n下斜肌部分切除保留比例 r_IO = {r_io:.4f}；矫正量 = {sl:.2f} × 术前 {ic:+.2f}；"
          f"R² = {np.corrcoef(e[:, 0], e[:, 1])[0, 1] ** 2:.3f}；术后 {np.round(e[:, 0] - e[:, 1], 1)}")
    _, g = C.sun_case(eye)
    print(f"上斜肌断腱保留比例 r_SO = {r_so:.4f}（Sun 病例双眼上斜肌增益 {g:.2f}）")

    print("\n未参与拟合的检查")
    print("  外直肌张力 g（内转 30/15/正前/外转 15/30）:",
          [round(float(C.muscle_tension_g(eye, h)[0]), 1) for h in (30, 15, 0, -15, -30)],
          "（Collins 1975：抛物线，作用方向外约 15° 最低 8–12 g，极端注视约 40 g）")
    print(f"  转动范围 上转 {C.reach_deg(eye, 0, 1):.1f}° 下转 {C.reach_deg(eye, 0, -1):.1f}°（Lee 2019：下转 47.1 ± 8.0°）")
    for m, d, doses in (("LR", -1.0, (8.0, 10.0, 12.5)), ("MR", 1.0, (6.0, 7.0, 8.5))):
        print(f"  {m} 后徙后单眼最大转动（°）:", [(x, round(C.reach_deg(su.recess(eye, m, x), d), 1)) for x in doses])
    n = normal_patient(eye)
    rows = []
    for c in (2.0, 4.0, 6.0):
        p = pa.io_contracture(n, c, sides=("R",))
        rows.append((c, round(float(fast.deviations9(p)[1, 4, 1]), 1),
                     round(float(fast.deviations9(su.apply_plan(p, [("R", "IO", "recess", 10.0)]))[1, 4, 1]), 1)))
    print("  右眼下斜肌挛缩 mm → 第一眼位 V 术前 / 后徙 10 mm 后：", rows)


if __name__ == "__main__":
    main()
