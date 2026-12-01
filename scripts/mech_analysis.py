"""误差的力学分析（事后分析）。只做正向计算，不改模型。

A. 内直肌截除为什么偏强：各水平直肌每 mm 后徙 / 截除引起的长度变化（% l_opt）、包绕弧、力臂与剂量效应；
   把 IXT1 R&R 平均剂量的模型矫正量分解为外直肌部分与内直肌部分。
B. 双外直肌后徙后模型的 V 征为什么加重：上方 / 下方偏斜的变化；反事实（无下斜肌挛缩、外直肌滑轮固定、L1′）；
   外直肌在上方 / 下方注视时的长度与水平力臂，后徙前后对比。
输出：validation/mech/mech_analysis.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim import pathology as pa, surgery as su  # noqa: E402
from sim.benchmark import _pattern, _primary, _tonic_for  # noqa: E402
from sim.binocular import normal_patient  # noqa: E402
from sim.model import MUSCLES, load_eye, muscle_paths  # noqa: E402
from sim.statics import listing_theta  # noqa: E402

OUT = ROOT / "validation/mech"
L = []
P = L.append
LR, MR = MUSCLES.index("LR"), MUSCLES.index("MR")


def xt_patient(eye, h=-25.0, fix="R"):
    n = normal_patient(eye)
    return pa.tonic(n, _tonic_for(n, fix, h))


def arc_mm(eye, theta, i):
    """包绕弧长（mm）：总长 − 起点到滑轮 − 滑轮到切点；未包绕为 0。"""
    length, _ = muscle_paths(eye, theta)
    from sim.model import rotmat
    pu = rotmat(eye.pulley_k[i] * theta) @ eye.pulley[i]
    p = np.linalg.norm(pu)
    sa = np.sqrt(1 - (eye.radius / p) ** 2)
    ins = eye.insertion[i] @ rotmat(theta).T
    straight = np.linalg.norm(ins - pu)
    wrap = length[i] - np.linalg.norm(pu - eye.origin[i]) - p * sa
    return max(0.0, wrap * 1e3) if (length[i] - np.linalg.norm(pu - eye.origin[i])) > straight + 1e-12 else 0.0


def part_a():
    eye = load_eye()
    th0 = np.zeros(3)
    P("========== A. 内直肌截除为什么偏强")
    for m, i in (("LR", LR), ("MR", MR)):
        length, arm = muscle_paths(eye, th0)
        P(f"{m}: 第一眼位路径长 {length[i]*1e3:.1f} mm，l_opt {eye.l_opt[i]*1e3:.1f} mm，l_tendon {eye.l_tendon[i]*1e3:.1f} mm，"
          f"λ {eye.lam[i]:.3f}，水平力臂 {abs(arm[i,1])*1e3:.2f} mm，包绕弧 {arc_mm(eye, th0, i):.2f} mm")
        P(f"    截除 1 mm：ΔL = {100/(eye.l_opt[i]*1e3):.2f}% l_opt（与剂量无关）")
        for d in (2, 4, 6, 8):
            e2 = su.recess(eye, m, d)
            l2, a2 = muscle_paths(e2, th0)
            P(f"    后徙 {d} mm：路径缩短 {(length[i]-l2[i])*1e3:.2f} mm（{(length[i]-l2[i])/eye.l_opt[i]*100:.2f}% l_opt），"
              f"每 mm {(length[i]-l2[i])*1e3/d:.2f} mm；水平力臂 {abs(a2[i,1])*1e3:.2f} mm；包绕弧 {arc_mm(e2, th0, i):.2f} mm")
    P("")
    P("剂量效应（标准眼，术前外斜 25Δ，右眼注视，手术在左眼；Δ/mm，按该肌 mm 计）")
    pre = xt_patient(eye)
    h0 = _primary(pre, "R", 0)
    for lab, plan in (("外直肌后徙 5 mm", [("L", "LR", "recess", 5.0)]),
                      ("外直肌截除 5 mm", [("L", "LR", "resect", 5.0)]),
                      ("内直肌截除 5 mm", [("L", "MR", "resect", 5.0)]),
                      ("内直肌后徙 5 mm", [("L", "MR", "recess", 5.0)])):
        h = _primary(su.apply_plan(pre, plan), "R", 0)
        dose = sum(p[3] for p in plan)
        P(f"  {lab:12s}：术后 {h:+.2f}Δ，矫正 {abs(h - h0):.2f}Δ，{abs(h - h0)/dose:.2f}Δ/mm")
    P("")
    P("IXT1 R&R 平均剂量（外直肌 6.6 mm + 内直肌 5.3 mm，术前 −28.3Δ，非手术眼注视）的模型矫正量分解")
    pre = xt_patient(eye, -28.3, "L")
    h0 = _primary(pre, "L", 0)
    hl = _primary(su.apply_plan(pre, [("R", "LR", "recess", 6.6)]), "L", 0)
    hm = _primary(su.apply_plan(pre, [("R", "MR", "resect", 5.3)]), "L", 0)
    hb = _primary(su.apply_plan(pre, [("R", "LR", "recess", 6.6), ("R", "MR", "resect", 5.3)]), "L", 0)
    P(f"  只做外直肌：{hl-h0:+.2f}Δ；只做内直肌：{hm-h0:+.2f}Δ；两者合做：{hb-h0:+.2f}Δ（交互 {hb-h0-(hl-h0)-(hm-h0):+.2f}Δ）")
    P("  IXT1 8 周观测：R&R 矫正 27.4Δ，模型 33.0Δ；BLR 观测 22.2Δ，模型 24.1Δ（validate_ixt1.py 的结果）")
    pre_b = xt_patient(eye, -28.0, "R")
    hb2 = _primary(su.apply_plan(pre_b, [("R", "LR", "recess", 6.7), ("L", "LR", "recess", 6.7)]), "R", 0)
    P(f"  对照：BLR 6.7 + 6.7 mm（术前 −28.0Δ）：{hb2 - _primary(pre_b, 'R', 0):+.2f}Δ")
    # 若内直肌截除每 mm 只相当于 κ mm，矫正量需降多少
    target = 27.4 - (hl - h0) * 27.4 / (hb - h0) if hb != h0 else np.nan
    f = lambda k: _primary(su.apply_plan(pre, [("R", "LR", "recess", 6.6), ("R", "MR", "resect", 5.3 * k)]), "L", 0) - h0 - (hb - h0) * 27.4 / 33.0  # noqa: E731
    try:
        k = brentq(f, 0.05, 1.0)
        P(f"  若外直肌部分与 BLR 一样准确，要把 R&R 的模型矫正量按观测/模型比例（27.4/33.0）降下来，内直肌截除的等效比例约为 {k:.2f}")
    except ValueError:
        P("  （等效比例求解失败）")
    _ = target


def lr_geometry(eye, label):
    P(f"  {label}")
    for name, v in (("上方 25°", 25.0), ("正前", 0.0), ("下方 25°", -25.0)):
        th = listing_theta(0.0, np.radians(v))
        length, arm = muscle_paths(eye, th)
        P(f"    {name}：外直肌长 {length[LR]*1e3:.2f} mm，水平力臂 {abs(arm[LR,1])*1e3:.2f} mm；"
          f"内直肌长 {length[MR]*1e3:.2f} mm，水平力臂 {abs(arm[MR,1])*1e3:.2f} mm")


def v_case(eye, h=-30.0, p=-17.0, c=None):
    n = normal_patient(eye)

    def with_c(cc):
        q = pa.io_contracture(n, cc)
        return pa.tonic(q, _tonic_for(q, "R", h))
    if c is None:
        c = brentq(lambda cc: _pattern(with_c(cc), "R") - p, 0.0, 25.0, xtol=1e-6)
    return with_c(c), c


def updown(pt):
    from sim.benchmark import _dev
    d = _dev(pt, "R", [(0.0, np.radians(25.0)), (0.0, 0.0), (0.0, np.radians(-25.0))])
    return d[:, 0]


def part_b():
    P("")
    P("========== B. 双外直肌后徙（每眼 7 mm）后 V 征的变化（右眼注视；H：内斜为正；P = H_上 − H_下，V 征 < 0）")
    blr = [("R", "LR", "recess", 7.0), ("L", "LR", "recess", 7.0)]
    base = load_eye()
    eye_lrfix = base.with_(pulley_k=np.where(np.arange(6) == LR, 0.0, base.pulley_k))
    rows = [("L1，V 征 17Δ（c 拟合）", base, None), ("L1，无下斜肌挛缩（c = 0）", base, 0.0),
            ("L1，外直肌滑轮固定，V 征 17Δ", eye_lrfix, None), ("L1′（被动滑轮），V 征 17Δ", load_eye(variant="L1prime"), None)]
    for lab, eye, c in rows:
        pre, cc = v_case(eye, c=c)
        post = su.apply_plan(pre, blr)
        a, b = updown(pre), updown(post)
        P(f"  {lab}（c = {cc:.1f} mm）")
        P(f"    术前 上/正前/下 = {a[0]:+.1f} / {a[1]:+.1f} / {a[2]:+.1f}，P = {a[0]-a[2]:+.1f}")
        P(f"    术后 上/正前/下 = {b[0]:+.1f} / {b[1]:+.1f} / {b[2]:+.1f}，P = {b[0]-b[2]:+.1f}；"
          f"变化 上 {b[0]-a[0]:+.1f}，正前 {b[1]-a[1]:+.1f}，下 {b[2]-a[2]:+.1f}，ΔP = {(b[0]-b[2])-(a[0]-a[2]):+.1f}")
    P("")
    P("  分解：只在一只眼做外直肌后徙 7 mm（L1，V 征 17Δ）")
    pre, _ = v_case(base)
    a = updown(pre)
    for lab, plan in (("只做非注视眼（左）", [("L", "LR", "recess", 7.0)]), ("只做注视眼（右）", [("R", "LR", "recess", 7.0)])):
        b = updown(su.apply_plan(pre, plan))
        P(f"    {lab}：变化 上 {b[0]-a[0]:+.1f}，正前 {b[1]-a[1]:+.1f}，下 {b[2]-a[2]:+.1f}，ΔP = {(b[0]-b[2])-(a[0]-a[2]):+.1f}")
    P("")
    P("外直肌几何（标准眼，Listing 眼位上下注视，非注视眼的实际眼位与此略有不同）")
    lr_geometry(base, "术前")
    lr_geometry(su.recess(base, "LR", 7.0), "外直肌后徙 7 mm 后")
    lr_geometry(su.recess(eye_lrfix, "LR", 7.0), "外直肌滑轮固定 + 后徙 7 mm")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    part_a()
    part_b()
    (OUT / "mech_analysis.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
