"""可视化所需的计算：只调用已冻结的 sim 包，不修改其中任何参数或算法。

坐标与符号与 sim.binocular 相同：
- 注视位为世界坐标 Fick 角（度），h > 0 = 向患者右侧，v > 0 = 向上。
- 偏斜 H > 0 = 内斜，V > 0 = 右眼高，T > 0 = 非注视眼外旋（H、V 为 Δ，T 为度）。
"""
import numpy as np

from sim import fast
from sim.binocular import GAZE9, Patient
from viz.cases import true_params, true_patient  # noqa: F401（病例 -> 真实病人）
from sim.fit import affected_side, fitting_eye, make_patient
from sim.model import MUSCLES, load_eye, rotmat
from sim.surgery import apply_plan

GAZE9_DEG = np.degrees(np.array(GAZE9))          # (9, 2)，顺序：上排右→左、中排、下排


# ---------------- 病例 -> 病人模型 ----------------
def fitted_patient(record, fit_record):
    """拟合得到的个体化病人（标准眼 + 已知眼轴长 + 拟合参数）。fit_record 为 benchmark/fits/*.json 的内容。"""
    return make_patient(record["class"], fit_record["fit"]["best"], fitting_eye(record), affected_side(record))


def postop(patient, plan):
    """plan：[(眼, 肌肉, 术式, 剂量 mm 或 None), ...]，见 sim.surgery.apply_plan。"""
    return apply_plan(patient, plan)


# ---------------- 偏斜 ----------------
def deviations(patient, fix, gazes_deg):
    """注视眼 fix 注视各 gazes_deg（(n, 2)，度）时的偏斜 (n, 3)；注视眼无法对准的注视位为 NaN。"""
    gz = np.radians(np.asarray(gazes_deg, float).reshape(-1, 2))
    return fast.deviations(*fast.pack_patient(patient), fix == "R", np.ascontiguousarray(gz), np.zeros(6))


def nine_gaze(patient, fix):
    """九方位偏斜 (9, 3)，顺序同 GAZE9。"""
    return deviations(patient, fix, GAZE9_DEG)


# ---------------- Hess 图 ----------------
def hess_targets(inner=15.0, outer=30.0, step=15.0):
    """Hess 屏注视目标（度）：中心点、内野环（|h|、|v| 的最大值 = inner）、外野环（= outer），环上各点按逆时针排序。"""
    def ring(r):
        g = np.arange(-r, r + 1e-9, step)
        pts = np.array([(h, v) for v in g for h in g if np.isclose(max(abs(h), abs(v)), r)])
        return pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]
    return {"center": np.zeros((1, 2)), "inner": ring(inner), "outer": ring(outer)}


def hess(patient, inner=15.0, outer=30.0):
    """Hess 图数据：{眼: {'center'|'inner'|'outer': (targets, positions)}}。

    某眼的图 = 另一眼注视各目标时，该眼的实际注视方向（度，世界坐标 Fick 角）。
    由偏斜精确换算：非注视眼为左眼时 h = h_t + atan(H/100)、v = v_t − atan(V/100)；
    为右眼时 h = h_t − atan(H/100)、v = v_t + atan(V/100)。注视眼无法对准的目标为 NaN。
    注：目标按 Fick 角等间隔给出，没有按切线屏的投影换算。
    """
    tg = hess_targets(inner, outer)
    out = {}
    for side in ("R", "L"):
        fix = "L" if side == "R" else "R"
        sgn = -1.0 if side == "R" else 1.0
        out[side] = {}
        for key, t in tg.items():
            d = deviations(patient, fix, t)
            pos = t + np.degrees(np.column_stack([sgn * np.arctan(d[:, 0] / 100), -sgn * np.arctan(d[:, 1] / 100)]))
            out[side][key] = (t, pos)
    return out


# ---------------- 剂量-效应 ----------------
def dose_curve(patient, plan_of_dose, doses, fix, gazes_deg=((0.0, 0.0),)):
    """plan_of_dose(d) -> 方案；返回 (len(doses), len(gazes), 3) 的术后偏斜。"""
    return np.array([deviations(postop(patient, plan_of_dose(d)), fix, gazes_deg) for d in doses])


# ---------------- 三维几何 ----------------
def _slerp(a, b, n):
    om = np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    if om < 1e-12:
        return np.array([a, b])
    t = np.linspace(0, 1, n)[:, None]
    return (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)


def muscle_polylines(eye, theta=np.zeros(3), n_arc=24):
    """各肌肉在眼位 theta（解剖坐标转动向量，rad）下的路径折线（mm，解剖坐标：x 前、y 上、z 颞侧）。

    与 sim.model.muscle_paths 的几何完全相同：起点 → 滑轮（主动滑轮绕球心转 pulley_k·theta）
    → 止点；滑轮到止点一段与眼球相交时为切线段 + 大圆弧。
    返回 {肌肉: {'points': (n, 3), 'wrapped': bool, 'pulley': (3,), 'insertion': (3,), 'origin': (3,)}}。
    """
    r = eye.radius
    ins = eye.insertion @ rotmat(theta).T
    out = {}
    for i, m in enumerate(MUSCLES):
        pu = rotmat(eye.pulley_k[i] * theta) @ eye.pulley[i] if eye.pulley_k[i] else eye.pulley[i].copy()
        d = ins[i] - pu
        t = np.clip(-(pu @ d) / (d @ d), 0, 1)
        wrapped = np.linalg.norm(pu + t * d) < r * (1 - 1e-9)
        if wrapped:
            p = np.linalg.norm(pu)
            e1 = pu / p
            n = np.cross(pu, ins[i])
            n /= np.linalg.norm(n)
            e2 = np.cross(n, e1)
            ca = r / p
            tp = r * (ca * e1 + np.sqrt(1 - ca * ca) * e2)
            pts = np.vstack([eye.origin[i], pu, _slerp(tp, ins[i], n_arc)])
        else:
            pts = np.vstack([eye.origin[i], pu, ins[i]])
        out[m] = {"points": pts * 1e3, "wrapped": bool(wrapped), "pulley": pu * 1e3,
                  "insertion": ins[i] * 1e3, "origin": eye.origin[i] * 1e3}
    return out


def gaze_theta(h_deg, v_deg):
    """解剖坐标中的 Listing 眼位转动向量（h 为解剖坐标水平角：内转为正）。"""
    return fast.listing_theta(np.radians(h_deg), np.radians(v_deg))


def dose_panels(pre_pd=35.0):
    """剂量-效应三组曲线的数据（供可移植查看器使用）：
    外斜 / 内斜 pre_pd 的标准解剖共同性病人（右眼注视，左眼或双眼手术）的第一眼位矫正量，
    以及正常眼单侧垂直直肌后徙后的第一眼位 V（左眼注视）。剂量范围取 dose_bounds.yaml，网格 0.5 mm。
    注：L1 中同一剂量的效果随术前偏斜增大（接近正位时趋于饱和），因此水平肌不用正常眼作图。
    返回 [{'title', 'ylabel', 'ref'（完全矫正参考线或 None）, 'curves': [{'label', 'dose', 'y'}]}]。"""
    from pathlib import Path

    import yaml

    from sim import pathology as pa
    from sim.benchmark import _tonic_for
    from sim.binocular import normal_patient
    bounds = yaml.safe_load((Path(__file__).resolve().parents[1] / "sim/params/dose_bounds.yaml").read_text())
    n = normal_patient(load_eye())
    name = {"recess": "后徙", "resect": "截除"}
    panels = []
    for sign, title, items in (
            (-1, f"外斜 {pre_pd:.0f}Δ（右眼注视）", (("L", "LR", "recess"), ("L", "MR", "resect"), ("RL", "LR", "recess"))),
            (1, f"内斜 {pre_pd:.0f}Δ（右眼注视）", (("L", "MR", "recess"), ("L", "LR", "resect"), ("RL", "MR", "recess")))):
        p = pa.tonic(n, _tonic_for(n, "R", sign * pre_pd))
        h0 = nine_gaze(p, "R")[4, 0]
        curves = []
        for sides, m, op in items:
            lo, hi = bounds[m][op]["dose"]
            doses = np.arange(lo, hi + 1e-9, 0.5)
            y = dose_curve(p, lambda d, sides=sides, m=m, op=op: [(s_, m, op, float(d)) for s_ in sides], doses,
                           "R")[:, 0, 0]
            curves.append({"label": ("双眼" if len(sides) == 2 else "左眼") + name[op] + " " + m,
                           "dose": doses, "y": -sign * (y - h0)})
        panels.append({"title": title, "ylabel": "第一眼位矫正量（Δ）", "ref": pre_pd, "curves": curves})
    curves = []
    for m in ("SR", "IR"):
        lo, hi = bounds[m]["recess"]["dose"]
        doses = np.arange(lo, hi + 1e-9, 0.5)
        y = dose_curve(n, lambda d, m=m: [("R", m, "recess", float(d))], doses, "L")[:, 0, 1]
        curves.append({"label": "右眼后徙 " + m, "dose": doses, "y": y})
    panels.append({"title": "正常眼（左眼注视）", "ylabel": "第一眼位 V（Δ，+ 右眼高）", "ref": None, "curves": curves})
    return panels


__all__ = ["GAZE9_DEG", "Patient", "true_params", "true_patient", "fitted_patient", "postop", "deviations",
           "nine_gaze", "hess_targets", "hess", "dose_curve", "muscle_polylines", "gaze_theta", "dose_panels"]
