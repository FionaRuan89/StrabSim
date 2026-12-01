"""校准：按文献研究的实际条件模拟剂量效应，拟合少数全局参数。

剂量效应统一为：（术前偏斜 − 术后偏斜）/ 手术总量（mm，所有肌肉合计）。偏斜取第一眼位看远。

校准目标（数值取自全文；注意摘要数值与分组数值口径不同）
- Lee 2016 PLoS ONE（doi:10.1371/journal.pone.0160263），基本型间歇性外斜视儿童：
  * 双外直肌后徙 39 例：术前 27.8 PD，手术量按其表 1 插值为每眼 6.56 mm；
    结果部分报告 4.1 ± 0.4 PD/mm（按每条肌肉 mm 计：(27.8 − 1.5)/6.4 ≈ 4.1），
    换算为按总量 2.05 PD/mm。
  * 单外直肌后徙 21 例：术前 19.8 PD，9.0 mm，2.1 ± 0.2 PD/mm。
  * 摘要中的 3.4 PD/mm 是两组口径不一致的合并值，不作为目标。
- Park 2019 PLoS ONE（doi:10.1371/journal.pone.0220201），成人非散开不足型内斜视 38 例：
  双内直肌后徙，表 2 术前看远 35 ± 10 PD，按表 3 加权手术总量 10.9 mm（每眼 5.45 mm），
  术后 3 PD；2.91 PD/mm（按总量：(35 − 3)/10.9 ≈ 2.94，与报告一致）。
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import fast, pathology as pa, surgery as su
from .binocular import normal_patient
from .model import load_eye

PRIMARY = np.zeros((1, 2))


def primary_h(patient, fix="R"):
    p = fast.pack_patient(patient)
    return fast.deviations(*p, fix == "R", PRIMARY, np.zeros(6))[0, 0]


def interp_dose(pre, table):
    xs, ys = zip(*table)
    return float(np.interp(abs(pre), xs, ys))


@dataclass(frozen=True)
class Scenario:
    name: str
    pre: float             # 术前第一眼位偏斜（PD，内斜为正）
    plan: tuple            # ((眼, 肌肉, 术式), ...)，剂量统一为 dose
    dose: float            # 每条肌肉 mm
    fix: str               # 测量时的注视眼
    weight: float = 1.0    # 合并时的权重（例数）

    @property
    def total(self):
        return self.dose * len(self.plan)


LEE_BLR = Scenario("Lee2016 双外直肌后徙", -27.8, (("R", "LR", "recess"), ("L", "LR", "recess")),
                   interp_dose(27.8, [(25, 6.0), (30, 7.0)]), "R", 39)
LEE_ULR = Scenario("Lee2016 单外直肌后徙", -19.8, (("L", "LR", "recess"),), 9.0, "R", 21)  # 右眼注视、左眼手术
PARK_BMR = Scenario("Park2019 双内直肌后徙", 35.0, (("R", "MR", "recess"), ("L", "MR", "recess")),
                    10.9 / 2, "R", 38)

# 目标（按总量 PD/mm）与标准差（Park 未报告 SD，按 Lee 组的相对 SD 约 10% 取 0.3）
TARGETS = ((LEE_BLR, 2.05, 0.2), (LEE_ULR, 2.1, 0.2), (PARK_BMR, 2.91, 0.3))


def make_eye(s_tissue=1.0, e_max=60.0, strength=1.0, base=None):
    """全局校准参数（Robinson 肌肉模型）：眶组织刚度比例、神经支配上限 e_max（%）、全局肌力比例。"""
    base = load_eye(calibrated=False) if base is None else base
    return base.with_(kp_g=base.kp_g * s_tissue, k3_g=base.k3_g * s_tissue, e_max=e_max,
                      lam=base.lam * strength)


def preop_patient(eye, pre_pd):
    """张力性集合偏移使第一眼位偏斜等于 pre_pd。"""
    n = normal_patient(eye)
    deg = brentq(lambda d: primary_h(pa.tonic(n, d)) - pre_pd, -40.0, 40.0, xtol=1e-10)
    return pa.tonic(n, deg)


def dose_response(eye, sc):
    pr = preop_patient(eye, sc.pre)
    post = su.apply_plan(pr, [(s, m, op, sc.dose) for s, m, op in sc.plan])
    h_post = primary_h(post, sc.fix)
    correction = np.sign(sc.pre) * (sc.pre - h_post)   # 朝矫正方向为正；过矫时按越过 0 的量计入
    return correction / sc.total, h_post


def predict(eye):
    return np.array([dose_response(eye, sc)[0] for sc, _, _ in TARGETS])


def z_scores(eye):
    pred = predict(eye)
    return (pred - np.array([t for _, t, _ in TARGETS])) / np.array([sd for _, _, sd in TARGETS])


# ---------- 生理约束：Collins 1975 摘要 ----------
# “Levels of tension required to maintain fixation at each position of gaze vary from a minimum of
#  8-12 g approximately 15 degrees outside of muscle's field of action to a maximum of around 40 g at
#  extreme gaze within the muscle's field of action.”（J Physiol 245:351, doi:10.1113/jphysiol.1975.sp010850）
G_FORCE = 9.80665e-3  # 1 g 重力（N）
COLLINS_MIN = (10.0, 2.0)  # 目标 8–12 g → 10 ± 2 g


def muscle_tension_g(eye, h_anat_deg, v_deg=0.0):
    """正常眼注视 (h_anat, v) 时 6 条肌肉的张力（g）。"""
    from .model import muscle_forces_g, muscle_paths
    from .statics import inverse, listing_theta
    th = listing_theta(np.radians(h_anat_deg), np.radians(v_deg))
    act = inverse(eye, th)
    length, _ = muscle_paths(eye, th)
    return muscle_forces_g(eye, length, act)


def collins_min_tension(eye):
    """水平直肌在其作用方向之外 15° 时的张力（g）：外直肌在内转 15°、内直肌在外转 15°，取平均。"""
    return 0.5 * (muscle_tension_g(eye, 15.0)[0] + muscle_tension_g(eye, -15.0)[1])


# 正常水平转动范围：Lee 2019 Eye（doi:10.1038/s41433-019-0376-4），261 名正常人，
# 内转 44.9 ± 7.2°，外转 44.2 ± 6.8°（摘要中第二项误写为 adduction）。上转（27.9°）受眼睑影响，不用。
ROM_ADD = (44.9, 7.2)
ROM_ABD = (44.2, 6.8)


def reach_deg(eye, dh, dv=0.0, hi=80.0, n=30):
    """正常支配图下沿方向 (dh, dv) 的最大可达角度（°）：反问题有解的最大值（二分；用 numba 版反问题，
    与 statics.inverse 等价）。"""
    from .fast import inverse as finv, listing_theta as flt, pack_eye
    g, s = pack_eye(eye)
    lo = 0.0
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        _, ok = finv(g, s, flt(np.radians(mid * dh), np.radians(mid * dv)), np.zeros(6))
        if ok:
            lo = mid
        else:
            hi = mid
    return lo


# 术后转动（原文为分级计数，换算为占正常转动范围的比例，属于本模型的处理）
# - Clark & Demer 2008 Am J Ophthalmol 147:127（doi:10.1016/j.ajo.2008.07.029）：外直肌后徙 6–8 mm 后
#   “abduction remains clinically normal” → 8 mm 后外转比 0.95 ± 0.10；
# - Talebnejad 2020：外直肌后徙 10–12.5 mm、内直肌后徙至 8.5 mm，12 个月时约 10% 仍有 −2 至 −3 级受限
#   （−1 级 = 受限 < 2 mm，约为正常转动的 20%）→ 外直肌 12 mm、内直肌 8.5 mm 后转动比 0.85 ± 0.10。
DUCTION_TARGETS = (("LR", -1.0, 8.0, 0.95, 0.10), ("LR", -1.0, 12.0, 0.85, 0.10), ("MR", 1.0, 8.5, 0.85, 0.10))


def duction_ratios(eye):
    from . import surgery as su
    return np.array([reach_deg(su.recess(eye, m, mm), d) / reach_deg(eye, d) for m, d, mm, _, _ in DUCTION_TARGETS])


def residuals(params, base=None, ductions=True):
    """params = (眶组织刚度比例, e_max, 全局肌力比例)。"""
    s, em, st = params
    eye = make_eye(s, em, st, base)
    t, sd = COLLINS_MIN
    out = [z_scores(eye), [(collins_min_tension(eye) - t) / sd,
                           (reach_deg(eye, 1.0) - ROM_ADD[0]) / ROM_ADD[1],
                           (reach_deg(eye, -1.0) - ROM_ABD[0]) / ROM_ABD[1]]]
    if ductions:
        out.append((duction_ratios(eye) - np.array([d[3] for d in DUCTION_TARGETS]))
                   / np.array([d[4] for d in DUCTION_TARGETS]))
    return np.concatenate(out)


RESIDUAL_NAMES = ("Lee 双外直肌", "Lee 单外直肌", "Park 双内直肌", "Collins 最低张力", "内转范围", "外转范围",
                  "外直肌 8 mm 后外转", "外直肌 12 mm 后外转", "内直肌 8.5 mm 后内转")


# ---------- 无剂量斜肌术式的总张力保留比例（缩放主动 + 被动张力） ----------
# 下斜肌部分切除：Elhusseiny 2020 JAAPOS（doi:10.1016/j.jaapos.2020.04.014），94 例单侧下斜肌减弱，
#   85% 为单侧上斜肌麻痹；术前第一眼位上斜视 后徙组 8.4、切除组 13.9 PD（加权均值 12.1），
#   平均矫正 11.3 ± 6.8 PD，即矫正量 / 术前 = 11.3 / 12.145 ≈ 0.930；矫正量与术前强相关（切除组 R² = 0.87）。
#   模型病例：C4 网格（右上斜肌增益 × 右下斜肌继发挛缩），左眼注视、第一眼位垂直偏斜。
# 上斜肌断腱：Sun 2021 BMC Ophthalmol（doi:10.1186/s12886-021-01942-2），66 例（130 眼，几乎均为双眼）
#   上斜肌亢进伴 A 征，A 征（上、下方 25° 的水平偏斜差）23.15 ± 7.59 → 3.50 ± 2.90 PD。
#   模型病例：双眼上斜肌亢进（增益使 A 征 = 23.15），双眼断腱后 A 征目标 3.5。
IO_GRID = tuple((gs, c) for gs in (0.5, 0.3) for c in (1.5, 3.0, 4.5, 6.0, 7.5))   # (上斜肌增益, 下斜肌挛缩 mm)
IO_EFFECT_RATIO = 11.3 / ((30 * 8.4 + 64 * 13.9) / 94)
SUN_A_PRE, SUN_A_POST = 23.15, 3.50


def _io_cases(eye):
    n = normal_patient(eye)
    return [pa.io_contracture(pa.palsy(n, "R", "SO", gs), c, sides=("R",)) for gs, c in IO_GRID]


def io_myectomy_effects(eye, ratio, cases=None):
    from .binocular import Patient
    cases = _io_cases(eye) if cases is None else cases
    out = []
    for p in cases:
        v0 = fast.deviations9(p)[1, 4, 1]
        post = Patient(eye={"R": su.remove(p.eye["R"], "IO", ratio), "L": p.eye["L"]}, normal=p.normal)
        out.append((v0, v0 - fast.deviations9(post)[1, 4, 1]))
    return np.array(out)


def fit_io_ratio(eye):
    from scipy.optimize import minimize_scalar
    cases = _io_cases(eye)
    def loss(r):
        e = io_myectomy_effects(eye, r, cases)
        return np.sum((e[:, 1] - IO_EFFECT_RATIO * e[:, 0]) ** 2)
    return minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6}).x


def a_pattern(patient):
    d = fast.deviations9(patient)[0]
    return d[1, 0] - d[7, 0]          # 上方 − 下方（内斜为正）：A 征为正


def sun_case(eye):
    n = normal_patient(eye)
    g = brentq(lambda g: a_pattern(pa.overaction(n, "SO", g)) - SUN_A_PRE, 1.0, 60.0, xtol=1e-8)   # L1′ 需要的增益较大
    return pa.overaction(n, "SO", g), g


def fit_so_ratio(eye):
    from .binocular import Patient
    p, _ = sun_case(eye)
    def post_a(r):
        return a_pattern(Patient(eye={s: su.remove(p.eye[s], "SO", r) for s in "RL"}, normal=p.normal))
    return brentq(lambda r: post_a(r) - SUN_A_POST, 0.0, 1.0, xtol=1e-8)
