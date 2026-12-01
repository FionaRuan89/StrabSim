"""虚拟病例基准集：4 类病理 × 3 档严重程度 × 10 组解剖 = 120 例。

解剖：第 0 组为标准解剖（模型标准眼）；第 1–9 组为拉丁超立方样本（固定种子），变量与分布：
- 眼轴长 L：Bikbov 2019 PLoS ONE 成人分布 N(23.30, 1.10) mm 的分层分位数；
  按设计包含高度近视变体：9 个样本中眼轴最长者改为 28.0 mm。
- 肌肉被动刚度比例：0.7–1.4 对数均匀（模型假设，无文献范围）。
- 直肌滑轮前后偏移：−2 至 +2 mm 均匀（Clark 2000 前后分辨率 ±2 mm）。
两眼解剖相同。“标准解剖 × 各类各档”的 12 例为代表病例。

病理与严重程度（目标偏斜由病理参数反解得到；方向约定：偶数解剖号取外斜 / V 征，奇数取内斜 / A 征）
- C1 共同性斜视：张力性集合偏移 1 个参数；第一眼位 |H| = 20 / 35 / 50 PD；右眼注视。
- C2 斜肌功能异常的 A/V 征：V 征 = 双眼下斜肌挛缩 c mm + 外斜 20 PD；A 征 = 双眼上斜肌亢进（增益）+ 内斜 20 PD；
  征的幅度（上、下方 25° 的水平偏斜差）15 / 20 / 25 PD；2 个参数；右眼注视。
- C3 部分性外展神经麻痹（右眼）：外直肌增益 0.6 / 0.4 / 0.2，同侧内直肌继发挛缩 c mm 反解使
  第一眼位内斜 = 15 / 25 / 35 PD；左眼（健眼）注视。
- C4 滑车神经麻痹（右眼）：上斜肌增益 0.7 / 0.5 / 0.3，同侧下斜肌继发挛缩 c mm 反解使
  第一眼位右眼上斜视 = 4 / 7 / 10 PD；左眼注视。
测量：习惯注视眼注视时九方位 (H, V) 加分层高斯噪声（sim/measure.py），以及双眼眼球运动评分。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, qmc

from . import anatomy as an
from . import fast, pathology as pa
from .binocular import GAZE9, Patient, normal_patient
from .measure import motility_scores, noisy
from .model import load_eye

SEED = 20261126
CLASSES = ("C1", "C2", "C3", "C4")
SEVERITIES = ("mild", "moderate", "severe")
N_ANAT = 10
C1_H = (20.0, 35.0, 50.0)
C2_PATTERN, C2_H = (15.0, 20.0, 25.0), 20.0
C3_GAIN, C3_ET = (0.6, 0.4, 0.2), (15.0, 25.0, 35.0)
C4_GAIN, C4_RH = (0.7, 0.5, 0.3), (4.0, 7.0, 10.0)
HIGH_MYOPIA_MM = 28.0
GAZE_INDEX = {"up": 1, "primary": 4, "down": 7}


def anatomy_set(seed=SEED):
    u = qmc.LatinHypercube(d=3, seed=seed).random(N_ANAT - 1)
    axial = norm.ppf(u[:, 0], loc=23.30, scale=1.10)
    axial[np.argmax(axial)] = HIGH_MYOPIA_MM
    passive = np.exp(np.log(0.7) + u[:, 1] * (np.log(1.4) - np.log(0.7)))
    ap = -2.0 + 4.0 * u[:, 2]
    return [an.STANDARD] + [an.Anatomy(float(a), float(p), float(d)) for a, p, d in zip(axial, passive, ap)]


def _dev(patient, fix, gazes=None):
    p = fast.pack_patient(patient)
    gz = np.array(GAZE9 if gazes is None else gazes, float)
    return fast.deviations(*p, fix == "R", gz, np.zeros(6))


def _primary(patient, fix, comp):
    return _dev(patient, fix, [(0.0, 0.0)])[0, comp]


def _pattern(patient, fix="R"):
    d = _dev(patient, fix, [GAZE9[1], GAZE9[7]])
    return d[0, 0] - d[1, 0]        # 上方 − 下方（内斜为正）：A 征 > 0，V 征 < 0


@dataclass
class Case:
    case_id: str
    cls: str
    severity: str
    anatomy_index: int
    anatomy: dict
    pathology: dict
    fixing_eye: str
    patient: Patient = field(repr=False)


def _tonic_for(patient, fix, target_h):
    return brentq(lambda d: _primary(pa.tonic(patient, d), fix, 0) - target_h, -40.0, 40.0, xtol=1e-9)


def build_case(cls, sev_idx, anat_idx, anat, base_eye=None):
    eye = an.apply(load_eye() if base_eye is None else base_eye, anat)
    n = normal_patient(eye)
    even = anat_idx % 2 == 0
    sev = SEVERITIES[sev_idx]
    if cls == "C1":
        target = -C1_H[sev_idx] if even else C1_H[sev_idx]
        deg = _tonic_for(n, "R", target)
        patient, path, fix = pa.tonic(n, deg), {"type": "XT" if even else "ET", "tonic_deg": deg}, "R"
    elif cls == "C2":
        if even:   # V 征：双眼下斜肌挛缩 c mm + 外斜 20 PD
            def with_par(c):
                p = pa.io_contracture(n, c)
                return pa.tonic(p, _tonic_for(p, "R", -C2_H))
            c = brentq(lambda c: _pattern(with_par(c)) + C2_PATTERN[sev_idx], 0.0, 20.0, xtol=1e-8)
            patient = with_par(c)
            path = {"type": "V", "oblique": "IO", "IO_contracture_mm": c,
                    "tonic_deg": float(np.degrees(patient.eye["R"].tonic_verg * 2))}
        else:      # A 征：双眼上斜肌亢进（增益）+ 内斜 20 PD
            def with_par(g):
                p = pa.overaction(n, "SO", g)
                return pa.tonic(p, _tonic_for(p, "R", C2_H))
            g = brentq(lambda g: _pattern(with_par(g)) - C2_PATTERN[sev_idx], 1.0, 60.0, xtol=1e-8)   # L1′ 需要更大增益
            patient = with_par(g)
            path = {"type": "A", "oblique": "SO", "SO_gain": g,
                    "tonic_deg": float(np.degrees(patient.eye["R"].tonic_verg * 2))}
        fix = "R"
    elif cls == "C3":
        g = C3_GAIN[sev_idx]
        p = pa.palsy(n, "R", "LR", g)
        c = brentq(lambda c: _primary(pa.contracture(p, "R", "MR", c), "L", 0) - C3_ET[sev_idx], 0.0, 20.0, xtol=1e-9)
        patient, path, fix = pa.contracture(p, "R", "MR", c), {"LR_gain": g, "MR_contracture_mm": c}, "L"
    elif cls == "C4":
        gs = C4_GAIN[sev_idx]
        p = pa.palsy(n, "R", "SO", gs)
        c = brentq(lambda c: _primary(pa.io_contracture(p, c, sides=("R",)), "L", 1) - C4_RH[sev_idx],
                   0.0, 25.0, xtol=1e-9)
        patient, path, fix = pa.io_contracture(p, c, sides=("R",)), {"SO_gain": gs, "IO_contracture_mm": c}, "L"
    else:
        raise ValueError(cls)
    cid = f"{cls}-{sev}-A{anat_idx}"
    return Case(cid, cls, sev, anat_idx, anat.as_dict(), path, fix, patient)


def measure_case(case, seed):
    """真实九方位偏斜（双眼分别注视）、习惯注视眼的加噪测量、眼球运动评分。"""
    true_all = fast.deviations9(case.patient)                      # (2, 9, 3)
    fi = 0 if case.fixing_eye == "R" else 1
    rng = np.random.default_rng(seed)
    meas_hv = noisy(true_all[fi, :, :2], rng)
    return {"true_dev": true_all, "measured_hv": meas_hv, "motility": motility_scores(case.patient)}


def case_record(case, seed):
    m = measure_case(case, seed)
    nan2none = lambda a: [[None if np.isnan(x) else round(float(x), 4) for x in row] for row in a]  # noqa: E731
    return {
        "case_id": case.case_id, "class": case.cls, "severity": case.severity,
        "anatomy_index": case.anatomy_index, "representative": case.anatomy_index == 0,
        "anatomy": case.anatomy,
        "pathology": {k: (round(float(v), 10) if isinstance(v, float) else v) for k, v in case.pathology.items()},
        "fixing_eye": case.fixing_eye,
        "affected_eye": "R" if case.cls in ("C3", "C4") else None,   # 单侧病变的患眼（C1/C2 为双眼）
        "gazes_deg": [[round(float(np.degrees(h)), 6), round(float(np.degrees(v)), 6)] for h, v in GAZE9],
        "noise_seed": seed,
        # 算法只能看 measured；true 只用于最终验证与报告
        "measured": {"hv_pd": nan2none(m["measured_hv"]), "motility": m["motility"]},
        "true": {"dev_fix_R": nan2none(m["true_dev"][0]), "dev_fix_L": nan2none(m["true_dev"][1])},
    }


# 算法（拟合、剂量表基线）可见字段的白名单。
# 病例文件中真值与可见字段并列存放：pathology、true、noise_seed、anatomy 中的 passive_scale / pulley_ap_mm 是隐藏的；
# severity、anatomy_index、representative 能直接推出真值（例如 C3 的档位唯一决定外直肌增益），也是隐藏的。
# case_id 同样含档位与解剖号，只允许用作索引与随机种子（sim.fit.case_seed），算法不得解析它。
# axial_mm 以全精度给出，用公开种子重算 anatomy_set() 即可由它查出解剖号、被动刚度与滑轮偏移：
# 算法不得调用 anatomy_set()，也不得用 axial_mm 查表。axial_mm 不取整，因为取整会改变已有拟合结果。
VISIBLE_FIELDS = ("case_id", "class", "fixing_eye", "affected_eye", "gazes_deg", "measured")
VISIBLE_ANATOMY = ("axial_mm",)   # 临床可测（生物测量）


def visible(record):
    """病例记录中算法可见的部分（深拷贝）。下游代码应只把 visible(rec) 交给算法。"""
    import copy
    out = {k: copy.deepcopy(record[k]) for k in VISIBLE_FIELDS if k in record}
    anat = record.get("anatomy") or {}
    out["anatomy"] = {k: anat[k] for k in VISIBLE_ANATOMY if k in anat}
    return out


def generate(out_dir, seed=SEED, variant="L1", representative_only=False):
    """variant='L1prime' 时用结构变体生成病例（模型失配实验，只需 12 个代表病例）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anats = anatomy_set(seed)
    if representative_only:
        anats = anats[:1]
    base = load_eye(variant=variant)
    index = []
    for ci, cls in enumerate(CLASSES):
        for si in range(3):
            for ai, anat in enumerate(anats):
                case = build_case(cls, si, ai, anat, base)
                # 噪声种子按 (类别, 档位, 解剖号) 确定：L1′ 病例与对应的 L1 病例共用种子（同一组标准正态抽样），
                # 使失配实验中两者的差别只来自模型结构
                k = (ci * 3 + si) * N_ANAT + ai
                rec = case_record(case, seed + 1000 + k)
                rec["generator"] = variant
                (out_dir / f"{case.case_id}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                index.append(rec)
    return index
