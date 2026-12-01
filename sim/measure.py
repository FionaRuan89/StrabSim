"""临床测量的仿真：九方位偏斜（加噪声）与眼球运动评分。

眼球运动评分（单眼，−4 到 +4）
- 每条肌肉在其诊断眼位方向测一次：LR 外转、MR 内转、SR 外上、IR 外下、IO 内上、SO 内下。
- 单眼尽最大努力向该方向转动（正常支配图在饱和区，即该方向上的最大用力），
  记实际转到的幅度 r_act（沿该方向的投影）与同一解剖的正常眼幅度 r_norm 之比。
- 评分 = clip(round(4 × (r_act / r_norm − 1)), −4, 4)（求解失败时记缺失 None）：每少 25% 记 −1（−4 = 不能离开第一眼位），
  每多 25% 记 +1。该映射不含可调参数，属于模型约定。

测量噪声：高斯，σ = 95% 一致性界半宽 / 1.96，按斜视角分层（PEDIG 2009，看远单次 PACT）：
|偏斜| ≤ 20 PD 时 σ = 4.1/1.96 ≈ 2.1 PD，> 20 PD 时 σ = 7.3/1.96 ≈ 3.7 PD；垂直偏斜沿用同一取值（模型假设）。
"""
import numpy as np

from .binocular import saturated_act
from .statics import NoConvergence, forward, gaze_of

DUCTION_DIRS = {  # 解剖坐标 Fick 方向（h_anat 内转为正，v 上转为正）
    "LR": (-1.0, 0.0), "MR": (1.0, 0.0),
    "SR": (-1.0, 1.0), "IR": (-1.0, -1.0),
    "IO": (1.0, 1.0), "SO": (1.0, -1.0),
}
MAX_EFFORT_DEG = 80.0   # 远超正常转动范围的指令幅度，确保处于饱和区
SIGMA_SMALL, SIGMA_LARGE, SIGMA_CUT = 4.1 / 1.96, 7.3 / 1.96, 20.0


def duction_reach(eye_actual, eye_normal, muscle):
    """单眼沿 muscle 诊断方向的最大转动幅度（度，沿该方向的投影）。"""
    dh, dv = DUCTION_DIRS[muscle]
    u = np.array([dh, dv]) / np.hypot(dh, dv)
    a = np.radians(MAX_EFFORT_DEG)
    try:
        act = saturated_act(eye_normal, a * u[0], a * u[1])
        theta, _ = forward(eye_actual, act)
    except NoConvergence:
        return np.nan
    h, v, _ = gaze_of(theta)
    return float(np.degrees(np.array([h, v]) @ u))


def duction_reach_fast(eye_actual, eye_normal, muscle):
    """duction_reach 的 numba 版（结果一致，由 tests/test_measure.py 保证）。"""
    from . import fast
    dh, dv = DUCTION_DIRS[muscle]
    u = np.array([dh, dv]) / np.hypot(dh, dv)
    a = np.radians(MAX_EFFORT_DEG)
    ga, sa = fast.pack_eye(eye_actual)
    gn, sn = fast.pack_eye(eye_normal)
    act, ok = fast.saturated_act_ok(gn, sn, a * u[0], a * u[1], np.zeros(6))
    if not ok:   # 正常眼反问题无解（只在 eye_normal 本身病变时出现；参考版此处抛 NoConvergence）
        return np.nan
    theta, ok = fast.forward(ga, sa, act, np.zeros(3))
    if not ok:
        return np.nan
    h, v, _ = gaze_of(theta)
    return float(np.degrees(np.array([h, v]) @ u))


def normal_reaches(patient, use_fast=True):
    """正常眼各方向最大幅度（只依赖 patient.normal，拟合中可缓存复用）。"""
    reach = duction_reach_fast if use_fast else duction_reach
    return {s: {m: reach(patient.normal[s], patient.normal[s], m) for m in DUCTION_DIRS} for s in ("R", "L")}


def motility_scores(patient, use_fast=True, norm_reach=None):
    """{'R': {肌肉: 评分}, 'L': {...}}。norm_reach 为 normal_reaches() 的缓存结果（可选）。"""
    reach = duction_reach_fast if use_fast else duction_reach
    nr = normal_reaches(patient, use_fast) if norm_reach is None else norm_reach
    out = {}
    for side in ("R", "L"):
        e, n = patient.eye[side], patient.normal[side]
        out[side] = {}
        for m in DUCTION_DIRS:
            ratio = reach(e, n, m) / nr[side][m]
            out[side][m] = None if not np.isfinite(ratio) else int(np.clip(np.round(4 * (ratio - 1)), -4, 4))
    return out


def noise_sigma(true_pd):
    """分层 σ。先按 0.1 PD 取整再与 20 PD 比较，避免恰在阈值上的值因浮点舍入落入不同档。"""
    return np.where(np.round(np.abs(true_pd), 1) <= SIGMA_CUT, SIGMA_SMALL, SIGMA_LARGE)


def noisy(true_pd, rng):
    """对偏斜（PD）加分层高斯噪声；NaN（不可测）保持 NaN。"""
    true_pd = np.asarray(true_pd, float)
    return true_pd + rng.normal(size=true_pd.shape) * noise_sigma(np.nan_to_num(true_pd))
