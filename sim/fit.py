"""病理参数拟合：多起点 CMA-ES，只使用测量值与病理类别。

可见信息（与临床一致）：习惯注视眼（fixing_eye）及其九方位 (H, V) 测量值、双眼眼球运动评分、
病理类别与患眼侧别（affected_eye，C3/C4）、眼轴长（术前生物测量）。肌肉被动刚度与滑轮位置未知，按标准值处理。
目标函数（最小化）：
  Σ_g,c ((sim − meas) / σ_case)²  +  Σ_眼,肌 (score_sim − score_meas)²
σ_case 为整个病例共用的一个噪声标准差：按测量值绝对值的中位数取分层值（sim/measure.py）。
同一病例内权重相同，避免按单点测量值分层造成的方向性偏差（若按单点分层，
测量值越过 20 PD 的点被降权，使 C1 轻度病例系统性偏向较小的偏斜）。评分项按每级 1 个标准差计，缺失评分不计。
不可达（NaN）的仿真注视位记大惩罚。
参数化（box 约束，CMA-ES 在 [0, 1] 归一化空间搜索）：
  C1：张力性集合偏移（°）
  C2：双眼下斜肌挛缩（mm）、双眼上斜肌增益、集合偏移
  C3：患眼外直肌增益、患眼内直肌挛缩（mm）
  C4：患眼上斜肌增益、患眼下斜肌挛缩（mm）
"""
from dataclasses import dataclass

import numpy as np

from . import anatomy as an
from . import fast, pathology as pa
from .binocular import GAZE9, normal_patient
from .measure import motility_scores, noise_sigma, normal_reaches
from .model import load_eye

PARAMS = {
    "C1": (("tonic_deg", -40.0, 40.0),),
    "C2": (("IO_contracture_mm", 0.0, 20.0), ("SO_gain", 0.5, 12.0), ("tonic_deg", -40.0, 40.0)),
    "C3": (("LR_gain", 0.0, 1.0), ("MR_contracture_mm", 0.0, 15.0)),
    "C4": (("SO_gain", 0.0, 1.0), ("IO_contracture_mm", 0.0, 25.0)),
}
NAN_PENALTY = 1e4
AXIAL_RANGE_MM = (18.0, 34.0)   # 输入校验：超出即视为单位或录入错误（基准集为 21.05–28.0 mm）


def make_patient(cls, x, eye, side="R"):
    """参数向量 x（原始单位）-> 病人模型。side：C3/C4 的患眼。"""
    n = normal_patient(eye)
    if cls == "C1":
        return pa.tonic(n, x[0])
    if cls == "C2":
        p = pa.overaction(pa.io_contracture(n, x[0]), "SO", x[1])
        return pa.tonic(p, x[2])
    if cls == "C3":
        return pa.contracture(pa.palsy(n, side, "LR", x[0]), side, "MR", x[1])
    if cls == "C4":
        return pa.io_contracture(pa.palsy(n, side, "SO", x[0]), x[1], sides=(side,))
    raise ValueError(cls)


def fitting_eye(record, base=None):
    """拟合用的眼：标准眼 + 已知的眼轴长（被动刚度、滑轮位置取标准值）。
    记录中没有眼轴长时按标准眼（24 mm）处理（真实病历可能缺失；调用方应在结果中注明）。"""
    base = load_eye() if base is None else base
    axial = (record.get("anatomy") or {}).get("axial_mm")
    if axial is None:          # 缺失只认 None；表格读入的 NaN 须由调用方先转为 None，否则按录入错误报错
        return base
    if not isinstance(axial, (int, float, np.floating, np.integer)):
        raise ValueError(f"眼轴长应为数值（mm），得到 {axial!r}")
    if not (np.isfinite(axial) and AXIAL_RANGE_MM[0] <= axial <= AXIAL_RANGE_MM[1]):
        raise ValueError(f"眼轴长 {axial!r} mm 不在 {AXIAL_RANGE_MM} 内（单位应为 mm）")
    return an.apply(base, an.Anatomy(axial_mm=axial))


def affected_side(record):
    """单侧病变（C3/C4）的患眼；缺失时报错，不再默认右眼。"""
    if record["class"] in ("C3", "C4"):
        side = record.get("affected_eye")
        if side not in ("R", "L"):
            raise ValueError(f"{record.get('case_id')}：C3/C4 病例必须给出 affected_eye（'R' 或 'L'）")
        return side
    return "R"


@dataclass
class Objective:
    cls: str
    eye: object
    fix: str
    meas_hv: np.ndarray       # (9, 2)，可含 NaN（未测）
    meas_mot: dict
    use_motility: bool = True
    side: str = "R"
    n_eval: int = 0

    def __post_init__(self):
        if self.fix not in ("R", "L"):
            raise ValueError(f"fixing_eye 必须为 'R' 或 'L'，得到 {self.fix!r}")
        if np.all(np.isnan(self.meas_hv)):
            raise ValueError("九方位偏斜测量全部缺失，无法拟合")
        self.sigma = float(noise_sigma(np.nanmedian(np.abs(self.meas_hv))))
        self.gz = np.array(GAZE9, float)
        self.lo = np.array([b[1] for b in PARAMS[self.cls]])
        self.hi = np.array([b[2] for b in PARAMS[self.cls]])
        self.norm_reach = normal_reaches(normal_patient(self.eye))   # 正常眼幅度在拟合中不变

    def to_raw(self, u):
        return self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo)

    def __call__(self, u):
        self.n_eval += 1
        x = self.to_raw(np.asarray(u, float))
        p = make_patient(self.cls, x, self.eye, self.side)
        sim = fast.deviations(*fast.pack_patient(p), self.fix == "R", self.gz, np.zeros(6))[:, :2]
        ok = ~np.isnan(self.meas_hv)
        r = (sim - self.meas_hv)[ok] / self.sigma
        cost = float(np.sum(np.where(np.isnan(r), 0.0, r) ** 2) + NAN_PENALTY * np.isnan(r).sum())
        if self.use_motility:
            s = motility_scores(p, norm_reach=self.norm_reach)
            cost += sum((s[e][m] - (self.meas_mot.get(e) or {})[m]) ** 2 for e in s for m in s[e]
                        if s[e][m] is not None and (self.meas_mot.get(e) or {}).get(m) is not None)
        # 越界惩罚（CMA-ES 在 [0, 1] 外的采样被截断，加二次惩罚以引导回可行域）
        u = np.asarray(u, float)
        return cost + 1e3 * float(np.sum(np.clip(u - 1, 0, None) ** 2 + np.clip(-u, 0, None) ** 2))


def case_seed(case_id, base=777):
    """拟合种子：由病例编号确定（真实病例没有噪声种子字段）。"""
    import zlib
    return base + zlib.crc32(case_id.encode())


def fit_case(record, n_starts=5, max_evals=5000, seed=None, base=None, use_motility=True):
    """多起点 CMA-ES。返回 {'best': 原始单位参数, 'starts': [...], 'n_eval': 总仿真次数}。"""
    import cma
    cls = record["class"]
    obj = Objective(cls, fitting_eye(record, base), record["fixing_eye"],
                    np.array(record["measured"]["hv_pd"], dtype=float), record["measured"].get("motility") or {},
                    use_motility, side=affected_side(record))
    rng = np.random.default_rng(case_seed(record["case_id"]) if seed is None else seed)
    dim = len(PARAMS[cls])
    starts = []
    for k in range(n_starts):
        x0 = rng.uniform(0.1, 0.9, dim)
        opts = {"seed": int(rng.integers(1, 2**31 - 1)), "maxfevals": max_evals, "verbose": -9,
                "tolfun": 1e-6, "tolx": 1e-6, "bounds": [0.0, 1.0]}
        if dim == 1:   # pycma 不支持 1 维：补一个哑变量
            f1 = lambda u: obj([u[0]])  # noqa: E731
            es = cma.CMAEvolutionStrategy([x0[0], 0.5], 0.25, opts)
            es.optimize(f1)
            xb = np.array([es.result.xbest[0]])
        else:
            es = cma.CMAEvolutionStrategy(list(x0), 0.25, opts)
            es.optimize(obj)
            xb = np.array(es.result.xbest)
        starts.append({"x": obj.to_raw(xb).tolist(), "cost": float(es.result.fbest),
                       "evals": int(es.result.evaluations)})
    best = min(starts, key=lambda s: s["cost"])
    return {"names": [b[0] for b in PARAMS[cls]], "best": best["x"], "best_cost": best["cost"],
            "starts": starts, "n_eval": obj.n_eval,
            "axial_assumed_standard": (record.get("anatomy") or {}).get("axial_mm") is None}
