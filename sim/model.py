"""L1 主模型：单眼几何、肌力与力矩。

约定
- 每只眼都在自己的“解剖坐标系”里计算：原点 = 眼球中心，x 向前，y 向上，z 指向颞侧。
  右眼的解剖坐标系与世界坐标系（x 前、y 上、z 右）相同；左眼是它的 z 镜像。
- 眼位用转动向量 theta（轴 × 角，rad）表示，相对第一眼位。
  绕 +y = 内转，绕 +z = 上转，绕 +x = 外旋（在解剖坐标系中，两眼含义相同）。
- 肌肉顺序固定为 MUSCLES。
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

MUSCLES = ("LR", "MR", "SR", "IR", "SO", "IO")
PARAM_FILE = Path(__file__).parent / "params" / "standard_eye.yaml"


@dataclass(frozen=True)
class Eye:
    """一只眼的全部力学参数（解剖坐标系）。"""
    radius: float
    origin: np.ndarray      # (6, 3) 眶内固定
    pulley: np.ndarray      # (6, 3) 眶内固定
    insertion: np.ndarray   # (6, 3) 眼球上，已投影到球面
    f_max: np.ndarray       # (6,)
    l_opt: np.ndarray       # (6,)
    l_tendon: np.ndarray    # (6,)
    fl_min: float           # 主动力-长度曲线：归一化长度下限、上限（峰值在 1）
    fl_max: float
    pe_l0: float            # 被动力：零力长度、单位力长度（归一化）
    pe_l1: float
    pe_k: float             # 被动指数曲线形状系数
    k_lin: float            # 眶组织线性刚度
    k_cub: float            # 眶组织立方刚度
    act_gain: np.ndarray = None  # (6,) 神经支配增益（病理：神经麻痹 < 1，斜肌亢进 > 1）；None = 全为 1
    pulley_k: np.ndarray = None  # (6,) 主动滑轮：滑轮随眼位绕球心转动 k·theta（直肌 0.5，上斜肌 0，下斜肌 0.38；见 standard_eye.yaml）
    passive_scale: float = 1.0   # 肌肉被动力比例（解剖变异：肌肉刚度）
    remove_ratio_IO: float = 0.0  # 下斜肌部分切除后保留的总张力比例（校准值，随模型变体）
    remove_ratio_SO: float = 0.0  # 上斜肌断腱后保留的总张力比例
    act0: float = 4.0            # 第一眼位神经支配 h（%，Robinson 方程 41 的对称点）
    lam: np.ndarray = None       # (6,) 相对外直肌的肌肉强度（Robinson 表 II）
    rk: float = 1.8              # Robinson 双曲线渐近斜率（g/%）
    ra: float = 6.24             # 曲率参数
    re0: float = -6.4            # 被动曲线平移量（%）
    rw: float = 9.7              # 交互支配参数 w（%）
    e_max: float = 60.0          # 神经支配上限（%）
    kp_g: float = 0.48           # 眶组织线性刚度（g/°，作用在眼球半径处）
    k3_g: float = 1.56e-4        # 眶组织三次项（g/°^3）
    beta0: float = 7.5           # 被动中性点外偏（°）
    tonic_verg: float = 0.0      # 张力性集合偏移（rad，内转为正）：加到该眼的水平注视指令上（共同性斜视）

    def __post_init__(self):
        if self.act_gain is None:
            object.__setattr__(self, "act_gain", np.ones(6))
        if self.pulley_k is None:
            object.__setattr__(self, "pulley_k", np.zeros(6))
        if self.lam is None:
            object.__setattr__(self, "lam", np.ones(6))
        # 数组设为只读：Eye 之间可能共享数组，修改必须先 copy()（防止静默的原地修改）
        for name in ("origin", "pulley", "insertion", "f_max", "l_opt", "l_tendon", "act_gain", "pulley_k", "lam"):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.flags.writeable:
                arr = arr.copy()
                arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def with_(self, **kw):
        return replace(self, **kw)


VARIANTS = {"L1": "calibration", "L1prime": "calibration_L1prime"}


def load_eye(path=PARAM_FILE, pe_k=4.0, calibrated=True, pulleys=True, variant="L1"):
    """读取标准眼参数。
    pulleys=True：直肌滑轮改用 pulley_override 段（Clark 2000 MRI 实测）；False：Filip 原值。
    variant：'L1' 主模型（直肌与下斜肌滑轮可动）；'L1prime' 结构变体（被动滑轮，pulley_k = 0），只用于生成失配病例。
    calibrated=True：应用对应变体的校准段。"""
    p = yaml.safe_load(Path(path).read_text())
    r = p["globe"]["radius"]
    arr = lambda key: np.array([p["muscles"][m][key] for m in MUSCLES], float)  # noqa: E731
    ins = arr("insertion")
    ins = ins * (r / np.linalg.norm(ins, axis=1, keepdims=True))
    fl, pe, tis = p["active_force_length"], p["passive_force_length"], p["orbital_tissue"]
    kp = np.array([p["active_pulley"][m] for m in MUSCLES], float)
    eye = Eye(pulley_k=kp, radius=r, origin=arr("origin"), pulley=arr("pulley"), insertion=ins,
              f_max=arr("f_max"), l_opt=arr("l_opt"), l_tendon=arr("l_tendon"),
              fl_min=fl["min_norm_length"], fl_max=fl["max_norm_length"],
              pe_l0=1.0 + pe["strain_at_zero_force"], pe_l1=1.0 + pe["strain_at_one_norm_force"],
              pe_k=pe_k, k_lin=tis["k_lin"], k_cub=tis["k_cub"])
    if pulleys and "pulley_override" in p:
        po = p["pulley_override"]
        scale = r * 1e3 / (po["globe_diameter_mm"] / 2)
        pulley = eye.pulley.copy()
        for m in ("MR", "LR", "SR", "IR"):
            ant, lat, sup = po[m]
            pulley[MUSCLES.index(m)] = np.array([ant, sup, lat]) * 1e-3 * scale
        l0, _ = muscle_paths(eye, np.zeros(3))
        eye = eye.with_(pulley=pulley)
        l1, _ = muscle_paths(eye, np.zeros(3))
        eye = eye.with_(l_tendon=eye.l_tendon + (l1 - l0))   # 第一眼位肌-腱单元长度不变
    if variant == "L1prime":
        eye = eye.with_(pulley_k=np.zeros(6))
    # Robinson 型肌肉：长度变化以第一眼位路径长度 Lp 的百分比计。l_opt := Lp，l_tendon := 0，
    # 于是 (L - l_tendon) / l_opt = 1 + ΔL%/100；截除、挛缩（l_tendon 减小）即肌肉相对变长。
    rb = p["robinson"]
    l0, _ = muscle_paths(eye, np.zeros(3))
    eye = eye.with_(l_opt=l0, l_tendon=np.zeros(6), lam=np.array([rb["lambda"][m] for m in MUSCLES], float),
                    rk=rb["k_g_per_pct"], ra=rb["a_pct"], re0=rb["e0_pct"], act0=rb["h_pct"], rw=rb["w_pct"],
                    e_max=rb["e_max_pct"], kp_g=rb["kp_g_per_deg"], k3_g=rb["k3_g_per_deg3"], beta0=rb["beta0_deg"])
    key = VARIANTS[variant]
    if calibrated and key in p and "robinson" in p[key]:
        c = p[key]["robinson"]
        eye = eye.with_(kp_g=eye.kp_g * c.get("tissue_scale", 1.0), k3_g=eye.k3_g * c.get("tissue_scale", 1.0),
                        lam=eye.lam * c.get("strength_scale", 1.0), e_max=c.get("e_max_pct", eye.e_max),
                        remove_ratio_IO=c.get("remove_ratio_IO", 0.0), remove_ratio_SO=c.get("remove_ratio_SO", 0.0))
    return eye


# ---------- 肌力-长度曲线（端点与原模型相同的简化光滑曲线） ----------
def active_fl(eye, ln):
    """主动力-长度：fl_min 处为 0，1 处为峰值 1，fl_max 处回到 0；余弦段，一阶导连续。"""
    up = 0.5 * (1 - np.cos(np.pi * (ln - eye.fl_min) / (1 - eye.fl_min)))
    down = 0.5 * (1 + np.cos(np.pi * (ln - 1) / (eye.fl_max - 1)))
    out = np.where(ln < 1, up, down)
    return np.where((ln <= eye.fl_min) | (ln >= eye.fl_max), 0.0, out)


def passive_fl(eye, ln):
    """被动力-长度：pe_l0 处为 0，pe_l1 处为 1 的指数曲线（Thelen 2003 形式）。"""
    x = np.maximum(ln - eye.pe_l0, 0.0) / (eye.pe_l1 - eye.pe_l0)
    return (np.exp(eye.pe_k * x) - 1) / (np.exp(eye.pe_k) - 1)


# ---------- 几何 ----------
def rotmat(theta):
    """转动向量 -> 旋转矩阵（Rodrigues）。"""
    a = np.linalg.norm(theta)
    if a < 1e-12:
        k = np.array([[0, -theta[2], theta[1]], [theta[2], 0, -theta[0]], [-theta[1], theta[0], 0]])
        return np.eye(3) + k
    k = theta / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def muscle_paths(eye, theta):
    """各肌肉在眼位 theta 下的路径长度 (6,) 和单位力力矩向量 (6, 3)。

    滑轮到止点的一段若与眼球相交，则按无摩擦球面包绕：切线段 + 大圆弧，
    力作用在切点上、沿切线指向滑轮；否则为直线，力作用在止点。
    主动滑轮：滑轮点随眼位绕球心转动 pulley_k × theta（功能性实现：直肌作用轴随眼位转动约一半角度）。
    """
    r = eye.radius
    ins = eye.insertion @ rotmat(theta).T
    pu = eye.pulley.copy()
    for i in np.flatnonzero(eye.pulley_k):
        pu[i] = rotmat(eye.pulley_k[i] * theta) @ eye.pulley[i]
    d = ins - pu
    t = np.clip(-np.einsum("ij,ij->i", pu, d) / np.einsum("ij,ij->i", d, d), 0, 1)
    closest = pu + t[:, None] * d
    wrapped = np.linalg.norm(closest, axis=1) < r * (1 - 1e-9)

    p = np.linalg.norm(pu, axis=1)
    e1 = pu / p[:, None]
    n = np.cross(pu, ins)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    e2 = np.cross(n, e1)                       # 平面内垂直于 e1，指向止点一侧
    ca = r / p
    sa = np.sqrt(1 - ca * ca)
    tp = r * (ca[:, None] * e1 + sa[:, None] * e2)  # 靠近止点一侧的切点
    arc = r * np.arccos(np.clip(np.einsum("ij,ij->i", tp, ins) / (r * r), -1, 1))
    seg_wrap = p * sa + arc
    seg_line = np.linalg.norm(d, axis=1)

    app = np.where(wrapped[:, None], tp, ins)  # 力作用点
    u = pu - app
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    length = np.linalg.norm(pu - eye.origin, axis=1) + np.where(wrapped, seg_wrap, seg_line)
    return length, np.cross(app, u)


G2N = 9.80665e-3   # 1 g 重力（N）


def norm_length(eye, length):
    return (length - eye.l_tendon) / eye.l_opt


def rob_curve(eye, z):
    """Robinson 方程 39 的双曲线（g，λ = 1）：(k/2)·[z + sqrt(z² + a²)]，z = ΔL% + e。"""
    return 0.5 * eye.rk * (z + np.sqrt(z * z + eye.ra * eye.ra))


def muscle_forces_g(eye, length, e):
    """各肌张力（g）。F = λ·[s_p·F_passive + g·(F_total − F_passive)]（Robinson 方程 57）。神经麻痹、上斜肌亢进只改 act_gain（主动张力）；
    挛缩类病理与截除改 l_tendon（参照长度）；无剂量斜肌术式改 λ（总张力）。"""
    x = (norm_length(eye, length) - 1.0) * 100.0
    ft = rob_curve(eye, x + e)
    fp = rob_curve(eye, x + eye.re0)
    return eye.lam * (eye.passive_scale * fp + eye.act_gain * (ft - fp))


def tissue_torque(eye, theta):
    """眶组织（Robinson 方程 44–45）：沿转动轴反向，大小 kp·β + k3·β³（β 为转角，°），作用在眼球半径处；
    另加恒定外转力矩 kp·β0（被动中性点外偏）。解剖坐标中 +y = 内转，故外转力矩为 −y。"""
    a = np.linalg.norm(theta)
    b = np.degrees(a)
    mag = (eye.kp_g * b + eye.k3_g * b ** 3) * G2N * eye.radius
    out = -mag * theta / a if a > 1e-15 else np.zeros(3)
    out = np.array(out, dtype=float)
    out[1] -= eye.kp_g * eye.beta0 * G2N * eye.radius
    return out


def torque(eye, theta, act):
    """总力矩（N·m）。act 为 6 条肌肉的神经支配 e（%）。"""
    length, arm = muscle_paths(eye, theta)
    force = muscle_forces_g(eye, length, np.asarray(act, float)) * G2N
    return force @ arm + tissue_torque(eye, theta)
