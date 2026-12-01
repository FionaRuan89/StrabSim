"""双眼与 Hering 定律：给定病人（左右眼参数），计算左、右眼分别注视时 9 个注视位的偏斜。

Hering 定律的实现（Robinson / SEE++ 思路）
- 大脑发出共同的注视指令 g' = (h', v')（世界坐标 Fick 角）。
- 每只眼把 g' 转成“正常状态下的神经支配”：对该眼的正常参数（未病变、未手术）解反问题，
  目标为 Listing 眼位。这一映射称为正常支配图 N。
- 注视眼：反求 g'，使注视眼的实际眼位恰好对准目标；另一眼执行同一个 g'。
- 注视眼正常时 g' 等于目标；注视眼有病变时 g' 偏离目标，另一眼随之偏离，
  从而产生第二斜视角。

坐标与符号
- 世界坐标：x 前，y 上，z 右。h > 0 = 向右，v > 0 = 向上（Fick 角，rad）。
- 右眼解剖坐标 = 世界坐标；左眼解剖坐标为世界坐标的 z 镜像。
  解剖坐标中 h_anat > 0 = 内转：右眼 h_anat = -h，左眼 h_anat = +h。
- 输出偏斜（三棱镜度 Δ = 100 tan 角；旋转为度）：
  H > 0 = 内斜（非注视眼偏向鼻侧），H < 0 = 外斜；
  V > 0 = 右眼高于左眼（右眼上斜视）；
  T > 0 = 非注视眼相对注视眼外旋。
"""
from dataclasses import dataclass

import numpy as np

from .model import rotmat
from .statics import NoConvergence, forward, inverse, listing_theta

EYES = ("R", "L")
D25 = np.radians(25.0)
# 9 个注视位（世界坐标，h 向右为正，v 向上为正），顺序：上排右→左、中排、下排
GAZE9 = tuple((h, v) for v in (D25, 0.0, -D25) for h in (D25, 0.0, -D25))
GAZE9_NAMES = ("右上", "正上", "左上", "右", "正前", "左", "右下", "正下", "左下")


@dataclass(frozen=True)
class Patient:
    """病人模型。eye：实际参数（含病变、手术）；normal：同一解剖的正常参数（决定正常支配图）。"""
    eye: dict      # {"R": Eye, "L": Eye}
    normal: dict   # {"R": Eye, "L": Eye}


def mirror_theta(theta):
    """左眼：解剖坐标转动向量 <-> 世界坐标转动向量（z 镜像下转动向量是赝矢量）。"""
    return np.array([-theta[0], -theta[1], theta[2]])


def to_world(side, theta_anat):
    return theta_anat if side == "R" else mirror_theta(theta_anat)


def world_fick(theta_world):
    """世界坐标转动向量 -> Fick 角 (h, v, t)：h 向右为正，v 向上为正，t 为绕视线转动（顶端向右为正）。"""
    rm = rotmat(theta_world)
    d = rm[:, 0]
    h = np.arctan2(d[2], d[0])
    v = np.arcsin(np.clip(d[1], -1.0, 1.0))
    ry = np.array([[np.cos(h), 0, -np.sin(h)], [0, 1, 0], [np.sin(h), 0, np.cos(h)]])  # 绕 -y 转 h：x -> 右
    rz = np.array([[np.cos(v), -np.sin(v), 0], [np.sin(v), np.cos(v), 0], [0, 0, 1]])
    rx = (ry @ rz).T @ rm
    return h, v, np.arctan2(rx[2, 1], rx[1, 1])


SAT_BISECT = 40  # 饱和二分次数


def saturated_act(eye_normal, h_anat, v):
    """正常支配图（含饱和）：解剖坐标 Fick 指令 (h_anat, v) -> 神经支配。
    指令超出正常转动范围时，沿同一方向取可达的最大比例 s（二分），即该方向上的最大用力。"""
    try:
        return inverse(eye_normal, listing_theta(h_anat, v))
    except NoConvergence:
        pass
    lo, hi = 0.0, 1.0
    act = inverse(eye_normal, np.zeros(3))
    for _ in range(SAT_BISECT):
        mid = 0.5 * (lo + hi)
        try:
            act = inverse(eye_normal, listing_theta(mid * h_anat, mid * v))
            lo = mid
        except NoConvergence:
            hi = mid
    return act


def normal_act(patient, side, cmd):
    """指令 cmd = (h', v')（世界坐标）-> 该眼的神经支配。
    该眼的张力性集合偏移（病理参数，存于实际参数 patient.eye）加在解剖坐标的水平指令上。"""
    h, v = cmd
    h_anat = (-h if side == "R" else h) + patient.eye[side].tonic_verg
    return saturated_act(patient.normal[side], h_anat, v)


def eye_response(patient, side, cmd, theta0=None):
    """该眼执行指令 cmd 后的实际眼位（解剖坐标转动向量）。"""
    act = normal_act(patient, side, cmd)
    theta, _ = forward(patient.eye[side], act, theta0=theta0)
    return theta


# 外层求解的初值序列（按序尝试，前一个失败才用下一个）：
# 扣除自身集合偏移的指令 c0，再依次取 c0 的倍数与水平、垂直各 ±0.1 rad 的偏移
START_SCALES = (1.0, 1.3, 1.7, 2.2)
# 指令幅值上限（每个分量，rad）：远超正常转动范围（约 45°），但阻止外层牛顿法跑到 Listing 眼位的
# 2π 周期像上（饱和区 Jacobian 近 0 时步长可达 1e3–1e6 rad，非注视眼结果失真）
CMD_MAX = np.radians(80.0)
START_OFFSETS = ((0.1, 0.0), (-0.1, 0.0), (0.0, 0.1), (0.0, -0.1))
# 所需指令靠近饱和边界且两个分量比例与 c0 不同时（例如外展神经麻痹眼注视），
# 上面的初值找不到解，产生假 NaN。补充：单分量放大的初值，最后在指令空间做 5×5 粗网格兜底。
START_COMP_SCALES = (0.6, 1.4, 1.8, 2.2)
START_GRID = tuple((np.radians(a), np.radians(b)) for a in (-60, -30, 0, 30, 60) for b in (-60, -30, 0, 30, 60))


def command_starts(c0):
    out = [c0 * k for k in START_SCALES]
    out += [c0 + np.array(o) for o in START_OFFSETS]
    for k in START_COMP_SCALES:
        out += [np.array([c0[0] * k, c0[1]]), np.array([c0[0], c0[1] * k])]
    out += [np.array(g) for g in START_GRID]
    return [np.clip(c, -CMD_MAX, CMD_MAX) for c in out]


def _newton_command(patient, fix, target, cmd, tol=1e-10, max_iter=30, h_fd=1e-6):
    def resid(c, th0):
        th = eye_response(patient, fix, c, theta0=th0)
        h, v, _ = world_fick(to_world(fix, th))
        return np.array([h - target[0], v - target[1]]), th

    r, theta = resid(cmd, None)
    for _ in range(max_iter):
        if np.abs(r).max() < tol:
            return cmd, theta
        jac = np.empty((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = h_fd
            jac[:, k] = (resid(cmd + e, theta)[0] - r) / h_fd
        try:
            step = np.linalg.solve(jac, -r)
        except np.linalg.LinAlgError:
            raise NoConvergence("注视指令求解失败：Jacobian 退化（注视眼到转动极限）") from None
        lam = 1.0
        while True:
            cand = cmd + lam * step
            r_new = None
            if np.abs(cand).max() <= CMD_MAX:           # 越界的候选点直接拒绝（继续缩步）
                try:
                    r_new, th_new = resid(cand, theta)
                except NoConvergence:
                    r_new = None
            if r_new is not None and np.abs(r_new).max() < np.abs(r).max():
                break
            lam *= 0.5
            if lam < 1e-4:
                raise NoConvergence("注视指令求解失败：注视眼无法对准目标")
        cmd, r, theta = cmd + lam * step, r_new, th_new
    if np.abs(r).max() < tol:
        return cmd, theta
    raise NoConvergence("注视指令迭代未收敛")


def solve_command(patient, fix, target):
    """反求指令 g'，使注视眼 fix 的视线对准 target = (h, v)。返回 (g', 注视眼眼位)。
    依次从 command_starts 的初值出发做阻尼牛顿；全部失败则抛出 NoConvergence。"""
    verg = patient.eye[fix].tonic_verg
    c0 = np.array([target[0] + verg if fix == "R" else target[0] - verg, target[1]], float)
    for c in command_starts(c0):
        try:
            return _newton_command(patient, fix, target, c)
        except NoConvergence:
            continue
    raise NoConvergence("注视指令求解失败：所有初值均无法使注视眼对准目标")


def deviation(patient, fix, target):
    """注视眼 fix 注视 target 时的偏斜 (H Δ, V Δ, T °)；注视眼无法对准时返回 NaN。"""
    other = "L" if fix == "R" else "R"
    try:
        cmd, th_fix = solve_command(patient, fix, target)
        th_oth = eye_response(patient, other, cmd, theta0=mirror_theta(th_fix))
    except NoConvergence:
        return np.full(3, np.nan)
    hf, vf, tf = world_fick(to_world(fix, th_fix))
    ho, vo, to = world_fick(to_world(other, th_oth))
    nasal = 1.0 if other == "L" else -1.0          # 非注视眼向鼻侧 = 世界坐标中朝向另一眼
    vr, vl = (vf, vo) if fix == "R" else (vo, vf)
    excyc = -nasal * (to - tf)                      # 顶端转向颞侧 = 外旋
    return np.array([100 * np.tan(nasal * (ho - hf)), 100 * np.tan(vr - vl), np.degrees(excyc)])


def deviations9(patient, gazes=GAZE9):
    """返回数组 (2, 9, 3)：[注视眼 R/L, 注视位, (H, V, T)]。"""
    return np.array([[deviation(patient, fix, g) for g in gazes] for fix in EYES])


def normal_patient(eye):
    """解剖正常、左右对称的病人。"""
    return Patient(eye={"R": eye, "L": eye}, normal={"R": eye, "L": eye})
