"""单眼静力学：正问题（神经支配 -> 平衡眼位）与反问题（眼位 -> 神经支配）。"""
import numpy as np

from .model import torque

ACT_TONIC = 4.0  # 第一眼位神经支配 h（%，Robinson 1975 方程 41；= Eye.act0 的缺省值），仅作占位


class NoConvergence(RuntimeError):
    pass


def listing_theta(h, v):
    """Fick 角（解剖坐标系，h = 内转为正，v = 上转为正，rad）对应的 Listing 眼位。

    视线方向 d = (cos v cos h, sin v, -cos v sin h)；转轴位于 Listing 平面（y-z 平面）内，
    即 theta 的 x 分量为 0（无“假性旋转”以外的旋转）。
    """
    d = np.array([np.cos(v) * np.cos(h), np.sin(v), -np.cos(v) * np.sin(h)])
    axis = np.cross([1.0, 0.0, 0.0], d)
    s = np.linalg.norm(axis)
    if s < 1e-15:
        return np.zeros(3)
    return axis / s * np.arctan2(s, d[0])


def gaze_of(theta):
    """眼位 -> 视线的 Fick 角 (h, v) 与 Fick 旋转角 t（rad，外旋为正）。"""
    from .model import rotmat
    rm = rotmat(theta)
    d = rm[:, 0]
    h = np.arctan2(-d[2], d[0])
    v = np.arcsin(np.clip(d[1], -1, 1))
    # Fick：先绕 y 转 h，再绕新的 z' 转 v，最后绕视线转 t；t 由 R = Ry(h) Rz(v) Rx(t) 解出
    ry = np.array([[np.cos(h), 0, np.sin(h)], [0, 1, 0], [-np.sin(h), 0, np.cos(h)]])
    rz = np.array([[np.cos(v), -np.sin(v), 0], [np.sin(v), np.cos(v), 0], [0, 0, 1]])
    rx = (ry @ rz).T @ rm
    t = np.arctan2(rx[2, 1], rx[1, 1])
    return h, v, t


# Robinson 交互支配（Robinson 1975 方程 41）：每对拮抗肌满足 (e_a + w)(e_b + w) = (h + w)²。
# 用一个变量 u 表示：e_a = (h + w)·exp(+u) − w，e_b = (h + w)·exp(−u) − w。
# 三对：u_H（LR +，MR −），u_V（SR +，IR −），u_T（IO +，SO −）。肌肉顺序见 MUSCLES。
PAIR_SIGN = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1]], float)
PAIRS = PAIR_SIGN   # 兼容旧名


def innervation(eye, u):
    """u (3,) -> 6 条肌肉的神经支配 e（%）。"""
    hw = eye.act0 + eye.rw
    return hw * np.exp(np.clip(PAIR_SIGN @ np.asarray(u, float), -50.0, 50.0)) - eye.rw


def u_max(eye):
    return np.log((eye.e_max + eye.rw) / (eye.act0 + eye.rw))


def inverse(eye, theta, act0=None, tol=1e-12, max_iter=60, h_fd=1e-7):
    """给定眼位求神经支配（正常支配图）：解 3 个未知数 u 使力矩为 0（阻尼牛顿，有限差分 Jacobian）。
    任一 |u| 超过神经支配上限 e_max 对应的值时视为不可达，抛出 NoConvergence。act0 参数保留但不使用。"""
    um = u_max(eye)
    u = np.zeros(3)
    r = torque(eye, theta, innervation(eye, u))
    scale = max(1e-12, np.abs(r).max(), 1e-6)
    for _ in range(max_iter):
        if np.abs(r).max() < tol:
            if np.abs(u).max() > um:
                raise NoConvergence("眼位不可达：神经支配超过上限")
            return innervation(eye, u)
        jac = np.empty((3, 3))
        for k in range(3):
            du = np.zeros(3)
            du[k] = h_fd
            jac[:, k] = (torque(eye, theta, innervation(eye, u + du)) - r) / h_fd
        try:
            step = -np.linalg.solve(jac, r)
        except np.linalg.LinAlgError:
            raise NoConvergence("反问题 Jacobian 奇异") from None
        lam, n0 = 1.0, np.abs(r).max()
        while True:
            u_c = u + lam * step
            r_c = torque(eye, theta, innervation(eye, u_c))
            if (np.abs(r_c).max() < n0 and np.abs(u_c).max() <= um * 1.5) or lam < 1e-6:
                break
            lam *= 0.5
        if np.abs(r_c).max() >= n0:
            raise NoConvergence("眼位不可达：力矩无法平衡")
        u, r = u_c, r_c
    raise NoConvergence("反问题迭代未收敛")


def jacobian(eye, theta, act, h=1e-7):
    jac = np.empty((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        jac[:, k] = (torque(eye, theta + e, act) - torque(eye, theta - e, act)) / (2 * h)
    return jac


def forward(eye, act, theta0=None, tol=1e-11, max_iter=50):
    """给定神经支配求平衡眼位：阻尼牛顿法解 力矩(theta) = 0。返回 (theta, 迭代次数)。"""
    theta = np.zeros(3) if theta0 is None else np.array(theta0, float)
    tau = torque(eye, theta, act)
    for it in range(1, max_iter + 1):
        try:
            step = np.linalg.solve(jacobian(eye, theta, act), -tau)
        except np.linalg.LinAlgError:
            raise NoConvergence("正问题 Jacobian 奇异") from None
        lam = 1.0
        while True:  # 回溯线搜索：保证力矩范数下降
            cand = theta + lam * step
            tau_c = torque(eye, cand, act)
            if np.linalg.norm(tau_c) < np.linalg.norm(tau) or lam < 1e-4:
                break
            lam *= 0.5
        theta, tau = cand, tau_c
        if np.linalg.norm(lam * step) < tol:
            return theta, it
    raise NoConvergence(f"正问题 {max_iter} 步未收敛，|tau| = {np.linalg.norm(tau):.3e}")
