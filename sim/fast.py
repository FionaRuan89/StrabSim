"""numba 加速版：与 model.py / statics.py / binocular.py 的参考实现逐行对应。

参考实现负责可读性与测试基准；本模块负责批量评估。两者的一致性由 tests/test_fast.py 保证。
求解失败时不抛异常，返回 NaN。

参数打包（pack_eye）
  G (6, 14)：[origin(3), pulley(3), insertion(3), lam, l_opt, l_tendon, act_gain, pulley_k]
  S (12,)  ：[radius, rk, ra, re0, act0(h), rw, e_max, kp_g, k3_g, beta0, tonic_verg, passive_scale]
"""
import numpy as np
from numba import njit

from .statics import ACT_TONIC


def pack_eye(eye):
    g = np.hstack([eye.origin, eye.pulley, eye.insertion,
                   np.column_stack([eye.lam, eye.l_opt, eye.l_tendon, eye.act_gain, eye.pulley_k])])
    s = np.array([eye.radius, eye.rk, eye.ra, eye.re0, eye.act0, eye.rw, eye.e_max,
                  eye.kp_g, eye.k3_g, eye.beta0, eye.tonic_verg, eye.passive_scale])
    return np.ascontiguousarray(g, dtype=np.float64), s


def pack_patient(patient):
    """-> (GR, SR, GL, SL, GRn, SRn, GLn, SLn)：实际右、左眼，正常右、左眼。"""
    out = []
    for d in (patient.eye, patient.normal):
        for side in ("R", "L"):
            out.extend(pack_eye(d[side]))
    return tuple(out)


@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def rotmat(th):
    a = np.sqrt(th[0] ** 2 + th[1] ** 2 + th[2] ** 2)
    k = np.zeros((3, 3))
    if a < 1e-12:
        k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -th[2], th[1], th[2], -th[0], -th[1], th[0]
        return np.eye(3) + k
    x, y, z = th[0] / a, th[1] / a, th[2] / a
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -z, y, z, -x, -y, x
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


@njit(cache=True)
def paths(G, S, th):
    r = S[0]
    rm = rotmat(th)
    length = np.empty(6)
    arm = np.empty((6, 3))
    for i in range(6):
        o = G[i, 0:3]
        pu = G[i, 3:6]
        if G[i, 13] != 0.0:                      # 主动滑轮
            pu = rotmat(G[i, 13] * th) @ pu
        ins = rm @ G[i, 6:9]
        d = ins - pu
        t = -(pu @ d) / (d @ d)
        t = min(max(t, 0.0), 1.0)
        c = pu + t * d
        wrapped = np.sqrt(c @ c) < r * (1 - 1e-9)
        po = pu - o
        seg0 = np.sqrt(po @ po)
        if wrapped:
            p = np.sqrt(pu @ pu)
            e1 = pu / p
            n = _cross(pu, ins)
            n = n / np.sqrt(n @ n)
            e2 = _cross(n, e1)
            ca = r / p
            sa = np.sqrt(1 - ca * ca)
            tp = r * (ca * e1 + sa * e2)
            cosang = (tp @ ins) / (r * r)
            cosang = min(max(cosang, -1.0), 1.0)
            length[i] = seg0 + p * sa + r * np.arccos(cosang)
            app = tp
        else:
            length[i] = seg0 + np.sqrt(d @ d)
            app = ins
        u = pu - app
        u = u / np.sqrt(u @ u)
        arm[i] = _cross(app, u)
    return length, arm


G2N = 9.80665e-3


@njit(cache=True)
def _rob(rk, ra, z):
    return 0.5 * rk * (z + np.sqrt(z * z + ra * ra))


@njit(cache=True)
def torque(G, S, th, e):
    """对应 model.torque（Robinson 肌力 + 眶组织）。e 为 6 条肌肉的神经支配（%）。"""
    length, arm = paths(G, S, th)
    out = np.zeros(3)
    for i in range(6):
        x = ((length[i] - G[i, 11]) / G[i, 10] - 1.0) * 100.0
        ft = _rob(S[1], S[2], x + e[i])
        fp = _rob(S[1], S[2], x + S[3])
        f = G[i, 9] * (S[11] * fp + G[i, 12] * (ft - fp)) * G2N
        for k in range(3):
            out[k] += f * arm[i, k]
    a = np.sqrt(th[0] ** 2 + th[1] ** 2 + th[2] ** 2)
    b = np.degrees(a)
    mag = (S[7] * b + S[8] * b ** 3) * G2N * S[0]
    if a > 1e-15:
        for k in range(3):
            out[k] -= mag * th[k] / a
    out[1] -= S[7] * S[9] * G2N * S[0]
    return out


PAIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1]], dtype=np.float64)


@njit(cache=True)
def _innervation(S, u):
    hw = S[4] + S[5]
    return hw * np.exp(np.minimum(np.maximum(PAIRS @ u, -50.0), 50.0)) - S[5]


@njit(cache=True)
def inverse(G, S, th, a0):
    """对应 statics.inverse（Robinson 交互支配，3 个未知数 u）；返回 (e, ok)。a0 不使用。"""
    um = np.log((S[6] + S[5]) / (S[4] + S[5]))
    u = np.zeros(3)
    r = torque(G, S, th, _innervation(S, u))
    for _ in range(60):
        if np.abs(r).max() < 1e-12:
            return _innervation(S, u), np.abs(u).max() <= um
        jac = np.empty((3, 3))
        for k in range(3):
            du = np.zeros(3)
            du[k] = 1e-7
            jac[:, k] = (torque(G, S, th, _innervation(S, u + du)) - r) / 1e-7
        if not (abs(np.linalg.det(jac)) >= 1e-300):   # 含 NaN
            return _innervation(S, u), False
        step = -np.linalg.solve(jac, r)
        lam = 1.0
        n0 = np.abs(r).max()
        u_c = u
        r_c = r
        while True:
            u_c = u + lam * step
            r_c = torque(G, S, th, _innervation(S, u_c))
            if (np.abs(r_c).max() < n0 and np.abs(u_c).max() <= um * 1.5) or lam < 1e-6:
                break
            lam *= 0.5
        if np.abs(r_c).max() >= n0:
            return _innervation(S, u), False
        u = u_c
        r = r_c
    return _innervation(S, u), False


@njit(cache=True)
def _jac(G, S, th, act):
    jac = np.empty((3, 3))
    h = 1e-7
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        jac[:, k] = (torque(G, S, th + e, act) - torque(G, S, th - e, act)) / (2 * h)
    return jac


@njit(cache=True)
def forward(G, S, act, th0):
    """阻尼牛顿；返回 (theta, ok)。"""
    th = th0.copy()
    tau = torque(G, S, th, act)
    for _ in range(50):
        jac = _jac(G, S, th, act)
        if not (abs(np.linalg.det(jac)) >= 1e-300):   # 含 NaN            # 对应参考版：Jacobian 奇异 -> 失败
            return th, False
        step = np.linalg.solve(jac, -tau)
        lam = 1.0
        n0 = np.sqrt(tau @ tau)
        cand = th
        tau_c = tau
        while True:
            cand = th + lam * step
            tau_c = torque(G, S, cand, act)
            if np.sqrt(tau_c @ tau_c) < n0 or lam < 1e-4:
                break
            lam *= 0.5
        th = cand
        tau = tau_c
        if np.sqrt((lam * step) @ (lam * step)) < 1e-11:
            return th, True
    return th, False


@njit(cache=True)
def listing_theta(h, v):
    d = np.array([np.cos(v) * np.cos(h), np.sin(v), -np.cos(v) * np.sin(h)])
    axis = np.array([0.0, -d[2], d[1]])          # x̂ × d
    s = np.sqrt(axis @ axis)
    if s < 1e-15:
        return np.zeros(3)
    return axis / s * np.arctan2(s, d[0])


@njit(cache=True)
def _mirror(th):
    return np.array([-th[0], -th[1], th[2]])


@njit(cache=True)
def world_fick(thw):
    rm = rotmat(thw)
    h = np.arctan2(rm[2, 0], rm[0, 0])
    v = np.arcsin(min(max(rm[1, 0], -1.0), 1.0))
    ry = np.array([[np.cos(h), 0.0, -np.sin(h)], [0.0, 1.0, 0.0], [np.sin(h), 0.0, np.cos(h)]])
    rz = np.array([[np.cos(v), -np.sin(v), 0.0], [np.sin(v), np.cos(v), 0.0], [0.0, 0.0, 1.0]])
    rx = (ry @ rz).T @ rm
    return h, v, np.arctan2(rx[2, 1], rx[1, 1])


@njit(cache=True)
def saturated_act_ok(Gn, Sn, h_anat, v, a0):
    """对应 binocular.saturated_act；返回 (act, ok)。第一眼位都无解时 ok = False（参考版抛异常）。"""
    act, ok = inverse(Gn, Sn, listing_theta(h_anat, v), a0)
    if ok:
        return act, True
    lo, hi = 0.0, 1.0
    act, ok0 = inverse(Gn, Sn, np.zeros(3), a0)
    if not ok0:
        return act, False
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        a_m, ok = inverse(Gn, Sn, listing_theta(mid * h_anat, mid * v), a0)
        if ok:
            act = a_m
            lo = mid
        else:
            hi = mid
    return act, True


@njit(cache=True)
def saturated_act(Gn, Sn, h_anat, v, a0):
    act, _ = saturated_act_ok(Gn, Sn, h_anat, v, a0)
    return act


@njit(cache=True)
def _response(G, S, Gn, Sn, right, ch, cv, a0, th0):
    """该眼执行指令 (ch, cv) 后的眼位（解剖坐标）；返回 (theta, ok)。S[10] = 该眼的张力性集合偏移。"""
    h_anat = (-ch if right else ch) + S[10]
    act, ok = saturated_act_ok(Gn, Sn, h_anat, cv, a0)
    if not ok:
        return th0, False
    return forward(G, S, act, th0)


@njit(cache=True)
def _aim(G, S, Gn, Sn, right, c, th0, a0, th_out):
    th, ok = _response(G, S, Gn, Sn, right, c[0], c[1], a0, th0)
    thw = th if right else _mirror(th)
    h, v, _ = world_fick(thw)
    th_out[:] = th
    return h, v, ok


@njit(cache=True)
def _newton_cmd(Gf, Sf, Gfn, Sfn, fix_right, th, tv, cmd, a0):
    """对应 binocular._newton_command；返回 (cmd, theta, ok)。"""
    theta = np.zeros(3)
    buf = np.zeros(3)
    h, v, ok = _aim(Gf, Sf, Gfn, Sfn, fix_right, cmd, theta, a0, buf)
    if not ok:
        return cmd, theta, False
    theta = buf.copy()
    r = np.array([h - th, v - tv])
    for _ in range(30):
        if np.abs(r).max() < 1e-10:
            return cmd, theta, True
        jac = np.empty((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-6
            hk, vk, okk = _aim(Gf, Sf, Gfn, Sfn, fix_right, cmd + e, theta, a0, buf)
            if not okk:
                return cmd, theta, False
            jac[0, k] = (hk - th - r[0]) / 1e-6
            jac[1, k] = (vk - tv - r[1]) / 1e-6
        if not (abs(jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]) >= 1e-300):   # 含 NaN
            return cmd, theta, False
        step = np.linalg.solve(jac, -r)
        lam = 1.0
        accepted = False
        rn = r.copy()
        while lam >= 1e-4:
            cand = cmd + lam * step
            if np.abs(cand).max() <= CMD_MAX:
                hn, vn, okn = _aim(Gf, Sf, Gfn, Sfn, fix_right, cand, theta, a0, buf)
                rn = np.array([hn - th, vn - tv])
                if okn and np.abs(rn).max() < np.abs(r).max():
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            return cmd, theta, False
        cmd = cmd + lam * step
        r = rn
        theta = buf.copy()
    return cmd, theta, np.abs(r).max() < 1e-10


START_SCALES = np.array([1.0, 1.3, 1.7, 2.2])
CMD_MAX = np.radians(80.0)   # 对应 binocular.CMD_MAX
START_OFFSETS = np.array([[0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]])
START_COMP_SCALES = np.array([0.6, 1.4, 1.8, 2.2])          # 对应 binocular.START_COMP_SCALES
START_GRID = np.radians(np.array([[a, b] for a in (-60.0, -30.0, 0.0, 30.0, 60.0)
                                  for b in (-60.0, -30.0, 0.0, 30.0, 60.0)]))   # 对应 binocular.START_GRID


@njit(cache=True)
def _start(c0, k):
    """第 k 个外层初值，顺序与 binocular.command_starts 相同。"""
    n1 = START_SCALES.shape[0]
    n2 = n1 + START_OFFSETS.shape[0]
    n3 = n2 + 2 * START_COMP_SCALES.shape[0]
    if k < n1:
        s = c0 * START_SCALES[k]
    elif k < n2:
        s = c0 + START_OFFSETS[k - n1]
    elif k < n3:
        j = k - n2
        s = c0.copy()
        s[j % 2] = c0[j % 2] * START_COMP_SCALES[j // 2]
    else:
        s = START_GRID[k - n3].copy()
    return np.minimum(np.maximum(s, -CMD_MAX), CMD_MAX)


@njit(cache=True)
def deviation(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, th, tv, a0):
    """注视眼（fix_right）注视 (th, tv) 时的偏斜 (H Δ, V Δ, T °)；失败返回 NaN。"""
    return deviation_code(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, th, tv, a0)[0]


@njit(cache=True)
def deviation_code(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, th, tv, a0):
    """同 deviation，另返回结果码：0 成功；1 注视眼无法对准（全部初值失败）；2 非注视眼求解失败。"""
    out = np.full(3, np.nan)
    if fix_right:
        Gf, Sf, Gfn, Sfn, Go, So, Gon, Son = GR, SR, GRn, SRn, GL, SL, GLn, SLn
    else:
        Gf, Sf, Gfn, Sfn, Go, So, Gon, Son = GL, SL, GLn, SLn, GR, SR, GRn, SRn
    c0 = np.array([th + Sf[10] if fix_right else th - Sf[10], tv])   # 扣除注视眼自身的集合偏移
    n_start = START_SCALES.shape[0] + START_OFFSETS.shape[0] + 2 * START_COMP_SCALES.shape[0] + START_GRID.shape[0]
    ok = False
    cmd = c0
    theta = np.zeros(3)
    for k in range(n_start):
        start = _start(c0, k)
        cmd, theta, ok = _newton_cmd(Gf, Sf, Gfn, Sfn, fix_right, th, tv, start, a0)
        if ok:
            break
    if not ok:
        return out, 1
    th_o, ok = _response(Go, So, Gon, Son, not fix_right, cmd[0], cmd[1], a0, _mirror(theta))
    if not ok:
        return out, 2
    thw_f = theta if fix_right else _mirror(theta)
    thw_o = _mirror(th_o) if fix_right else th_o
    hf, vf, tf = world_fick(thw_f)
    ho, vo, to = world_fick(thw_o)
    nasal = 1.0 if fix_right else -1.0             # 非注视眼为左眼时鼻侧 = 向右
    vr, vl = (vf, vo) if fix_right else (vo, vf)
    out[0] = 100 * np.tan(nasal * (ho - hf))
    out[1] = 100 * np.tan(vr - vl)
    out[2] = np.degrees(-nasal * (to - tf))
    return out, 0


@njit(cache=True)
def deviations_code(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, gazes, a0):
    """多个注视位的偏斜 (n, 3) 与结果码 (n,)（见 deviation_code）。"""
    out = np.empty((gazes.shape[0], 3))
    code = np.zeros(gazes.shape[0], dtype=np.int64)
    for k in range(gazes.shape[0]):
        d, c = deviation_code(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, gazes[k, 0], gazes[k, 1], a0)
        out[k] = d
        code[k] = c
    return out, code


@njit(cache=True)
def deviations(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, gazes, a0):
    out = np.empty((gazes.shape[0], 3))
    for k in range(gazes.shape[0]):
        out[k] = deviation(GR, SR, GL, SL, GRn, SRn, GLn, SLn, fix_right, gazes[k, 0], gazes[k, 1], a0)
    return out


def deviations9(patient, gazes=None):
    """与 binocular.deviations9 相同的接口与输出 (2, 9, 3)。"""
    from .binocular import GAZE9
    gz = np.array(GAZE9 if gazes is None else gazes, float)
    a0 = np.full(6, ACT_TONIC)  # 占位，实际基础支配取各眼参数
    p = pack_patient(patient)
    return np.array([deviations(*p, fix == "R", gz, a0) for fix in ("R", "L")])
