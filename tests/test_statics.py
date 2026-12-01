"""单眼静力学。运行：python -m pytest -q tests"""
import numpy as np
import pytest

from sim.model import MUSCLES, load_eye, torque
from sim.statics import forward, inverse, jacobian, listing_theta

EYE = load_eye()
D25 = np.radians(25)
GAZES = [(h, v) for h in (-D25, 0, D25) for v in (D25, 0, -D25)]


def test_primary_balance():
    """第一眼位：神经支配在 h（4%）附近，代回正问题回到第一眼位。"""
    act = inverse(EYE, np.zeros(3))
    assert np.all(np.abs(act - EYE.act0) < 3.0)
    theta, _ = forward(EYE, act)
    assert np.linalg.norm(theta) < 1e-10


@pytest.mark.parametrize("h,v", GAZES)
def test_roundtrip_and_listing(h, v):
    """反问题求出的神经支配，代回正问题（从第一眼位出发）应回到同一眼位，且满足 Listing 定律。"""
    target = listing_theta(h, v)
    act = inverse(EYE, target)
    assert np.all((act > -EYE.rw) & (act <= EYE.e_max))
    theta, iters = forward(EYE, act)
    assert np.linalg.norm(theta - target) < 1e-9
    assert abs(theta[0]) < 1e-9          # 转轴在 Listing 平面内
    assert iters <= 10


@pytest.mark.parametrize("h,v", GAZES)
def test_equilibrium_stable(h, v):
    target = listing_theta(h, v)
    act = inverse(EYE, target)
    jac = jacobian(EYE, target, act)
    assert np.linalg.eigvalsh((jac + jac.T) / 2).max() < 0


@pytest.mark.parametrize("muscle,axis,sign", [
    ("LR", 1, -1), ("MR", 1, +1),        # 外转 / 内转
    ("SR", 2, +1), ("IR", 2, -1),        # 上转 / 下转
    ("SO", 0, -1), ("IO", 0, +1),        # 内旋 / 外旋
    ("SO", 2, -1), ("IO", 2, +1),        # 斜肌的垂直作用
])
def test_muscle_actions(muscle, axis, sign):
    """在第一眼位的神经支配上单独增加一条肌肉，眼位应向其解剖作用方向移动。"""
    act = inverse(EYE, np.zeros(3))
    act[MUSCLES.index(muscle)] += 2.0           # 神经支配 +2%
    theta, _ = forward(EYE, act)
    assert np.sign(theta[axis]) == sign


def test_torque_zero_at_solution():
    act = inverse(EYE, listing_theta(D25, -D25))
    assert np.linalg.norm(torque(EYE, listing_theta(D25, -D25), act)) < 1e-12


def test_inverse_robinson_reciprocal_independent():
    """反问题：力矩平衡；Robinson 交互支配 (e_a + w)(e_b + w) = (h + w)² 精确成立；
    与 scipy root（对 u 求解，从不同初值出发）的结果一致。"""
    from scipy.optimize import root
    from sim.statics import innervation
    rng = np.random.default_rng(0)
    for ks in (1.0, 2.0):
        eye = EYE.with_(kp_g=EYE.kp_g * ks, k3_g=EYE.k3_g * ks)
        for _ in range(20):
            th = listing_theta(*rng.uniform(-0.5, 0.5, 2))
            act = inverse(eye, th)
            assert np.linalg.norm(torque(eye, th, act)) < 1e-12
            for a, b in ((0, 1), (2, 3), (5, 4)):
                assert abs((act[a] + eye.rw) * (act[b] + eye.rw) - (eye.act0 + eye.rw) ** 2) < 1e-9
            sol = root(lambda u: torque(eye, th, innervation(eye, u)) * 1e3, rng.uniform(-0.2, 0.2, 3),
                       method="hybr", options={"xtol": 1e-12})
            assert np.linalg.norm(torque(eye, th, innervation(eye, sol.x))) < 1e-10   # 独立解确已收敛
            assert np.abs(innervation(eye, sol.x) - act).max() < 1e-6


def test_moment_arm_virtual_work():
    """虚功原理（固定滑轮时成立）：眼球做微小转动 δφ（世界坐标，左乘）时，肌肉长度变化 δL = -m·δφ。
    主动滑轮的滑轮点随眼位移动，不满足该关系，故此处令 pulley_k = 0 检验几何与力矩公式。"""
    from scipy.spatial.transform import Rotation
    from sim.model import muscle_paths, rotmat
    eye = EYE.with_(pulley_k=np.zeros(6))
    rng = np.random.default_rng(1)
    for _ in range(30):
        th = listing_theta(*rng.uniform(-0.6, 0.6, 2)) + np.r_[rng.uniform(-0.1, 0.1), 0, 0]
        _, arm = muscle_paths(eye, th)
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1e-6
            lp, _ = muscle_paths(eye, Rotation.from_matrix(rotmat(e) @ rotmat(th)).as_rotvec())
            lm, _ = muscle_paths(eye, Rotation.from_matrix(rotmat(-e) @ rotmat(th)).as_rotvec())
            assert np.abs((lp - lm) / 2e-6 + arm[:, k]).max() < 1e-8
