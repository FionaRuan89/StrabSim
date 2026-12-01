"""双眼与 Hering 定律。

实现正确性（与参数无关）：正常人零偏斜、左右镜像对称、正常注视眼的指令等于目标。
表型方向（只检查符号与相对大小，具体数值待校准）：外展神经麻痹、上斜肌麻痹、上直肌麻痹。
"""
import numpy as np
import pytest

from sim.binocular import (D25, GAZE9, Patient, deviation, deviations9, normal_patient,
                           solve_command)
from sim.model import MUSCLES, load_eye

EYE = load_eye()


def palsy(side, muscle, gain=0.5, eye=EYE):
    g = np.ones(6)
    g[MUSCLES.index(muscle)] = gain
    sick = eye.with_(act_gain=g)
    eyes = {"R": sick, "L": eye} if side == "R" else {"R": eye, "L": sick}
    return Patient(eye=eyes, normal={"R": eye, "L": eye})


def test_normal_zero_deviation():
    assert np.abs(deviations9(normal_patient(EYE))).max() < 1e-9


def test_normal_fixing_eye_command_equals_target():
    pr = palsy("R", "LR")
    for target in GAZE9:
        cmd, _ = solve_command(pr, "L", target)   # 左眼正常
        assert np.allclose(cmd, target, atol=1e-12)


@pytest.mark.parametrize("muscle", MUSCLES)
@pytest.mark.parametrize("fix", ["R", "L"])
def test_mirror_symmetry(muscle, fix):
    """右眼病变、某眼注视 (h, v)  <->  左眼同样病变、对侧眼注视 (-h, v)：
    水平、旋转偏斜相同，垂直偏斜（右眼高为正）反号。"""
    other = "L" if fix == "R" else "R"
    a, b = palsy("R", muscle, 0.6), palsy("L", muscle, 0.6)
    for h, v in GAZE9:
        da = deviation(a, fix, (h, v))
        db = deviation(b, other, (-h, v))
        assert np.allclose(da * [1, -1, 1], db, atol=1e-7, equal_nan=True)


def test_abducens_palsy():
    """右外直肌麻痹：第一眼位内斜；患眼注视（第二斜视角）大于健眼注视（第一斜视角）；
    向健侧（左）注视时内斜最小。"""
    pr = palsy("R", "LR")
    primary = deviation(pr, "L", (0.0, 0.0))[0]
    secondary = deviation(pr, "R", (0.0, 0.0))[0]
    left = deviation(pr, "L", (-D25, 0.0))[0]
    right = deviation(pr, "L", (D25, 0.0))[0]
    assert primary > 1.0
    assert secondary > primary
    assert left < min(primary, right)


def test_trochlear_palsy_parks_steps_1_2():
    """右上斜肌麻痹：右眼上斜视、外旋；左下方注视（上斜肌作用方向）大于右下方。"""
    pr = palsy("R", "SO")
    h0, v0, t0 = deviation(pr, "L", (0.0, 0.0))
    assert v0 > 0.5 and t0 > 0.5
    assert deviation(pr, "L", (-D25, -D25))[1] > deviation(pr, "L", (D25, -D25))[1]


def test_superior_rectus_palsy():
    """右上直肌麻痹：上方注视时右眼下斜视。"""
    pr = palsy("R", "SR")
    for h in (D25, 0.0, -D25):
        assert deviation(pr, "L", (h, D25))[1] < -0.5


def test_saturation_fellow_eye_at_limit():
    """大角度外斜：非注视眼被要求超出转动范围时停在极限位置（有限值），而不是 NaN；
    注视眼本身能对准时不应出现 NaN。"""
    from sim import pathology as pa
    eye = EYE.with_(kp_g=EYE.kp_g * 1.5, k3_g=EYE.k3_g * 1.5)   # Robinson 眶组织刚度 1.5 倍
    d = deviations9(pa.tonic(normal_patient(eye), -25.0))
    assert eye.kp_g != EYE.kp_g
    assert not np.isnan(d).any()
    assert np.allclose(d[:, 4, 0], 100 * np.tan(np.radians(-25.0)), atol=0.05)
    assert np.all(d[..., 0] >= d[:, 4:5, 0] - 1e-6)           # 外斜为负：受限注视位的外斜不超过第一眼位


def test_command_bounded_no_periodic_image():
    """回归测试：外层求解不得收敛到 Listing 眼位的 2π 周期像。
    C1 重度外斜（标准解剖）左眼注视 (+25°, 0)：每个初值要么失败，要么给出 |cmd| ≤ CMD_MAX 且偏斜相同的解。"""
    from sim import benchmark as bm
    from sim.binocular import CMD_MAX, _newton_command, command_starts, eye_response, mirror_theta, to_world, world_fick
    from sim.statics import NoConvergence
    p = bm.build_case("C1", 2, 0, bm.anatomy_set()[0]).patient
    target = (D25, 0.0)
    c0 = np.array([target[0] - p.eye["L"].tonic_verg, 0.0])
    hs = []
    for c in command_starts(c0):
        try:
            cmd, th = _newton_command(p, "L", target, c)
        except NoConvergence:
            continue
        assert np.abs(cmd).max() <= CMD_MAX
        o = eye_response(p, "R", cmd, theta0=mirror_theta(th))
        hs.append(100 * np.tan(-(world_fick(to_world("R", o))[0] - world_fick(to_world("L", th))[0])))
    assert len(hs) >= 1 and np.allclose(hs, hs[0], atol=1e-6)
    assert abs(deviation(p, "L", target)[0] - hs[0]) < 1e-9


@pytest.mark.parametrize("cls,si,ai,op,gi", [
    ("C3", 0, 8, ("R", "LR", "recess", 4.75), 0), ("C3", 0, 5, ("R", "IO", "recess", 9.5), 0),
    ("C3", 2, 5, ("R", "SO", "resect", 4.25), 4), ("C3", 2, 9, ("R", "SO", "resect", 4.25), 7)])
def test_no_false_nan_near_saturation(cls, si, ai, op, gi):
    """回归测试：外展神经麻痹眼注视时，所需指令靠近饱和边界、两分量比例与 c0 不同，
    原初值序列找不到解（假 NaN）；加入单分量初值和粗网格后应可解，且 fast 与参考一致。"""
    from sim import benchmark as bm, fast, surgery as su
    p = su.apply_plan(bm.build_case(cls, si, ai, bm.anatomy_set()[ai]).patient, [op])
    ref = deviation(p, "R", GAZE9[gi])
    got = fast.deviations9(p)[0, gi]
    assert np.all(np.isfinite(ref)) and np.allclose(ref, got, atol=1e-8)
