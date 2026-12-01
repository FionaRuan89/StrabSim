"""手术算子与病理算子：几何定义、作用方向、镜像对称、numba 一致性。"""
import numpy as np
import pytest

from sim import fast, pathology as pa, surgery as su
from sim.binocular import GAZE9, deviation, deviations9, normal_patient
from sim.model import MUSCLES, load_eye

EYE = load_eye()
NORMAL = normal_patient(EYE)


@pytest.mark.parametrize("muscle", su.RECESSABLE)
def test_recess_geometry(muscle):
    """后徙：止点仍在球面上，沿大圆移动的弧长等于剂量。"""
    i = MUSCLES.index(muscle)
    for d in (2.0, 5.0, 9.0):
        new = su.recess(EYE, muscle, d).insertion[i]
        old = EYE.insertion[i]
        assert abs(np.linalg.norm(new) - EYE.radius) < 1e-12
        arc = EYE.radius * np.arccos(np.clip(new @ old / EYE.radius ** 2, -1, 1))
        assert abs(arc - d * 1e-3) < 1e-12
        if muscle in su.RECTI:
            assert new[0] < old[0]            # 直肌止点向后移


def test_resect_and_remove():
    e = su.resect(EYE, "MR", 4.0)
    assert np.isclose(EYE.l_tendon[1] - e.l_tendon[1], 4e-3)
    e = su.remove(EYE, "IO")
    # 总张力（主动 + 被动）× 保留比例：通过该肌强度 λ 实现
    assert np.isclose(e.lam[5], EYE.lam[5] * EYE.remove_ratio_IO) and np.allclose(e.lam[:5], EYE.lam[:5])
    assert np.isclose(su.remove(EYE, "SO", ratio=0.3).lam[4], EYE.lam[4] * 0.3)
    with pytest.raises(ValueError):
        su.recess(EYE, "SO", 3)
    with pytest.raises(ValueError):
        su.remove(EYE, "LR")


@pytest.mark.parametrize("muscle,op,sign", [
    ("LR", "recess", +1), ("MR", "recess", -1),   # 后徙外直肌 -> 偏内；后徙内直肌 -> 偏外
    ("MR", "resect", +1), ("LR", "resect", -1),
])
def test_horizontal_surgery_direction_and_dose(muscle, op, sign):
    h = [deviation(su.apply_plan(NORMAL, [("R", muscle, op, d)]), "L", (0.0, 0.0))[0] for d in (3.0, 6.0)]
    assert np.sign(h[0]) == sign and abs(h[1]) > abs(h[0]) > 1.0


def test_tonic_comitant():
    """张力性集合偏移：力学正常时水平偏斜 = 100 tan(偏移)，各注视位一致（共同性）。"""
    d = deviations9(pa.tonic(NORMAL, -10.0))
    assert np.allclose(d[..., 0], 100 * np.tan(np.radians(-10.0)), atol=0.05)
    assert np.abs(d[..., 1]).max() < 0.05


def test_io_overaction_v_pattern_and_upshoot():
    """增益表示的双下斜肌亢进（基准集不用，算子仍保留）：V 征；侧方注视时内转眼上射。
    下斜肌滑轮可动，增益 2.0 的 V 征约 7.3Δ。"""
    d = deviations9(pa.overaction(NORMAL, "IO", 2.0))[0]      # 右眼注视
    names = dict(zip(("ur", "u", "ul", "r", "p", "l", "dr", "d", "dl"), d))
    assert names["u"][0] < names["d"][0] - 5
    for k in ("r", "ur"):          # 向右看：左眼内转，左眼高 -> V（右-左）< 0
        assert names[k][1] < 0
    for k in ("l", "ul"):
        assert names[k][1] > 0


def test_so_overaction_a_pattern():
    d = deviations9(pa.overaction(NORMAL, "SO", 1.5))[0]
    assert d[7, 0] < d[1, 0] - 3                                 # 下方更偏外
    assert d[6, 1] > 0 and d[8, 1] < 0                           # 下方侧视：内转眼下射


def test_oblique_surgery_direction():
    tuck = deviation(su.apply_plan(NORMAL, [("R", "SO", "resect", 8.0)]), "L", (0.0, 0.0))
    assert tuck[1] < 0 and tuck[2] < 0                           # 右眼下斜视 + 内旋
    ten = deviation(su.apply_plan(NORMAL, [("R", "SO", "remove", None)]), "L", (0.0, 0.0))
    assert ten[1] > 0 and ten[2] > 0                             # 右眼上斜视 + 外旋
    io = pa.io_contracture(NORMAL, 6.0)                          # 基准集采用的下斜肌亢进表示（挛缩）
    v_before = deviations9(io)[0]
    assert v_before[1, 0] - v_before[7, 0] < -10                 # 前提：术前确有 V 征
    for plan in ([("R", "IO", "recess", 10.0), ("L", "IO", "recess", 10.0)],
                 [("R", "IO", "remove", None), ("L", "IO", "remove", None)]):
        v_after = deviations9(su.apply_plan(io, plan))[0]
        assert (v_after[1, 0] - v_after[7, 0]) > (v_before[1, 0] - v_before[7, 0]) + 5, plan   # V 征减轻


@pytest.mark.parametrize("muscle,op,dose", [("LR", "recess", 5.0), ("MR", "resect", 4.0),
                                            ("SR", "recess", 3.0), ("IO", "recess", 6.0),
                                            ("SO", "resect", 6.0), ("SO", "remove", None)])
def test_surgery_mirror_symmetry(muscle, op, dose):
    a = su.apply_plan(NORMAL, [("R", muscle, op, dose)])
    b = su.apply_plan(NORMAL, [("L", muscle, op, dose)])
    for h, v in GAZE9:
        da = deviation(a, "L", (h, v))
        db = deviation(b, "R", (-h, v))
        assert np.allclose(da * [1, -1, 1], db, atol=1e-7, equal_nan=True)


def test_fast_matches_reference_with_surgery():
    pr = pa.palsy(pa.overaction(pa.tonic(NORMAL, -8.0), "IO", 1.3), "R", "SO", 0.7)
    pr = su.apply_plan(pr, [("R", "LR", "recess", 5.0), ("L", "MR", "resect", 3.0),
                            ("R", "IO", "recess", 8.0), ("L", "SO", "resect", 4.0)])
    ref = deviations9(pr)
    got = fast.deviations9(pr)
    assert np.array_equal(np.isnan(ref), np.isnan(got))
    assert np.nanmax(np.abs(ref - got)) < 1e-8



def test_check_plan_rejects_bad_input():
    for bad in ([("R", "LR", "recess", -3.0)], [("R", "LR", "recess", float("nan"))],
                [("R", "LR", "recess", 40.0)], [("R", "LR", "recess", 5.0), ("R", "LR", "resect", 4.0)],
                [("X", "LR", "recess", 5.0)], [("R", "LR", "fold", 5.0)], [("R", "XX", "recess", 5.0)],
                [("R", "SO", "recess", 5.0)], [("R", "MR", "remove", None)], [("R", "IO", "remove", 3.0)],
                [("R", "LR", "recess", True)], [("R", "LR", "recess", "5")], [("R", "LR", "recess")]):
        with pytest.raises(ValueError):
            su.apply_plan(NORMAL, bad)


def test_c2_v_pattern_reachable_after_common_doses():
    """回归测试：V 征（下斜肌挛缩表示）在常用剂量的右眼手术后，右眼注视九方位均可达。"""
    from sim import benchmark as bm
    p = bm.build_case("C2", 1, 0, bm.anatomy_set()[0]).patient
    for plan in ([("R", "MR", "recess", 6.0)], [("R", "LR", "resect", 10.0)], [("R", "IO", "recess", 14.0)],
                 [("R", "IO", "remove", None)]):
        assert not np.isnan(fast.deviations9(su.apply_plan(p, plan))[0, :, 0]).any(), plan


def test_io_contracture_v_pattern_and_upshoot():
    d = deviations9(pa.io_contracture(NORMAL, 6.0))[0]
    assert d[1, 0] < d[7, 0] - 10                                  # V 征
    assert d[3, 1] < 0 and d[0, 1] < 0 and d[5, 1] > 0 and d[2, 1] > 0   # 侧方注视内转眼上射
