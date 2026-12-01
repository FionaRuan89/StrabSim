"""numba 加速版与参考实现一致（含 NaN 位置）。"""
import numpy as np
import pytest

from sim import binocular, fast
from sim.binocular import Patient
from sim.model import load_eye

EYE = load_eye()


def random_patient(seed):
    """随机病人：改动 Robinson 模型实际使用的参数（刚度、e_max、各肌强度、挛缩、被动刚度、神经支配增益）。"""
    rng = np.random.default_rng(seed)
    ks = rng.uniform(0.7, 1.5)                       # 眶组织刚度（Robinson kp、k3）
    base = EYE.with_(kp_g=EYE.kp_g * ks, k3_g=EYE.k3_g * ks, e_max=EYE.e_max * rng.uniform(0.9, 1.1))
    eyes = {}
    for side in ("R", "L"):
        gain = np.where(rng.random(6) < 0.3, rng.uniform(0.3, 1.0, 6), 1.0)
        lam = base.lam * rng.uniform(0.8, 1.2, 6)    # 各肌强度
        lt = base.l_tendon - rng.uniform(0, 3e-3, 6) * (rng.random(6) < 0.3)   # 部分肌肉挛缩
        eyes[side] = base.with_(act_gain=gain, lam=lam, l_tendon=lt, passive_scale=rng.uniform(0.8, 1.25))
    return Patient(eye=eyes, normal={"R": base, "L": base})


@pytest.mark.parametrize("seed", range(6))
def test_fast_matches_reference(seed):
    pr = random_patient(seed)
    ref = binocular.deviations9(pr)
    got = fast.deviations9(pr)
    assert np.array_equal(np.isnan(ref), np.isnan(got))
    assert np.nanmax(np.abs(ref - got)) < 1e-8


def test_fast_normal_zero():
    assert np.abs(fast.deviations9(binocular.normal_patient(EYE))).max() < 1e-9


@pytest.mark.parametrize("seed", [14, 22, 25])
def test_fast_matches_reference_multistart(seed):
    """这些随机病人会用到第 2 个及以后的外层初值（多初值路径）。"""
    pr = random_patient(seed)
    ref, got = binocular.deviations9(pr), fast.deviations9(pr)
    assert np.array_equal(np.isnan(ref), np.isnan(got))
    assert np.nanmax(np.abs(ref - got)) < 1e-8


def test_fast_matches_reference_variants():
    """解剖变异、L1′、下斜肌部分切除、增益 > 1 的组合。"""
    from sim import anatomy as an, pathology as pa, surgery as su
    for variant in ("L1", "L1prime"):
        e = an.apply(load_eye(variant=variant), an.Anatomy(26.5, 1.3, 1.5))
        n = binocular.normal_patient(e)
        pr = pa.overaction(pa.tonic(pa.palsy(n, "R", "SO", 0.6), -10.0), "IO", 1.8)
        pr = su.apply_plan(pr, [("R", "IO", "remove", None), ("L", "LR", "recess", 6.0)])
        ref, got = binocular.deviations9(pr), fast.deviations9(pr)
        assert np.array_equal(np.isnan(ref), np.isnan(got))
        assert np.nanmax(np.abs(ref - got)) < 1e-8
