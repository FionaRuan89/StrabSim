"""测量模型：眼球运动评分与测量噪声。"""
import numpy as np
import pytest

from sim import pathology as pa
from sim.binocular import normal_patient
from sim.measure import DUCTION_DIRS, duction_reach, duction_reach_fast, motility_scores, noise_sigma, noisy
from sim.model import load_eye

NORMAL = normal_patient(load_eye())


def test_normal_scores_zero():
    s = motility_scores(NORMAL)
    assert all(v == 0 for side in s.values() for v in side.values())


@pytest.mark.parametrize("muscle", list(DUCTION_DIRS))
def test_fast_reach_matches_reference(muscle):
    p = pa.palsy(NORMAL, "R", "LR", 0.3)
    e, n = p.eye["R"], p.normal["R"]
    assert abs(duction_reach(e, n, muscle) - duction_reach_fast(e, n, muscle)) < 1e-6


def test_abducens_palsy_limits_abduction_monotonically():
    scores = [motility_scores(pa.palsy(NORMAL, "R", "LR", g))["R"]["LR"] for g in (1.0, 0.5, 0.2, 0.0)]
    # 完全麻痹时 ≤ −3：Robinson 模型的眶组织被动中性点偏外（死后眼位外转约 2.5°），眼球可略越过中线
    assert scores[0] == 0 and scores[-1] <= -3
    assert all(a >= b for a, b in zip(scores, scores[1:]))


def test_noise_sigma_strata():
    assert np.allclose(noise_sigma(np.array([5.0, 20.0, 20.1, -35.0])), [4.1 / 1.96] * 2 + [7.3 / 1.96] * 2)
    x = noisy(np.full(20000, 10.0), np.random.default_rng(0))
    assert abs(x.std() - 4.1 / 1.96) < 0.05
    assert np.isnan(noisy(np.array([np.nan]), np.random.default_rng(0))[0])


def test_deviations_code_consistent():
    from sim import fast, surgery as su
    from sim.binocular import GAZE9, normal_patient
    from sim.model import load_eye
    p = su.apply_plan(normal_patient(load_eye()), [("R", "LR", "recess", 12.5)])
    pk = fast.pack_patient(p)
    for right in (True, False):
        d1 = fast.deviations(*pk, right, np.array(GAZE9), np.zeros(6))
        d2, c = fast.deviations_code(*pk, right, np.array(GAZE9), np.zeros(6))
        assert np.array_equal(np.isnan(d1), np.isnan(d2)) and np.allclose(d1, d2, equal_nan=True)
        assert np.array_equal(c != 0, np.isnan(d2[:, 0]))
