"""校准（Robinson 型肌肉模型）：yaml 中的校准值是拟合最优解，读入方式正确，残差与校准记录一致。"""
import numpy as np
import pytest
import yaml
from scipy.optimize import least_squares

from sim.calibrate import residuals
from sim.model import PARAM_FILE, VARIANTS, load_eye

P = yaml.safe_load(PARAM_FILE.read_text())


def _x(variant):
    c = P[VARIANTS[variant]]["robinson"]
    return np.array([c["tissue_scale"], c["e_max_pct"], c["strength_scale"]])


@pytest.mark.parametrize("variant", ["L1", "L1prime"])
def test_yaml_values_are_fitted_optimum(variant):
    """从 yaml 值出发再拟合，参数不变（相对 1e-3 以内），说明 yaml 记录的就是最优解。"""
    base = load_eye(calibrated=False, variant=variant)
    x0 = _x(variant)
    r = least_squares(lambda x: residuals(tuple(x), base), x0, bounds=([0.1, 20.0, 0.2], [10.0, 200.0, 5.0]),
                      diff_step=1e-3, xtol=1e-10, ftol=1e-10)
    assert np.allclose(r.x, x0, rtol=2e-3)


def test_l1_residuals_match_record():
    """L1 的 9 个残差与校准结果一致（含超过 1 SD 的几项）。"""
    z = residuals(tuple(_x("L1")), load_eye(calibrated=False))
    expected = np.array([-1.23, -1.55, 2.56, 0.00, -0.21, 0.01, -1.44, -2.78, -4.15])
    assert np.allclose(z, expected, atol=0.02)


def test_load_eye_applies_calibration():
    for variant in ("L1", "L1prime"):
        raw, cal = load_eye(calibrated=False, variant=variant), load_eye(variant=variant)
        c = P[VARIANTS[variant]]["robinson"]
        assert np.allclose(cal.lam, raw.lam * c["strength_scale"])
        assert np.isclose(cal.kp_g, raw.kp_g * c["tissue_scale"]) and cal.e_max == c["e_max_pct"]
        assert cal.remove_ratio_IO == c["remove_ratio_IO"] and cal.remove_ratio_SO == c["remove_ratio_SO"]
    assert np.all(load_eye(variant="L1prime").pulley_k == 0)


@pytest.mark.parametrize("variant", ["L1", "L1prime"])
def test_remove_ratios_reproduce_targets(variant):
    """斜肌无剂量术式比例：重新拟合应回到 yaml 中的值；C4 网格术后均在成功阈值（< 4 PD）内。"""
    from sim.calibrate import fit_io_ratio, fit_so_ratio, io_myectomy_effects
    eye = load_eye(variant=variant)
    assert abs(fit_io_ratio(eye) - eye.remove_ratio_IO) < 1e-3
    assert abs(fit_so_ratio(eye) - eye.remove_ratio_SO) < 1e-3
    e = io_myectomy_effects(eye, eye.remove_ratio_IO)
    assert np.all(np.abs(e[:, 0] - e[:, 1]) < 4.0)


def test_clark_pulleys_and_reference_length():
    """直肌滑轮为 Clark 2000 实测值（按眼球半径缩放）；Robinson 参照长度 = 第一眼位路径长度。"""
    from sim.model import muscle_paths
    filip, clark = load_eye(calibrated=False, pulleys=False), load_eye(calibrated=False)
    k = filip.radius * 1e3 / 12.15
    assert np.allclose(clark.pulley[1], np.array([-3.0, -0.3, -14.2]) * 1e-3 * k)   # MR：[前, 上, 外]
    assert np.allclose(clark.pulley[4:], filip.pulley[4:])                         # 斜肌不变
    lc, _ = muscle_paths(clark, np.zeros(3))
    assert np.allclose(clark.l_opt, lc) and np.all(clark.l_tendon == 0)


def test_robinson_constants_from_literature():
    """Robinson 1975 附录常数原样读入。"""
    e = load_eye(calibrated=False)
    assert (e.rk, e.ra, e.re0, e.act0, e.rw) == (1.8, 6.24, -6.4, 4.0, 9.7)
    assert np.allclose(e.lam, [1.00, 1.04, 0.68, 0.95, 0.50, 0.47])
    assert (e.kp_g, e.k3_g, e.beta0) == (0.48, 1.56e-4, 7.5)
