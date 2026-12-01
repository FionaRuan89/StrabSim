"""拟合模块（sim/fit.py）：病人构造、患眼与眼轴处理、缺失数据、目标函数在真值处为最小。"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sim import fit
from sim.model import load_eye

CASES = Path(__file__).resolve().parent.parent / "benchmark" / "cases"
EYE = load_eye()


def _rec(case_id):
    return json.loads((CASES / f"{case_id}.json").read_text())


def _noisefree(rec):
    r = copy.deepcopy(rec)
    r["measured"]["hv_pd"] = r["true"]["dev_fix_" + r["fixing_eye"]]
    r["measured"]["hv_pd"] = [[v[0], v[1]] if v[0] is not None else [None, None] for v in r["measured"]["hv_pd"]]
    return r


def _objective(rec, use_motility=False):
    return fit.Objective(rec["class"], fit.fitting_eye(rec, EYE), rec["fixing_eye"],
                         np.array(rec["measured"]["hv_pd"], dtype=float), rec["measured"].get("motility") or {},
                         use_motility, side=fit.affected_side(rec))



def test_affected_side_required_for_unilateral():
    rec = _rec("C3-mild-A0")
    assert fit.affected_side(rec) == "R"
    for bad in (None, "X", "r"):
        r = copy.deepcopy(rec); r["affected_eye"] = bad
        with pytest.raises(ValueError):
            fit.affected_side(r)
    r = copy.deepcopy(rec); r.pop("affected_eye")
    with pytest.raises(ValueError):
        fit.affected_side(r)
    assert fit.affected_side(_rec("C1-mild-A0")) == "R"     # 双眼病变：不使用


def test_fitting_eye_axial_fallback():
    rec = _rec("C1-mild-A1")
    e = fit.fitting_eye(rec, EYE)
    assert not np.isclose(e.radius, EYE.radius)              # 非标准眼轴已应用
    for drop in ("axial", "anatomy"):
        r = copy.deepcopy(rec)
        if drop == "axial":
            r["anatomy"].pop("axial_mm")
        else:
            r.pop("anatomy")
        assert fit.fitting_eye(r, EYE) is EYE


@pytest.mark.parametrize("case_id", ["C1-moderate-A0", "C2-moderate-A0", "C3-moderate-A0",
                                     "C4-moderate-A0"])
def test_objective_zero_at_truth_noisefree(case_id):
    """无噪声测量 + 标准解剖（A0；A 征只出现在奇数号非标准解剖，那里有解剖失配，故不在此列）：
    真值参数处偏斜项为 0，附近更大。"""
    rec = _noisefree(_rec(case_id))
    rec["measured"]["motility"] = None
    obj = _objective(rec)
    names = [b[0] for b in fit.PARAMS[rec["class"]]]
    path = rec["pathology"]
    defaults = {"IO_contracture_mm": 0.0, "SO_gain": 1.0}
    x = np.array([path.get(n, defaults.get(n)) for n in names], float)
    u = (x - obj.lo) / (obj.hi - obj.lo)
    c0 = obj(u)
    assert c0 < 1e-6
    for k in range(len(u)):
        du = np.zeros_like(u); du[k] = 0.02
        assert obj(u + du) > c0 and obj(u - du) > c0


def test_missing_measurements_handled():
    rec = _rec("C3-mild-A0")
    r = copy.deepcopy(rec)
    r["measured"]["motility"]["L"] = None                     # 某眼评分整体缺失
    r["measured"]["motility"]["R"].pop("LR", None)            # 某条肌肉缺失
    r["measured"]["hv_pd"][0] = [None, None]                  # 某注视位缺失
    obj = fit.Objective(r["class"], fit.fitting_eye(r, EYE), r["fixing_eye"],
                        np.array(r["measured"]["hv_pd"], dtype=float), r["measured"]["motility"], True,
                        side=fit.affected_side(r))
    assert np.isfinite(obj(np.full(len(fit.PARAMS["C3"]), 0.5)))


def test_objective_rejects_bad_input():
    rec = _rec("C1-mild-A0")
    hv = np.array(rec["measured"]["hv_pd"], dtype=float)
    with pytest.raises(ValueError):
        fit.Objective("C1", EYE, "l", hv, {}, False)
    with pytest.raises(ValueError):
        fit.Objective("C1", EYE, "R", np.full((9, 2), np.nan), {}, False)


def test_case_seed_deterministic():
    assert fit.case_seed("C2-mild-A3") == fit.case_seed("C2-mild-A3") != fit.case_seed("C2-mild-A4")


def _independent_cost(rec, x, side, use_motility):
    """目标函数的独立实现：全病例共用一个 σ（按测量绝对值的中位数分档），缺失点 / 缺失评分跳过。"""
    from sim import fast
    from sim.measure import motility_scores, noise_sigma
    eye = fit.fitting_eye(rec, EYE)
    meas = np.array([[np.nan if v is None else v for v in row] for row in rec["measured"]["hv_pd"]], float)
    sigma = float(noise_sigma(np.nanmedian(np.abs(meas))))
    p = fit.make_patient(rec["class"], np.asarray(x, float), eye, side)
    sim = fast.deviations9(p)[0 if rec["fixing_eye"] == "R" else 1][:, :2]
    ok = ~np.isnan(meas)
    r = (sim - meas)[ok] / sigma
    cost = float(np.sum(np.where(np.isnan(r), 0.0, r) ** 2) + fit.NAN_PENALTY * np.isnan(r).sum())
    if use_motility:
        s = motility_scores(p)
        mm = rec["measured"].get("motility") or {}
        for e in s:
            for m in s[e]:
                mv = (mm.get(e) or {}).get(m)
                if s[e][m] is not None and mv is not None:
                    cost += (s[e][m] - mv) ** 2
    return cost, sigma


@pytest.mark.parametrize("case_id,mutate", [
    ("C3-mild-A0", None), ("C1-severe-A0", None), ("C4-moderate-A3", None),
    ("C3-mild-A0", "motility_eye_none"), ("C3-mild-A0", "hv_partial_none")])
def test_objective_matches_independent_implementation(case_id, mutate):
    """含评分项、共用 σ、缺失数据：Objective 与独立实现的代价一致（不只是有限）。"""
    rec = copy.deepcopy(_rec(case_id))
    if mutate == "motility_eye_none":
        rec["measured"]["motility"]["L"] = None
        rec["measured"]["motility"]["R"].pop("SR")
    elif mutate == "hv_partial_none":
        rec["measured"]["hv_pd"][2] = [None, None]
        rec["measured"]["hv_pd"][5][1] = None
    obj = _objective(rec, use_motility=True)
    u = np.full(len(fit.PARAMS[rec["class"]]), 0.37)
    want, sigma = _independent_cost(rec, obj.to_raw(u), fit.affected_side(rec), True)
    assert np.isclose(obj.sigma, sigma)
    assert np.isclose(obj(u), want, rtol=1e-10, atol=1e-10)
    obj_nm = _objective(rec, use_motility=False)
    assert obj(u) >= obj_nm(u)
    if rec["class"] == "C3":                      # C3 该点的外转评分与测量不同：评分项确实计入
        assert obj(u) > obj_nm(u)


def test_sigma_shared_not_pointwise():
    """σ 全病例共用：测量值跨过 20Δ 的点与其他点权重相同（回归测试）。"""
    rec = _rec("C1-mild-A0")
    obj = _objective(rec)
    meas = np.array([[np.nan if v is None else v for v in row] for row in rec["measured"]["hv_pd"]], float)
    from sim.measure import noise_sigma
    assert obj.sigma == float(noise_sigma(np.nanmedian(np.abs(meas))))
    assert np.ndim(obj.sigma) == 0


@pytest.mark.parametrize("cls,x", [("C3", [0.4, 6.0]), ("C4", [0.5, 4.5])])
def test_left_affected_eye_round_trip(cls, x):
    """患眼为左眼：用左眼病例的无噪声测量，真值处代价为 0；错标成右眼时代价明显增大。"""
    from sim import fast
    p = fit.make_patient(cls, np.array(x), EYE, "L")
    dev = fast.deviations9(p)[0][:, :2]                  # 右眼（健眼）注视
    rec = {"case_id": "L-test", "class": cls, "affected_eye": "L", "fixing_eye": "R",
           "anatomy": {"axial_mm": 24.0}, "measured": {"hv_pd": dev.tolist(), "motility": None}}
    obj = _objective(rec)
    u = (np.array(x) - obj.lo) / (obj.hi - obj.lo)
    assert obj(u) < 1e-12
    rec_wrong = dict(rec, affected_eye="R")
    assert _objective(rec_wrong)(u) > 10.0
