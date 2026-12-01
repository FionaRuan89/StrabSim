"""补充测试：信息隔离、已存病例文件可复现、输入校验。"""
import json
from pathlib import Path

import numpy as np
import pytest

from sim import benchmark as bm
from sim.binocular import normal_patient
from sim.fit import Objective, affected_side, fit_case, fitting_eye
from sim.model import load_eye

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "benchmark"


def _rec(name, d="cases"):
    return json.loads((CASES / d / f"{name}.json").read_text())


# ---------- 已存病例文件可由当前代码逐字节复现（不只是同一进程内两次一致） ----------
@pytest.mark.parametrize("variant,cls,si,ai", [("L1", "C3", 2, 5), ("L1", "C2", 0, 7), ("L1prime", "C4", 1, 0)])
def test_stored_case_file_reproduced(variant, cls, si, ai):
    anat = bm.anatomy_set()[ai]
    case = bm.build_case(cls, si, ai, anat, load_eye(variant=variant))
    k = (bm.CLASSES.index(cls) * 3 + si) * bm.N_ANAT + ai          # 与 generate() 的种子公式一致（L1′ 与 L1 配对）
    rec = bm.case_record(case, bm.SEED + 1000 + k)
    rec["generator"] = variant
    d = "cases" if variant == "L1" else "cases_L1prime"
    assert json.dumps(rec, ensure_ascii=False, indent=1) == (CASES / d / f"{case.case_id}.json").read_text()


# ---------- 信息隔离：算法只看 visible(rec) ----------
HIDDEN = ("severity", "anatomy_index", "representative", "pathology", "true", "noise_seed", "generator")


def test_visible_hides_truth():
    rec = _rec("C3-severe-A5")
    v = bm.visible(rec)
    assert set(v) == set(bm.VISIBLE_FIELDS) | {"anatomy"}               # 白名单本身（新增字段须显式列出）
    assert not any(k in v for k in HIDDEN)
    assert set(v["anatomy"]) == {"axial_mm"}
    v["measured"]["hv_pd"][0][0] = 999.0                             # 深拷贝：不改原记录
    assert rec["measured"]["hv_pd"][0][0] != 999.0


def test_stored_best_cost_from_visible_fields_only():
    """拟合目标函数只用可见字段：在已存最优点上，用 visible(rec) 重算的代价等于存档的 best_cost。"""
    rec = bm.visible(_rec("C3-severe-A5"))
    fit = json.loads((CASES / "fits" / "C3-severe-A5.json").read_text())["fit"]
    obj = Objective(rec["class"], fitting_eye(rec), rec["fixing_eye"],
                    np.array(rec["measured"]["hv_pd"], dtype=float), rec["measured"]["motility"],
                    side=affected_side(rec))
    u = (np.array(fit["best"]) - obj.lo) / (obj.hi - obj.lo)
    assert abs(obj(u) - fit["best_cost"]) < 1e-9 * max(1.0, fit["best_cost"])


def test_fit_case_same_on_visible_record():
    full = _rec("C1-mild-A3")
    a = fit_case(full, n_starts=1, max_evals=40)
    b = fit_case(bm.visible(full), n_starts=1, max_evals=40)
    assert a == b


# ---------- 转动不足量：第一眼位不可达 → NaN；结果码 2 → 0；fix 校验 ----------
# ---------- 输入校验 ----------
@pytest.mark.parametrize("axial", [float("nan"), 10.0, 40.0])
def test_fitting_eye_rejects_bad_axial(axial):
    with pytest.raises(ValueError):
        fitting_eye({"anatomy": {"axial_mm": axial}})


def test_fitting_eye_accepts_benchmark_range():
    base = load_eye()
    r = [fitting_eye({"anatomy": {"axial_mm": ax}}, base).radius for ax in (21.0, 24.0, 28.0)]
    assert r[0] < r[1] < r[2] and abs(r[1] - base.radius) < 1e-12        # 眼轴越长半径越大；24 mm 为标准眼


def test_fitting_eye_rejects_non_numeric_axial():
    with pytest.raises(ValueError):
        fitting_eye({"anatomy": {"axial_mm": "24"}})


def test_duction_reach_nan_when_normal_eye_unsolvable():
    """正常眼反问题无解时两版都返回 NaN。"""
    from sim import pathology as pa
    from sim.measure import duction_reach, duction_reach_fast
    n = normal_patient(load_eye())
    bad = pa.contracture(pa.palsy(n, "R", "LR", 0.0), "R", "MR", 5.0).eye["R"]   # 作 eye_normal：第一眼位反问题无解
    for m in ("LR", "IO"):
        assert np.isnan(duction_reach(n.eye["R"], bad, m))
        assert np.isnan(duction_reach_fast(n.eye["R"], bad, m))
