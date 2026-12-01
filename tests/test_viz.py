"""viz 包的测试：查看器的计算结果与 sim 一致，导出的单文件查看器可解析。"""
import json
from pathlib import Path

import numpy as np
import pytest

from sim.binocular import normal_patient
from sim.model import MUSCLES, load_eye, muscle_paths
from viz import compute as C

ROOT = Path(__file__).resolve().parents[1]


def _rec(cid):
    return json.loads((ROOT / "benchmark/cases" / f"{cid}.json").read_text())


def _polyline_length(pts):
    return np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))


@pytest.mark.parametrize("hv", [(0, 0), (0, 25), (25, 0), (-25, -25), (20, 30)])
def test_muscle_polylines_match_model(hv):
    """折线长度 = sim.model.muscle_paths 的路径长度（含主动滑轮与包绕），端点为起点与止点。"""
    eye = load_eye()
    th = C.gaze_theta(*hv)
    lines = C.muscle_polylines(eye, th, n_arc=400)
    length, _ = muscle_paths(eye, th)
    for i, m in enumerate(MUSCLES):
        pts = lines[m]["points"]
        assert np.allclose(pts[0], eye.origin[i] * 1e3)
        assert np.allclose(pts[-1], lines[m]["insertion"])
        assert _polyline_length(pts) == pytest.approx(length[i] * 1e3, rel=2e-5)


def test_muscle_polylines_pulley_moves_with_gaze():
    """直肌与下斜肌滑轮随眼位移动，上斜肌滑车不动。"""
    eye = load_eye()
    a, b = C.muscle_polylines(eye), C.muscle_polylines(eye, C.gaze_theta(0, 25))
    for m in ("LR", "MR", "SR", "IR", "IO"):
        assert np.linalg.norm(a[m]["pulley"] - b[m]["pulley"]) > 0.5
    assert np.allclose(a["SO"]["pulley"], b["SO"]["pulley"])


@pytest.mark.parametrize("cid", ["C1-severe-A3", "C2-moderate-A0", "C2-mild-A1", "C3-severe-A7", "C4-moderate-A9"])
def test_true_patient_reproduces_record(cid):
    rec = _rec(cid)
    p = C.true_patient(rec)
    for fix in ("R", "L"):
        ref = np.array([[np.nan if x is None else x for x in row] for row in rec["true"][f"dev_fix_{fix}"]], float)
        d = C.nine_gaze(p, fix)
        assert np.array_equal(np.isnan(ref), np.isnan(d))
        assert np.nanmax(np.abs(d - ref)) < 1e-3     # 记录取 4 位小数


def test_fitted_patient_matches_fit_cost_scale():
    """拟合病人的九方位与测量值之差在噪声量级（该例拟合 RMS 小于噪声，见基准集说明 §5）。"""
    rec = _rec("C2-severe-A0")
    fit = json.loads((ROOT / "benchmark/fits/C2-severe-A0.json").read_text())
    d = C.nine_gaze(C.fitted_patient(rec, fit), rec["fixing_eye"])[:, :2]
    meas = np.array(rec["measured"]["hv_pd"], float)
    assert np.sqrt(np.nanmean((d - meas) ** 2)) < 3.0


def test_hess_normal_is_identity():
    h = C.hess(normal_patient(load_eye()))
    for side in ("R", "L"):
        for key in ("center", "inner", "outer"):
            t, pos = h[side][key]
            assert np.allclose(t, pos, atol=1e-6)


def test_hess_targets_rings():
    t = C.hess_targets()
    assert len(t["inner"]) == 8 and len(t["outer"]) == 16
    assert np.allclose(np.max(np.abs(t["inner"]), axis=1), 15) and np.allclose(np.max(np.abs(t["outer"]), axis=1), 30)


def test_hess_signs():
    """外斜：非注视眼偏向颞侧（左眼向左、右眼向右）；右眼上斜视：右眼图偏高、左眼图偏低。"""
    xt = C.true_patient(_rec("C1-moderate-A0"))           # 外斜 35Δ
    h = C.hess(xt)
    assert h["L"]["center"][1][0, 0] < -15 and h["R"]["center"][1][0, 0] > 15
    rh = C.true_patient(_rec("C4-severe-A0"))             # 右眼上斜视 10Δ
    h = C.hess(rh)
    assert h["R"]["center"][1][0, 1] > 3 and h["L"]["center"][1][0, 1] < -3
    # 与偏斜的精确换算
    d = C.deviations(rh, "L", [(0.0, 0.0)])[0]
    assert h["R"]["center"][1][0, 1] == pytest.approx(np.degrees(np.arctan(d[1] / 100)), abs=1e-9)


def test_export_viewer(tmp_path):
    """可移植查看器：单文件、无外部资源、内嵌数据可解析且与 compute 一致。"""
    import re
    from viz.export import build
    out = build(["C4-moderate-A3"], tmp_path / "v.html", progress=lambda c: None)
    html = out.read_text()
    assert not re.search(r'(src|href)="https?://', html)            # 离线可用：不引用外部资源
    blob = html[html.index("const DATA = ") + len("const DATA = "):html.index(";\n(function")]
    data = json.loads(blob.replace("<\\/", "</"))
    c = data["cases"][0]
    assert c["id"] == "C4-moderate-A3" and len(c["measured"]) == 9
    ref = C.nine_gaze(C.true_patient(_rec("C4-moderate-A3")), "L")
    assert np.allclose(np.array(c["true"]["L"], float), ref, atol=0.006)
    assert set(c["hess"]["true"]) == {"R", "L"} and len(c["hess"]["fitted"]["R"]["outer"]) == 16
    assert len(data["geometry"]["states"]) == len(data["geometry"]["grid"]) ** 2
    assert [len(p["curves"]) for p in data["dose"]] == [3, 3, 2]


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="需要 node")
def test_l1_js_matches_python(tmp_path):
    """viz/l1.js（查看器内的评估器）与 sim.fast 一致：术前术后、左右眼注视、含不可达注视位。"""
    import subprocess

    from viz.cases import fitted
    from sim import fast
    from sim.surgery import apply_plan
    from viz.export import EyeTable
    plans = {"C3-severe-A0": [("R", "MR", "recess", 6.0), ("R", "LR", "resect", 8.0)],
             "C2-severe-A0": [("R", "IO", "recess", 10.0), ("L", "IO", "remove", None), ("R", "SO", "resect", 6.0)]}
    jobs, ref = [], []
    gz = C.GAZE9_DEG.tolist()
    for cid, plan in plans.items():
        _, p = fitted(cid)
        t = EyeTable()
        ref_p = t.patient(p)
        P = {k: t.eyes[ref_p[s]][x] for s, (k, x) in
             {"R": ("GR", "G"), "Rn": ("GRn", "G"), "L": ("GL", "G"), "Ln": ("GLn", "G")}.items()}
        P.update({k: t.eyes[ref_p[s]]["S"] for s, k in (("R", "SR"), ("L", "SL"), ("Rn", "SRn"), ("Ln", "SLn"))})
        P["ratio"] = ref_p["ratio"]
        jobs.append({"P": P, "plan": [list(x) for x in plan]})
        q = apply_plan(p, plan)
        for f in ("R", "L"):
            ref.append(fast.deviations(*fast.pack_patient(q), f == "R", np.radians(C.GAZE9_DEG), np.zeros(6)))
    (tmp_path / "in.json").write_text(json.dumps({"jobs": jobs, "gz": gz}))
    js = ("const L1=require(process.argv[2]);const D=JSON.parse(require('fs').readFileSync(process.argv[3]));"
          "const o=[];for(const j of D.jobs){const Q=L1.applyPlan(j.P,j.plan);for(const f of ['R','L'])"
          "o.push(L1.deviations(Q,f,D.gz).map(r=>r.map(x=>isNaN(x)?null:x)));}console.log(JSON.stringify(o));")
    (tmp_path / "run.js").write_text(js)
    out = subprocess.run(["node", str(tmp_path / "run.js"), str(ROOT / "viz/l1.js"), str(tmp_path / "in.json")],
                         capture_output=True, text=True, check=True).stdout
    got = np.array(json.loads(out), dtype=float)
    ref = np.array(ref)
    assert np.array_equal(np.isnan(got), np.isnan(ref)) and np.isnan(ref).any()
    assert np.nanmax(np.abs(got - ref)) < 1e-6          # 眼参数取 12 位有效数字
