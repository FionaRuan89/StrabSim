"""可移植查看器：把病例与模型数据算好，嵌入一个单文件 HTML（viz/viewer_template.html）。

生成的文件不依赖网络、Python 或任何安装，任何电脑用浏览器打开即可，可以直接发给合作者。
内容：全部病例的九方位（测量 / 真值 / 拟合，左右眼注视）、Hess 图（真值 / 拟合）、病例信息；
标准右眼在 7 × 7 个眼位下的肌肉几何；剂量-效应曲线。数据取 2 位小数。

注意：查看器中的“真值”来自病例的隐藏参数，是基准集作者视角的数据，不是拟合可见的输入。
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from viz.cases import load_record, true_patient
from sim import fast
from sim.benchmark import visible
from sim.model import MUSCLES, load_eye, rotmat
from viz import compute as C

# 类别色（固定顺序取用）；六条肌肉的颜色与 sim.model.MUSCLES 的顺序对应
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MUSCLE_COLOR = dict(zip(MUSCLES, CATEGORICAL[:6]))

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).resolve().parent / "viewer_template.html"
GEOM_GRID = tuple(range(-30, 31, 10))       # 几何图的眼位网格（度）


def _r(a, nd=2):
    """数组 -> 嵌套列表，NaN -> None，保留 nd 位小数。"""
    a = np.asarray(a, float)
    out = np.round(a, nd).tolist()

    def fix(x):
        if isinstance(x, list):
            return [fix(v) for v in x]
        return None if x != x else x
    return fix(out)


def _hess(patient):
    h = C.hess(patient)
    return {side: {k: _r(pos) for k, (_, pos) in d.items()} for side, d in h.items()}


class EyeTable:
    """去重的眼参数表（sim.fast.pack_eye 打包，12 位有效数字）：病人只存引用，减小文件体积。"""

    def __init__(self):
        self.eyes, self._key = [], {}

    def add(self, eye):
        g, s_ = fast.pack_eye(eye)
        rec = {"G": [[float(f"{v:.12g}") for v in row] for row in g], "S": [float(f"{v:.12g}") for v in s_]}
        k = json.dumps(rec)
        if k not in self._key:
            self._key[k] = len(self.eyes)
            self.eyes.append(rec)
        return self._key[k]

    def patient(self, p):
        """-> {R, L, Rn, Ln: 眼表下标, ratio: 切除 / 断腱保留比例}，供 viz/l1.js 使用。"""
        return {"R": self.add(p.eye["R"]), "L": self.add(p.eye["L"]), "Rn": self.add(p.normal["R"]),
                "Ln": self.add(p.normal["L"]),
                "ratio": {s: {"IO": float(p.eye[s].remove_ratio_IO), "SO": float(p.eye[s].remove_ratio_SO)}
                          for s in ("R", "L")}}


def case_data(cid, cases_dir=ROOT / "benchmark/cases", fits_dir=ROOT / "benchmark/fits", table=None):
    rec = load_record(cid, cases_dir)
    fit = json.loads((Path(fits_dir) / f"{cid}.json").read_text())
    vis = visible(rec)
    p_true = true_patient(rec)
    p_fit = C.fitted_patient(vis, fit)
    meas = np.array([[np.nan if x is None else x for x in row] for row in rec["measured"]["hv_pd"]], float)
    return {
        "id": cid, "cls": rec["class"], "sev": rec["severity"], "anat": rec["anatomy_index"],
        "fix": rec["fixing_eye"], "affected": rec.get("affected_eye"),
        "anatomy": rec["anatomy"], "pathology": rec["pathology"],
        "fit": {"names": fit["fit"]["names"], "best": _r(fit["fit"]["best"], 3),
                "cost": round(float(fit["fit"]["best_cost"]), 3)},
        "motility": rec["measured"]["motility"],
        "measured": _r(meas),
        "true": {f: _r(C.nine_gaze(p_true, f)) for f in ("R", "L")},
        "fitted": {f: _r(C.nine_gaze(p_fit, f)) for f in ("R", "L")},
        "hess": {"true": _hess(p_true), "fitted": _hess(p_fit)},
        "model": None if table is None else {"true": table.patient(p_true), "fitted": table.patient(p_fit)},
    }


def geometry_data():
    eye = load_eye()
    r = eye.radius * 1e3
    a = np.linspace(0, 2 * np.pi, 33)
    states = {}
    for h in GEOM_GRID:
        for v in GEOM_GRID:
            th = C.gaze_theta(h, v)
            lines = C.muscle_polylines(eye, th, n_arc=16)
            R = rotmat(th)
            st = {m: {"p": _r(d["points"], 2), "pu": _r(d["pulley"], 2), "in": _r(d["insertion"], 2)}
                  for m, d in lines.items()}
            st["_gaze"] = _r(np.array([[0, 0, 0], [r + 10, 0, 0]]) @ R.T)
            st["_limbus"] = _r(np.column_stack([np.full_like(a, np.sqrt(r ** 2 - 5.8 ** 2)), 5.8 * np.cos(a),
                                                5.8 * np.sin(a)]) @ R.T)
            states[f"{h},{v}"] = st
    return {"radius": round(eye.radius * 1e3, 3), "grid": list(GEOM_GRID), "muscles": list(MUSCLES),
            "pulley_k": _r(eye.pulley_k, 3),
            "colors": MUSCLE_COLOR, "states": states}


def dose_data():
    out = []
    for pn in C.dose_panels():
        out.append({"title": pn["title"], "ylabel": pn["ylabel"], "ref": pn["ref"],
                    "curves": [{"label": c["label"], "dose": _r(c["dose"]), "y": _r(c["y"])} for c in pn["curves"]]})
    return out


def _case_job(cid):
    table = EyeTable()
    c = case_data(cid, table=table)
    return c, table.eyes


def planning_config():
    """评估器用的剂量边界（sim/params/dose_bounds.yaml）：{肌肉: [[术式, [下界, 上界] 或 None], ...]}。"""
    import yaml

    raw = yaml.safe_load((ROOT / "sim/params/dose_bounds.yaml").read_text())
    bounds = {m: [[op, None if spec["dose"] is None else [float(v) for v in spec["dose"]]] for op, spec in raw[m].items()]
              for m in MUSCLES}
    return {"bounds": bounds}


def build(case_ids, out_path, progress=print, workers=1):
    """workers > 1 时用多进程并行计算各病例（C3 的不可达注视位求解较慢）。"""
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            results = list(_progress(pool.imap(_case_job, case_ids), progress))
    else:
        results = list(_progress(map(_case_job, case_ids), progress))
    table, cases = EyeTable(), []
    for c, eyes in results:                       # 合并各病例的眼参数表并重新编号
        if c["model"] is not None:
            for k in ("true", "fitted"):
                ref = c["model"][k]
                for side in ("R", "L", "Rn", "Ln"):
                    e = eyes[ref[side]]
                    key = json.dumps(e)
                    if key not in table._key:
                        table._key[key] = len(table.eyes)
                        table.eyes.append(e)
                    ref[side] = table._key[key]
        cases.append(c)
    l1_src = (Path(__file__).resolve().parent / "l1.js").read_text()
    data = {"generated": date.today().isoformat(), "freeze_tag": "L1-freeze-2026-11-27",
            "palette": {"cat": CATEGORICAL, "div": ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8292a"]},
            "planning": planning_config(), "eyes": table.eyes,
            "cases": cases, "geometry": geometry_data(), "dose": dose_data()}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.read_text().replace("/*__DATA__*/null", blob)
            .replace("/*__L1_JS__*/", l1_src.replace("</", "<\\/")))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path


def _progress(it, progress):
    for c, eyes in it:
        progress(c["id"])
        yield c, eyes
