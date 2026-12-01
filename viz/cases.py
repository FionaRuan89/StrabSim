"""病例读取：拟合病人只由可见字段与拟合结果构造；真实病人只用于报告和验证。"""
import json
from pathlib import Path

from sim import anatomy as an
from sim.benchmark import visible
from sim.fit import affected_side, fitting_eye, make_patient
from sim.model import load_eye

ROOT = Path(__file__).resolve().parents[1]


def load_record(cid, cases_dir=ROOT / "benchmark/cases"):
    return json.loads((Path(cases_dir) / f"{cid}.json").read_text())


def fitted(cid, cases_dir=ROOT / "benchmark/cases", fits_dir=ROOT / "benchmark/fits"):
    """(可见字段记录, 拟合病人)。"""
    rec = visible(load_record(cid, cases_dir))
    fit = json.loads((Path(fits_dir) / f"{cid}.json").read_text())
    return rec, make_patient(rec["class"], fit["fit"]["best"], fitting_eye(rec), affected_side(rec))


def true_params(record):
    """病例记录中的真实病理参数，按 sim.fit.PARAMS 的顺序（C2 的 V 征上斜肌增益取 1，A 征下斜肌挛缩取 0）。"""
    p, cls = record["pathology"], record["class"]
    if cls == "C1":
        return [p["tonic_deg"]]
    if cls == "C2":
        return [p.get("IO_contracture_mm", 0.0), p.get("SO_gain", 1.0), p["tonic_deg"]]
    if cls == "C3":
        return [p["LR_gain"], p["MR_contracture_mm"]]
    if cls == "C4":
        return [p["SO_gain"], p["IO_contracture_mm"]]
    raise ValueError(cls)


def true_patient(record):
    """由完整病例记录重建真实病人（隐藏的解剖与病理参数）。只用于报告和验证。"""
    eye = an.apply(load_eye(variant=record.get("generator", "L1")), an.Anatomy(**record["anatomy"]))
    return make_patient(record["class"], true_params(record), eye, affected_side(record))
