"""病理算子：在正常病人基础上生成病变（只改实际参数，正常支配图保持正常）。

- 张力性集合偏移 tonic(deg)：双眼水平注视指令各加 deg/2（内转为正；> 0 内斜，< 0 外斜），
  经正常支配图转成神经支配，对应共同性水平斜视；力学正常时偏斜约等于 deg。
- 斜肌功能亢进：
  * 下斜肌亢进（C2 的 V 征、C4 的继发亢进）用 io_contracture(c)：下斜肌肌-腱单元缩短 c mm。
    若用“主动张力 × 增益”表示，需要增益 3–10，下斜肌的外转作用被同比放大，
    使常用剂量的内直肌后徙（5 mm）或下斜肌后徙（11 mm）后注视眼转不到内上方 25°；挛缩表示没有此问题，
    并且与 C3 的内直肌继发挛缩用同一算子，也符合“异常张力越大、切断后释放越多”的自分级解释（Elhusseiny 2020）。
  * 上斜肌亢进（C2 的 A 征）仍用 overaction("SO", g)：上斜肌肌腱很长，挛缩几乎不产生 A 征；增益表示下可达性正常。
- 神经麻痹 palsy(muscle, g)：该肌神经支配增益 g < 1（外展神经 → LR，滑车神经 → SO）。
- 继发挛缩 contracture(muscle, c)：该肌肌-腱单元缩短 c mm（与截除同一算子）。用于 C3 的同侧内直肌继发挛缩
  （仅降外直肌增益时第一眼位内斜最大约 12 PD，而单侧外展神经麻痹看远平均约 36 PD）。
"""
import numpy as np

from .binocular import Patient
from .model import MUSCLES


def _set(eye, field, muscle, value, add=False):
    """增益按乘法叠加（与施加顺序无关；若改为覆盖，先手术后病理会抹掉切除效果）。"""
    arr = getattr(eye, field).copy()
    i = MUSCLES.index(muscle)
    arr[i] = arr[i] + value if add else arr[i] * value
    return eye.with_(**{field: arr})


def tonic(patient, deg):
    eyes = {s: patient.eye[s].with_(tonic_verg=patient.eye[s].tonic_verg + np.radians(deg) / 2)
            for s in ("R", "L")}
    return Patient(eye=eyes, normal=patient.normal)


def overaction(patient, muscle, g, sides=("R", "L")):
    if muscle not in ("IO", "SO"):
        raise ValueError("功能亢进只用于斜肌")
    eyes = dict(patient.eye)
    for s in sides:
        eyes[s] = _set(eyes[s], "act_gain", muscle, g)
    return Patient(eye=eyes, normal=patient.normal)


def palsy(patient, side, muscle, g):
    eyes = dict(patient.eye)
    eyes[side] = _set(eyes[side], "act_gain", muscle, g)
    return Patient(eye=eyes, normal=patient.normal)


def contracture(patient, side, muscle, c_mm):
    """该肌肌-腱单元缩短 c mm（参照长度减 c；任何肌肉均可）。"""
    eyes = dict(patient.eye)
    e = eyes[side]
    lt = e.l_tendon.copy()
    lt[MUSCLES.index(muscle)] -= c_mm * 1e-3
    eyes[side] = e.with_(l_tendon=lt)
    return Patient(eye=eyes, normal=patient.normal)


def io_contracture(patient, c_mm, sides=("R", "L")):
    """下斜肌亢进：下斜肌挛缩 c mm（C2 V 征为双眼，C4 为患眼）。"""
    for s in sides:
        patient = contracture(patient, s, "IO", c_mm)
    return patient


def gains_ok(patient):
    return all(np.all(patient.eye[s].act_gain >= 0) for s in ("R", "L"))
