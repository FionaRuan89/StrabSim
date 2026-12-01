"""手术算子：输入一只眼的参数，返回术后参数（不修改原对象）。剂量单位 mm。

定义
- 后徙 recess(d)：止点沿肌肉走行方向的大圆往回移 d mm（巩膜表面弧长，与临床“从原止点量起”一致）。
  大圆所在平面经过眼球中心、止点和滑轮（第一眼位的切点也在此平面内），止点向滑轮一侧转动 d / R。
  后徙量超过包绕弧长时，止点越过切点，肌肉不再包绕眼球，力矩臂随之变短。
  适用于 4 条直肌和下斜肌。
- 截除 / 折叠 resect(d)：肌-腱单元缩短 d mm（l_tendon 减 d）。适用于 4 条直肌；上斜肌折叠同此定义。
- 无剂量术式 remove()：下斜肌部分切除、上斜肌断腱，该肌总张力（主动 + 被动）× 保留比例。
  衰减比例是校准参数（目标 Elhusseiny 2020 与 Sun 2021），
  存于眼参数 remove_ratio_IO / remove_ratio_SO，由 load_eye 按模型变体从 yaml 读入。
"""
import numpy as np

from .model import MUSCLES

RECTI = ("LR", "MR", "SR", "IR")
RECESSABLE = RECTI + ("IO",)
SHORTENABLE = RECTI + ("SO",)
REMOVABLE = ("IO", "SO")


def _idx(muscle):
    return MUSCLES.index(muscle)


def recess(eye, muscle, d_mm):
    if muscle not in RECESSABLE:
        raise ValueError(f"{muscle} 不支持后徙")
    i = _idx(muscle)
    ins, pu = eye.insertion[i], eye.pulley[i]
    axis = np.cross(ins, pu)
    axis /= np.linalg.norm(axis)
    phi = d_mm * 1e-3 / eye.radius
    # Rodrigues：绕 axis 转 phi，止点向滑轮一侧移动
    new = (ins * np.cos(phi) + np.cross(axis, ins) * np.sin(phi)
           + axis * (axis @ ins) * (1 - np.cos(phi)))
    insertion = eye.insertion.copy()
    insertion[i] = new
    return eye.with_(insertion=insertion)


def resect(eye, muscle, d_mm):
    if muscle not in SHORTENABLE:
        raise ValueError(f"{muscle} 不支持截除/折叠")
    l_tendon = eye.l_tendon.copy()
    l_tendon[_idx(muscle)] -= d_mm * 1e-3
    return eye.with_(l_tendon=l_tendon)


def remove(eye, muscle, ratio=None):
    """无剂量术式（下斜肌部分切除、上斜肌断腱）：该肌总张力（主动 + 被动）× 保留比例。
    肌肉被切断后，主动与被动张力都不再传到眼球（残留部分代表
    纤维再附着 / 瘢痕），这也是 Elhusseiny 2020 对自分级的解释。ratio 缺省时取该眼参数中的校准值。"""
    if muscle not in REMOVABLE:
        raise ValueError(f"{muscle} 不支持无剂量切除/断腱")
    if ratio is None:
        ratio = eye.remove_ratio_IO if muscle == "IO" else eye.remove_ratio_SO
    lam = eye.lam.copy()
    lam[_idx(muscle)] *= ratio
    return eye.with_(lam=lam)


OPS = {"recess": recess, "resect": resect, "remove": remove}


MAX_DOSE_MM = 25.0   # 物理上限（远超剂量边界），只用于拒绝明显错误的输入；临床边界见 params/dose_bounds.yaml


ALLOWED = {"recess": RECESSABLE, "resect": SHORTENABLE, "remove": REMOVABLE}


def check_plan(plan):
    """检查方案格式（ValueError）：眼、肌肉、术式合法且该肌支持该术式；有剂量术式的剂量为实数（非 bool）、
    有限且在 (0, MAX_DOSE_MM] 内；无剂量术式的剂量必须为 None；同一条肌肉只做一种术式。
    注意：apply_plan 作用于术前病人；对术后病人再次调用会叠加（例如两次 remove 的保留比例相乘）。"""
    seen = set()
    for item in plan:
        if len(item) != 4:
            raise ValueError(f"方案项应为 (眼, 肌肉, 术式, 剂量)：{item!r}")
        side, muscle, op, dose = item
        if side not in ("R", "L") or muscle not in MUSCLES or op not in OPS or muscle not in ALLOWED[op]:
            raise ValueError(f"非法方案项：{item!r}")
        if (side, muscle) in seen:
            raise ValueError(f"同一条肌肉不能叠加多个术式：{side} {muscle}")
        seen.add((side, muscle))
        if op == "remove":
            if dose is not None:
                raise ValueError(f"无剂量术式不应给剂量：{item!r}")
        elif (isinstance(dose, (bool, np.bool_)) or not isinstance(dose, (int, float, np.integer, np.floating))
              or not np.isfinite(dose) or not 0 < dose <= MAX_DOSE_MM):
            raise ValueError(f"剂量非法：{item!r}")


def apply_plan(patient, plan):
    """plan：[(眼 'R'/'L', 肌肉, 术式, 剂量 mm 或 None), ...] -> 术后病人（正常支配图不变）。"""
    from .binocular import Patient
    check_plan(plan)
    eyes = dict(patient.eye)
    for side, muscle, op, dose in plan:
        eyes[side] = OPS[op](eyes[side], muscle) if op == "remove" else OPS[op](eyes[side], muscle, dose)
    return Patient(eye=eyes, normal=patient.normal)
