"""解剖变异：眼轴长（杠杆臂）、肌肉被动刚度、直肌滑轮前后位置。

- 眼轴长 L（mm）：眼球半径（= 杠杆臂）r = r0 + 0.3 × (L − L_REF)。
  斜率取 Clark & Demer 2020 Am J Ophthalmol 216:186（PMC7434654）：杠杆臂随眼轴约 0.3 mm/mm。
  止点与滑轮随眼球等比例缩放（与 Clark 2000 按眼球大小归一化滑轮坐标的做法一致），起点（眶尖）固定。
- 被动刚度比例 s_p：肌肉被动力乘以 s_p。
- 直肌滑轮前后偏移 δ（mm，向前为正）：4 条直肌滑轮同时平移。Clark 2000 的前后方向分辨率为 ±2 mm。
每次变换后调整肌腱长度，使第一眼位的肌-腱单元长度不变（肌肉对自身解剖已适应）。
两眼取相同解剖。
"""
from dataclasses import dataclass

import numpy as np

from .model import muscle_paths

L_REF = 24.0         # 标准眼的眼轴长（mm）：模型眼球直径 24 mm
LEVER_SLOPE = 0.3    # 杠杆臂 / 眼轴（mm/mm），Clark & Demer 2020
RECTI_IDX = (0, 1, 2, 3)


@dataclass(frozen=True)
class Anatomy:
    axial_mm: float = L_REF
    passive_scale: float = 1.0
    pulley_ap_mm: float = 0.0

    def as_dict(self):
        return {"axial_mm": self.axial_mm, "passive_scale": self.passive_scale,
                "pulley_ap_mm": self.pulley_ap_mm}


STANDARD = Anatomy()


def apply(eye, anat):
    """把解剖变异作用到一只眼（通常为 load_eye() 的标准眼）上。"""
    l0, _ = muscle_paths(eye, np.zeros(3))
    r_new = eye.radius + LEVER_SLOPE * (anat.axial_mm - L_REF) * 1e-3
    k = r_new / eye.radius
    pulley = eye.pulley * k
    pulley[list(RECTI_IDX), 0] += anat.pulley_ap_mm * 1e-3
    out = eye.with_(radius=r_new, insertion=eye.insertion * k, pulley=pulley,
                    passive_scale=eye.passive_scale * anat.passive_scale)
    if np.any(np.linalg.norm(out.pulley, axis=1) <= r_new):
        raise ValueError("滑轮落入眼球内：解剖变异超出模型适用范围")
    l1, _ = muscle_paths(out, np.zeros(3))
    return out.with_(l_tendon=eye.l_tendon + (l1 - l0))
