"""虚拟病例基准集：解剖取样、严重程度目标、可复现性。"""
import json

import numpy as np
import pytest

from sim import benchmark as bm

ANATS = bm.anatomy_set()


def test_anatomy_set():
    assert len(ANATS) == 10 and ANATS[0] == bm.an.STANDARD
    ax = [a.axial_mm for a in ANATS[1:]]
    assert max(ax) == bm.HIGH_MYOPIA_MM
    assert all(0.7 <= a.passive_scale <= 1.4 and -2 <= a.pulley_ap_mm <= 2 for a in ANATS[1:])
    assert bm.anatomy_set() == ANATS                      # 固定种子可复现


@pytest.mark.parametrize("cls", bm.CLASSES)
@pytest.mark.parametrize("si", range(3))
def test_severity_targets_representative(cls, si):
    case = bm.build_case(cls, si, 0, ANATS[0])
    fi = 0 if case.fixing_eye == "R" else 1
    d = bm.fast.deviations9(case.patient)[fi]
    if cls == "C1":
        assert abs(abs(d[4, 0]) - bm.C1_H[si]) < 1e-6
    elif cls == "C2":
        assert abs(abs(d[1, 0] - d[7, 0]) - bm.C2_PATTERN[si]) < 1e-5 and abs(abs(d[4, 0]) - bm.C2_H) < 1e-5
    elif cls == "C3":
        assert abs(d[4, 0] - bm.C3_ET[si]) < 1e-6
    else:
        assert abs(d[4, 1] - bm.C4_RH[si]) < 1e-6
    assert not np.isnan(d[:, :2]).any()                   # 习惯注视眼九方位均可测


def test_record_reproducible():
    case = bm.build_case("C3", 1, 3, ANATS[3])
    a, b = bm.case_record(case, 123), bm.case_record(case, 123)
    assert json.dumps(a) == json.dumps(b)
    assert a["measured"]["hv_pd"] != bm.case_record(case, 124)["measured"]["hv_pd"]
