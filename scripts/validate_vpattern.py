"""外部验证 B：V 征外斜（结果写入 validation/vpattern/）。

用法：python scripts/validate_vpattern.py simulate | analyze
派生文件不含日期；validation/ 不纳入版本库。
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim import anatomy as an, pathology as pa, surgery as su  # noqa: E402
from sim.benchmark import _pattern, _primary, _tonic_for, anatomy_set  # noqa: E402
from sim.binocular import normal_patient  # noqa: E402
from sim.model import load_eye  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from validate_ixt1 import TABLE_ANGLE, TABLE_LR  # noqa: E402

OUT = ROOT / "validation/vpattern"
C_MAX = 25.0
VARIANTS = ["base", "io_remove", "io8", "io14", "mr_split", "fixL"] + [f"anat{i}" for i in range(10)]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def load_cohort():
    d = pd.read_excel(ROOT / "data/raw/zenodo_vpattern/vpattern.xlsx").iloc[1:56]
    d = d[num(d["one tendon vertical transposition (1=yes, 0=no)"]) == 0]
    dx = "Diagnosis (1=decompensated intermittent, 2= congenital pulley heterotopy, 3=Spontaneous consecutive)"
    c = pd.DataFrame({
        "pt": num(d["Patient number"]).astype(int).to_numpy(),
        "dx": num(d[dx]).to_numpy(),
        "io": num(d["IOc (1=yes, 0=no)"]).to_numpy().astype(int),
        "lr_total": num(d["LR recession (total mm)"]).to_numpy(),
        "mr_total": num(d["MR resection/plication (total mm)"]).fillna(0).to_numpy(),
        "reop": (num(d["Further treatment (1=surgery, 2= prisms, 3=overminus)"]) == 1).to_numpy(),
    })
    # 数据：外斜为正 -> 模型：内斜为正
    for tag, cols in {"pre": ("PD distance center (HOR)", "PD distance Up (HOR)", "PD distance Down (HOR)"),
                      "first": ("PD distance center (HOR).1", "PD distance Up (HOR).1", "PD distance Down (HOR).1"),
                      "last": ("Unnamed: 68", "Unnamed: 88", "Unnamed: 95")}.items():
        h, up, dn = (-num(d[x]).to_numpy() for x in cols)
        c[f"H_{tag}"], c[f"P_{tag}"] = h, up - dn
    c.loc[c.reop, ["H_last", "P_last"]] = np.nan
    return c.reset_index(drop=True)


def preop(eye, h, p, fix):
    n = normal_patient(eye)

    def with_c(cc):
        q = pa.io_contracture(n, cc)
        return pa.tonic(q, _tonic_for(q, fix, h))

    f = lambda cc: _pattern(with_c(cc), fix) - p  # noqa: E731
    if f(0.0) <= 0:            # 术前 V 征不超过 c = 0 时的值
        return with_c(0.0), 0.0
    if f(C_MAX) > 0:
        raise ValueError("无法复现")
    cc = brentq(f, 0.0, C_MAX, xtol=1e-6)
    return with_c(cc), cc


def plan_of(r, variant):
    fix = "L" if variant == "fixL" else "R"
    other = "R" if fix == "L" else "L"
    plan = [(s, "LR", "recess", r.lr_total / 2) for s in ("R", "L")]
    if r.mr_total > 0:
        if variant == "mr_split":
            plan += [(s, "MR", "resect", r.mr_total / 2) for s in ("R", "L")]
        else:
            plan.append((other, "MR", "resect", float(r.mr_total)))
    if r.io:
        if variant == "io_remove":
            plan += [(s, "IO", "remove", None) for s in ("R", "L")]
        else:
            d = {"io8": 8.0, "io14": 14.0}.get(variant, 10.0)
            plan += [(s, "IO", "recess", d) for s in ("R", "L")]
    return plan, fix


def _run(variant):
    c = load_cohort()
    base = load_eye()
    eye = an.apply(base, anatomy_set()[int(variant[4:])]) if variant.startswith("anat") else base
    rows = []
    for r in c.itertuples():
        plan, fix = plan_of(r, variant)
        try:
            pre, cc = preop(eye, r.H_pre, r.P_pre, fix)
            post = su.apply_plan(pre, plan)
            rows.append((cc, _primary(post, fix, 0), _pattern(post, fix)))
        except Exception as e:    # 记 NaN，报告例数
            rows.append((np.nan, np.nan, np.nan))
            print(variant, r.pt, type(e).__name__, e, flush=True)
    return variant, rows


def simulate():
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    c = load_cohort()
    with Pool(min(len(VARIANTS), int(os.environ.get("NCPUS", 4)))) as pool:
        for v, rows in pool.imap_unordered(_run, VARIANTS):
            a = np.array(rows, float)
            c[f"c_{v}"], c[f"H_{v}"], c[f"P_{v}"] = a[:, 0], a[:, 1], a[:, 2]
            print(v, "NaN:", int(np.isnan(a[:, 1]).sum()), flush=True)
    c.to_csv(OUT / "predictions.csv", index=False)


def table_pred(r):
    lr = r.lr_total / 2
    xs, ys = np.array(TABLE_LR), np.array(TABLE_ANGLE, float)
    ux = np.unique(xs)
    uy = np.array([ys[xs == x].mean() for x in ux])
    if lr > ux[-1]:
        a = uy[-1] + (lr - ux[-1]) * (uy[-1] - uy[-2]) / (ux[-1] - ux[-2])
    elif lr < ux[0]:
        a = uy[0] + (lr - ux[0]) * (uy[1] - uy[0]) / (ux[1] - ux[0])
    else:
        a = np.interp(lr, ux, uy)
    return r.H_pre + a


def loo_const(y):
    s, n = np.nansum(y), np.isfinite(y).sum()
    return (s - y) / (n - 1)


def stats(p, y, n_boot=2000, seed=1):
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    mae = np.abs(p - y).mean()
    bias = (p - y).mean()
    bm = np.percentile([np.abs(p[i] - y[i]).mean() for i in idx], [2.5, 97.5])
    bb = np.percentile([(p[i] - y[i]).mean() for i in idx], [2.5, 97.5])
    sl = np.polyfit(p, y, 1)[0] if np.ptp(p) > 0 else np.nan
    return f"n={len(y):2d}  MAE {mae:5.2f} [{bm[0]:5.2f},{bm[1]:5.2f}]  偏差 {bias:+6.2f} [{bb[0]:+6.2f},{bb[1]:+6.2f}]  斜率 {sl:5.2f}"


def analyze():
    c = pd.read_csv(OUT / "predictions.csv")
    c["H_table"] = [table_pred(r) for r in c.itertuples()]
    anat = [f"anat{i}" for i in range(10)]
    c["H_anatmean"], c["P_anatmean"] = c[[f"H_{a}" for a in anat]].mean(1), c[[f"P_{a}" for a in anat]].mean(1)
    L = []
    P = L.append
    P(f"纳入 {len(c)} 例（下斜肌减弱 {int(c.io.sum())}，无垂直手术 {int((c.io == 0).sum())}；加内直肌 {int((c.mr_total > 0).sum())}；"
      f"Dx=2 {int((c.dx == 2).sum())}；末次随访前再手术 {int(c.reop.sum())}）")
    P(f"术前：第一眼位 H 中位 {c.H_pre.median():.0f}Δ（{c.H_pre.min():.0f} 至 {c.H_pre.max():.0f}）；"
      f"V 征 P 中位 {c.P_pre.median():.0f}Δ（{c.P_pre.min():.0f} 至 {c.P_pre.max():.0f}）")
    P(f"拟合的下斜肌挛缩 c：中位 {c.c_base.median():.1f} mm（{c.c_base.min():.1f}–{c.c_base.max():.1f}），c=0 的病例 {int((c.c_base == 0).sum())}；"
      f"主模型无法复现 {int(c.H_base.isna().sum())} 例")
    groups = (("全体", np.ones(len(c), bool)), ("下斜肌减弱", (c.io == 1).to_numpy()), ("无垂直手术", (c.io == 0).to_numpy()))
    for tp in ("first", "last"):
        yH, yP = c[f"H_{tp}"].to_numpy(), c[f"P_{tp}"].to_numpy()
        P("")
        P(f"===== 结局：{'第一次术后检查（主要）' if tp == 'first' else '末次随访（次要）'}")
        P(f"观测：H 中位 {np.nanmedian(yH):.1f}，P 中位 {np.nanmedian(yP):.1f}（下斜肌减弱组 {np.nanmedian(yP[c.io == 1]):.1f}，"
          f"无垂直手术组 {np.nanmedian(yP[c.io == 0]):.1f}）")
        P("-- 第一眼位水平偏斜 H")
        for g, m in groups:
            for lab, p in (("L1", c.H_base), ("剂量表", c.H_table), ("常数(LOO)", loo_const(np.where(m, yH, np.nan)))):
                P(f"  {g:6s} {lab:9s} {stats(np.asarray(p, float)[m], yH[m])}")
        P("-- V 征幅度 P（上 − 下，内斜为正；V 征 < 0）")
        for g, m in groups:
            for lab, p in (("L1", c.P_base), ("不变", c.P_pre), ("常数(LOO)", loo_const(np.where(m, yP, np.nan)))):
                P(f"  {g:6s} {lab:9s} {stats(np.asarray(p, float)[m], yP[m])}")
            dp_mod, dp_obs = (c.P_base - c.P_pre).to_numpy()[m], (yP - c.P_pre.to_numpy())[m]
            ok = np.isfinite(dp_mod) & np.isfinite(dp_obs)
            P(f"  {g:6s} V 征变化量（术后 − 术前）：模型均值 {dp_mod[ok].mean():+.2f}，观测均值 {dp_obs[ok].mean():+.2f}（n={ok.sum()}）")
        P("-- 敏感性（L1 主模型之外的变体；H 与 P 的 MAE / 偏差，全体与下斜肌减弱组）")
        for v in ("io_remove", "io8", "io14", "mr_split", "fixL", "anatmean"):
            ph, pp = c[f"H_{v}"].to_numpy(), c[f"P_{v}"].to_numpy()
            P(f"  {v:9s} H 全体 {stats(ph, yH)} | P 下斜肌减弱 {stats(pp[c.io == 1], yP[c.io == 1])}")
        m = (c.dx != 2).to_numpy()
        P(f"  去掉Dx=2  H 全体 {stats(c.H_base.to_numpy()[m], yH[m])} | P 全体 {stats(c.P_base.to_numpy()[m], yP[m])}")
    (OUT / "results.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"simulate": simulate, "analyze": analyze}[sys.argv[1]]()
