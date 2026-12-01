"""外部验证：PEDIG IXT1 术后偏斜预测（结果写入 validation/ixt1/）。

用法：python scripts/validate_ixt1.py simulate   # 生成逐例预测（L1 标准解剖、10 组解剖、L1′、R&R 改手术眼注视）
      python scripts/validate_ixt1.py analyze    # 按方案计算指标

输出含逐例患者数据（PEDIG 数据使用条款：不再分发），validation/ 不纳入版本库。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim import anatomy as an, pathology as pa, surgery as su  # noqa: E402
from sim.benchmark import anatomy_set  # noqa: E402
from sim.binocular import normal_patient  # noqa: E402
from sim.calibrate import primary_h  # noqa: E402
from sim.model import load_eye  # noqa: E402

D = ROOT / "data/raw/pedig_ixt1/extracted/Data Tables"
OUT = ROOT / "validation/ixt1"
VISITS = ["Follow-Up-08wks", "Follow-Up-06mos", "Follow-Up-12mos", "Follow-Up-36mos"]
ORDER = ["Follow-Up-01wks", "Follow-Up-08wks", "Follow-Up-06mos", "Follow-Up-12mos", "Follow-Up-18mos",
         "Follow-Up-24mos", "Follow-Up-30mos", "Follow-Up-36mos"]

# IXT1 方案表 1、表 2（按最大偏斜角定剂量）：角度 -> 外直肌后徙 mm（两表外直肌列相同）
TABLE_ANGLE = [16, 18, 20, 25, 30, 35, 40, 45, 50]
TABLE_LR = [4.0, 5.0, 5.0, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0]


def read(name):
    return pd.read_csv(D / f"{name}.txt", sep="|", low_memory=False)


def signed_h(size, typ):
    """PACT 水平偏斜 -> 模型约定（内斜为正）。类型缺失且大小为 0 记 0，其余缺失记 NaN。"""
    s = pd.to_numeric(size, errors="coerce")
    out = np.where(typ == "Eso", s, np.where(typ == "Exo", -s, np.where(s == 0, 0.0, np.nan)))
    return pd.Series(out, index=size.index, dtype=float)


def load_cohort():
    s = read("IXT1Surgery")
    s = s[s.IXTSurgPerformed.notna()].copy()
    for c in ("LatRectRecRight", "MedRectResRight", "LatRectRecLeft", "MedRectResLeft"):
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0.0)
    s["proc"] = s.IXTSurgPerformed.map({"Bilateral lateral rectus recession": "BLR",
                                        "Lateral rectus recession with MRR OD": "RR_OD",
                                        "Lateral rectus recession with MRR OS": "RR_OS"})
    o = read("IXT1OcuAlign")
    e = o[o.Visit == "Enrollment"].set_index("PtID")
    s["H_pre"] = s.PtID.map(signed_h(e.PACTHSizeDi, e.PACTHTypeDi))
    # 结局
    m = read("IXT1MaskedExam")
    m["H"] = signed_h(m.PACTHSizeDi, m.PACTHTypeDi)
    w = o[o.Visit == "Follow-Up-08wks"].copy()
    w["H"] = signed_h(w.PACTHSizeDi, w.PACTHTypeDi)
    obs = pd.concat([w[["PtID", "Visit", "H"]], m[["PtID", "Visit", "H"]]])
    obs = obs[obs.Visit.isin(VISITS)].drop_duplicates(["PtID", "Visit"])
    # 删失：第一次再手术的访视及以后
    t = read("IXT1TreatUsed")
    t["k"] = t.Visit.map({v: i for i, v in enumerate(ORDER)})
    first = t[t.ReOperation == "Yes"].groupby("PtID").k.min()
    obs["k"] = obs.Visit.map({v: i for i, v in enumerate(ORDER)})
    obs["censored"] = obs.k >= obs.PtID.map(first).fillna(99)
    wide = obs[~obs.censored].pivot(index="PtID", columns="Visit", values="H")
    for v in VISITS:
        s[f"obs_{v}"] = s.PtID.map(wide[v]) if v in wide else np.nan
    s["n_censor_visits"] = s.PtID.map(obs[obs.censored].groupby("PtID").size()).fillna(0)
    return s.reset_index(drop=True)


def plan_of(r):
    plan = []
    for side, lr, mr in (("R", r.LatRectRecRight, r.MedRectResRight), ("L", r.LatRectRecLeft, r.MedRectResLeft)):
        if lr > 0:
            plan.append((side, "LR", "recess", float(lr)))
        if mr > 0:
            plan.append((side, "MR", "resect", float(mr)))
    return plan


def fix_eye(r, operated_fixes=False):
    if r.proc == "BLR":
        return "R"
    op = "R" if r.proc == "RR_OD" else "L"
    return op if operated_fixes else ("L" if op == "R" else "R")


def predict_one(eye, h_pre, plan, fix):
    n = normal_patient(eye)
    deg = brentq(lambda d: primary_h(pa.tonic(n, d), fix) - h_pre, -40.0, 40.0, xtol=1e-10)
    post = su.apply_plan(pa.tonic(n, deg), plan)
    return float(primary_h(post, fix))


def safe(f, *a):
    try:
        return f(*a)
    except Exception:          # brentq 无解或求解失败：记 NaN，报告例数
        return np.nan


def _variant_eye(name):
    base = load_eye()
    if name in ("L1", "L1_opfix"):
        return base
    if name == "L1prime":
        return load_eye(variant="L1prime")
    return an.apply(base, anatomy_set()[int(name[4:])])


def _run_variant(name):
    c = load_cohort()
    eye = _variant_eye(name)
    op = name == "L1_opfix"
    return name, [safe(predict_one, eye, r.H_pre, plan_of(r), fix_eye(r, op)) if np.isfinite(r.H_pre) else np.nan
                  for r in c.itertuples()]


def simulate():
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    c = load_cohort()
    names = ["L1", "L1prime", "L1_opfix"] + [f"anat{i}" for i in range(10)]
    with Pool(min(len(names), int(__import__("os").environ.get("NCPUS", 4)))) as pool:
        for name, pred in pool.imap_unordered(_run_variant, names):
            c[f"pred_{name}"] = pred
            print(name, "NaN:", int(np.isnan(pred).sum()), flush=True)
    c.to_csv(OUT / "predictions.csv", index=False)
    print("写入", OUT / "predictions.csv", len(c), "例")


# ---------------- 分析 ----------------
def table_pred(r):
    lr = max(r.LatRectRecRight, r.LatRectRecLeft)
    xs, ys = np.array(TABLE_LR), np.array(TABLE_ANGLE, float)
    ux = np.unique(xs)
    uy = np.array([ys[xs == x].mean() for x in ux])
    if lr < ux[0]:
        a = uy[0] + (lr - ux[0]) * (uy[1] - uy[0]) / (ux[1] - ux[0])
    elif lr > ux[-1]:
        a = uy[-1] + (lr - ux[-1]) * (uy[-1] - uy[-2]) / (ux[-1] - ux[-2])
    else:
        a = np.interp(lr, ux, uy)
    return r.H_pre + a


def cv_preds(df, y, kind, pred_col=None, k=10, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(df)) % k
    out = np.full(len(df), np.nan)
    X = np.column_stack([np.ones(len(df)), df.H_pre, df.LatRectRecRight + df.LatRectRecLeft,
                         df.MedRectResRight + df.MedRectResLeft])
    for f in range(k):
        tr, te = fold != f, fold == f
        if kind == "const":
            out[te] = y[tr].mean()
        elif kind == "ols":
            beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            out[te] = X[te] @ beta
        elif kind == "offset":
            p = df[pred_col].to_numpy()
            out[te] = p[te] + (y[tr] - p[tr]).mean()
    return out


def metrics(pred, obs, pre):
    e = pred - obs
    corr_pred, corr_obs = -(pred - pre), -(obs - pre)   # 外斜矫正量（朝内为正）
    slope = np.polyfit(pred, obs, 1)[0]
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)), "bias": e.mean(),
            "slope": slope, "r_corr": np.corrcoef(corr_pred, corr_obs)[0, 1]}


def boot(pred, obs, pre, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(obs), (n, len(obs)))
    ms = [metrics(pred[i], obs[i], pre[i]) for i in idx]
    return {k: np.percentile([m[k] for m in ms], [2.5, 97.5]) for k in ms[0]}


def boot_diff(p1, p2, obs, n=2000, seed=2):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(obs), (n, len(obs)))
    d = [np.mean(np.abs(p1[i] - obs[i])) - np.mean(np.abs(p2[i] - obs[i])) for i in idx]
    return np.mean(np.abs(p1 - obs)) - np.mean(np.abs(p2 - obs)), np.percentile(d, [2.5, 97.5])


def noise_sd(h):
    """单次 PACT 测量 SD = “单次测量”的 95% 一致性界 / 1.96（PEDIG 2009：>20Δ 为 ±7.3，10–20Δ 为 ±4.1；<10Δ 沿用 4.1）。
    注意不是除以 1.96·√2：那对应两次测量之差的一致性界（±10.4 / ±5.8）。"""
    loa = np.where(np.abs(h) > 20, 7.3, 4.1)
    return loa / 1.96


def analyze():
    c = pd.read_csv(OUT / "predictions.csv")
    c["pred_table"] = [table_pred(r) for r in c.itertuples()]
    anat_cols = [f"pred_anat{i}" for i in range(10)]
    c["pred_anat_mean"] = c[anat_cols].mean(axis=1)
    lines = []
    P = lambda s="": lines.append(s)  # noqa: E731
    P(f"病例 {len(c)}（BLR {sum(c.proc == 'BLR')}，R&R {sum(c.proc != 'BLR')}）；术前缺失 {int(c.H_pre.isna().sum())}；"
      f"L1 预测 NaN {int(c.pred_L1.isna().sum())}；有删失访视的病例 {int((c.n_censor_visits > 0).sum())}")
    P(f"术前 PACT 看远：中位 {c.H_pre.median():.0f}Δ（{c.H_pre.min():.0f} 至 {c.H_pre.max():.0f}）")
    for v in VISITS:
        oc = f"obs_{v}"
        d = c[np.isfinite(c[oc]) & np.isfinite(c.pred_L1) & np.isfinite(c.H_pre)].reset_index(drop=True)
        y, pre = d[oc].to_numpy(), d.H_pre.to_numpy()
        d["pred_const"] = cv_preds(d, y, "const")
        d["pred_ols"] = cv_preds(d, y, "ols")
        d["pred_L1_offset"] = cv_preds(d, y, "offset", "pred_L1")
        floor = np.sqrt(np.mean(noise_sd(pre) ** 2 + noise_sd(y) ** 2))
        P()
        P(f"=== {v}（n = {len(d)}；观测术后中位 {np.median(y):.1f}Δ，均值 {y.mean():.2f}；噪声下限 RMSE ≈ {floor:.2f}Δ）")
        P(f"{'预测':16s} {'组':5s} {'n':>4s} {'MAE':>17s} {'RMSE':>6s} {'偏差':>17s} {'斜率':>17s} {'r(矫正量)':>17s}")
        names = [("pred_L1", "L1 模型"), ("pred_table", "剂量表"), ("pred_const", "常数(CV)"),
                 ("pred_ols", "线性回归(CV)"), ("pred_L1_offset", "L1+偏移(CV)"),
                 ("pred_anat_mean", "L1 10解剖均值"), ("pred_L1prime", "L1′"), ("pred_L1_opfix", "L1 手术眼注视")]
        for col, lab in names:
            for g, msk in (("全体", np.ones(len(d), bool)), ("BLR", (d.proc == "BLR").to_numpy()),
                           ("R&R", (d.proc != "BLR").to_numpy())):
                p = d[col].to_numpy()
                ok = msk & np.isfinite(p)
                if ok.sum() < 5:
                    continue
                m = metrics(p[ok], y[ok], pre[ok])
                ci = boot(p[ok], y[ok], pre[ok]) if col in ("pred_L1", "pred_table") or g == "全体" else None
                f = lambda k: (f"{m[k]:6.2f} [{ci[k][0]:5.2f},{ci[k][1]:5.2f}]" if ci else f"{m[k]:6.2f}{'':12s}")  # noqa: E731
                r = f"{m['r_corr']:6.2f} [{ci['r_corr'][0]:5.2f},{ci['r_corr'][1]:5.2f}]" if ci and col != "pred_const" else f"{m['r_corr'] if col != 'pred_const' else float('nan'):6.2f}{'':12s}"
                P(f"{lab:16s} {g:5s} {ok.sum():4d} {f('MAE')} {m['RMSE']:6.2f} {f('bias')} {f('slope') if col != 'pred_const' else '':>17s} {r}")
        for col, lab in (("pred_table", "剂量表"), ("pred_const", "常数(CV)"), ("pred_ols", "线性回归(CV)")):
            diff, ci = boot_diff(d.pred_L1.to_numpy(), d[col].to_numpy(), y)
            P(f"MAE 差（L1 − {lab}）：{diff:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        spread = (d[anat_cols].max(axis=1) - d[anat_cols].min(axis=1))
        P(f"10 组解剖的预测范围（max − min）：中位 {spread.median():.2f}Δ，90% 分位 {spread.quantile(0.9):.2f}Δ")
    (OUT / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"simulate": simulate, "analyze": analyze}[sys.argv[1]]()
