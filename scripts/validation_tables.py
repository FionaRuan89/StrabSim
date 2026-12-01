"""外部验证的完整结果表（IXT1 全部指标；V 征全部指标与敏感性），输出 Markdown 到 validation/tables.md。
直接由 validation/*/predictions.csv 计算，与 validate_ixt1.py / validate_vpattern.py 的定义相同。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_ixt1 as V1  # noqa: E402
import validate_vpattern as V2  # noqa: E402

L = []
P = L.append


def ci_mae_bias(p, y, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    mae = [np.abs(p[i] - y[i]).mean() for i in idx]
    bias = [(p[i] - y[i]).mean() for i in idx]
    return np.percentile(mae, [2.5, 97.5]), np.percentile(bias, [2.5, 97.5])


def row(name, g, p, y):
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    cm, cb = ci_mae_bias(p, y)
    mae, rmse, bias = np.abs(p - y).mean(), np.sqrt(((p - y) ** 2).mean()), (p - y).mean()
    const = np.ptp(p) < 1e-9
    slope = "—" if const else f"{np.polyfit(p, y, 1)[0]:.2f}"
    r = "—" if const else f"{np.corrcoef(p, y)[0, 1]:.2f}"
    num = (f"{mae:.2f} ({cm[0]:.2f}–{cm[1]:.2f}) | {rmse:.2f} | "
           f"{bias:+.2f} ({cb[0]:+.2f} to {cb[1]:+.2f}) | {slope} | {r} |").replace("-", "−")
    return f"| {name} | {g} | {ok.sum()} | " + num


def s2():
    c = pd.read_csv(ROOT / "validation/ixt1/predictions.csv")
    c["pred_table"] = [V1.table_pred(r) for r in c.itertuples()]
    c["pred_anat_mean"] = c[[f"pred_anat{i}" for i in range(10)]].mean(axis=1)
    P(": External validation in PEDIG IXT1: all predictors, all follow-up visits and both "
      "procedures. Postoperative distance deviation in primary position (Δ; esodeviation positive). MAE and mean error "
      "(predicted − observed) with 95% bootstrap CI; slope of observed on predicted; r, Pearson correlation between "
      "predicted and observed postoperative deviation. Constant, regression and model + offset were evaluated by 10-fold "
      "cross-validation.")
    P("")
    P("| Predictor | Group | n | MAE (95% CI) | RMSE | Mean error (95% CI) | Slope | r |")
    P("|---|---|---|---|---|---|---|---|")
    names = [("pred_L1", "Model"), ("pred_table", "Dose table"), ("pred_const", "Constant (CV)"),
             ("pred_ols", "Regression (CV)"), ("pred_L1_offset", "Model + offset (CV)"),
             ("pred_anat_mean", "Model, mean of 10 anatomies"), ("pred_L1prime", "Model variant L1′ (passive pulleys)"),
             ("pred_L1_opfix", "Model, operated eye fixating")]
    labels = {"Follow-Up-08wks": "8 weeks", "Follow-Up-06mos": "6 months", "Follow-Up-12mos": "12 months",
              "Follow-Up-36mos": "36 months"}
    for v in V1.VISITS:
        d = c[np.isfinite(c[f"obs_{v}"])].reset_index(drop=True)
        y = d[f"obs_{v}"].to_numpy()
        d["pred_const"] = V1.cv_preds(d, y, "const")
        d["pred_ols"] = V1.cv_preds(d, y, "ols")
        d["pred_L1_offset"] = V1.cv_preds(d, y, "offset", "pred_L1")
        P(f"| **{labels[v]}** | | | | | | | |")
        for col, lab in names:
            for g, m in (("All", np.ones(len(d), bool)), ("BLR", (d.proc == "BLR").to_numpy()),
                         ("R&R", (d.proc != "BLR").to_numpy())):
                P(row(lab, g, d[col].to_numpy()[m], y[m]))
    P("")


def s3():
    c = pd.read_csv(ROOT / "validation/vpattern/predictions.csv")
    c["H_table"] = [V2.table_pred(r) for r in c.itertuples()]
    anat = [f"anat{i}" for i in range(10)]
    c["H_anatmean"] = c[[f"H_{a}" for a in anat]].mean(axis=1)
    c["P_anatmean"] = c[[f"P_{a}" for a in anat]].mean(axis=1)
    P(": External validation in V-pattern exotropia: primary-position deviation H and "
      "V-pattern magnitude V (exodeviation in up gaze minus exodeviation in down gaze, positive for a V pattern), at the "
      "first postoperative examination and the last follow-up, with sensitivity analyses. For V, a positive mean error "
      "means that the model predicts a larger V pattern than observed. "
      "IO, inferior oblique; LOO, leave-one-out.")
    P("")
    P("| Predictor | Outcome, group | n | MAE (95% CI) | RMSE | Mean error (95% CI) | Slope | r |")
    P("|---|---|---|---|---|---|---|---|")
    groups = (("all", np.ones(len(c), bool)), ("IO weakening", (c.io == 1).to_numpy()),
              ("no vertical surgery", (c.io == 0).to_numpy()))
    variants = [("base", "Model"), ("io_remove", "Model, IO myectomy"), ("io8", "Model, IO recession 8 mm"),
                ("io14", "Model, IO recession 14 mm"), ("mr_split", "Model, MR plication split"),
                ("fixL", "Model, left eye fixating"), ("anatmean", "Model, mean of 10 anatomies")]
    for tp, lab in (("first", "First postoperative examination"), ("last", "Last follow-up")):
        P(f"| **{lab}** | | | | | | | |")
        yH, yP = c[f"H_{tp}"].to_numpy(), -c[f"P_{tp}"].to_numpy()   # V = −P：V 征为正，与正文一致
        for g, m in groups:
            for v, name in variants:
                P(row(name, f"H, {g}", c[f"H_{v}"].to_numpy()[m], yH[m]))
            P(row("Dose table", f"H, {g}", c.H_table.to_numpy()[m], yH[m]))
            P(row("Constant (LOO)", f"H, {g}", V2.loo_const(np.where(m, yH, np.nan))[m], yH[m]))
        for g, m in groups:
            for v, name in variants:
                P(row(name, f"V, {g}", -c[f"P_{v}"].to_numpy()[m], yP[m]))
            P(row("No change", f"V, {g}", -c.P_pre.to_numpy()[m], yP[m]))
            P(row("Constant (LOO)", f"V, {g}", V2.loo_const(np.where(m, yP, np.nan))[m], yP[m]))
    P("")


if __name__ == "__main__":
    s2()
    s3()
    (ROOT / "validation").mkdir(exist_ok=True)
    (ROOT / "validation/tables.md").write_text("\n".join(L) + "\n")
    print(len(L), "行")
