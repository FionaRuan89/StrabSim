"""汇总 benchmark/fits/：拟合参数误差，以及拟合模型与真实病人在习惯注视眼九方位上的偏斜差（RMS）。
后者衡量“个体化仿真器”与真实病人的差距，来源为不可辨识性、噪声与解剖失配。
用法：python scripts/summarize_fits.py [cases 目录名] [拟合目录后缀]   （约 1 分钟）
  例：summarize_fits.py；summarize_fits.py cases_L1prime；summarize_fits.py cases_L1prime _noisefree；summarize_fits.py cases_rep _noisefree
cases_L1prime：模型失配（L1′ 生成、L1 拟合），参数误差无意义（结构不同），只看九方位 RMS。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sim import fast  # noqa: E402
from sim.binocular import GAZE9  # noqa: E402
from sim.fit import PARAMS, affected_side, fitting_eye, make_patient  # noqa: E402


def true_vector(cls, path):
    if cls == "C1":
        return [path["tonic_deg"]]
    if cls == "C2":
        io = path.get("IO_contracture_mm", 0.0) if path["oblique"] == "IO" else 0.0
        so = path.get("SO_gain", 1.0) if path["oblique"] == "SO" else 1.0
        return [io, so, path["tonic_deg"]]
    if cls == "C3":
        return [path["LR_gain"], path["MR_contracture_mm"]]
    return [path["SO_gain"], path["IO_contracture_mm"]]


def main():
    case_dir = sys.argv[1] if len(sys.argv) > 1 else "cases"
    fit_dir = case_dir.replace("cases", "fits") + (sys.argv[2] if len(sys.argv) > 2 else "")   # 例如 _noisefree
    rows = []
    for f in sorted((ROOT / "benchmark" / fit_dir).glob("*.json")):
        fit = json.loads(f.read_text())
        rec = json.loads((ROOT / "benchmark" / case_dir / f"{fit['case_id']}.json").read_text())
        cls = fit["class"]
        xf = np.array(fit["fit"]["best"])
        xt = np.array(true_vector(cls, rec["pathology"]))
        p = make_patient(cls, xf, fitting_eye(rec), affected_side(rec))
        sim = fast.deviations(*fast.pack_patient(p), rec["fixing_eye"] == "R", np.array(GAZE9), np.zeros(6))[:, :2]
        key = "dev_fix_R" if rec["fixing_eye"] == "R" else "dev_fix_L"
        true = np.array(rec["true"][key], dtype=float)[:, :2]
        meas = np.array(rec["measured"]["hv_pd"], dtype=float)
        rows.append({"id": fit["case_id"], "cls": cls, "sev": fit["severity"], "anat": fit["anatomy_index"],
                     "names": fit["fit"]["names"], "err": xf - xt, "true": xt,
                     "rms_true": float(np.sqrt(np.nanmean((sim - true) ** 2))),
                     "rms_meas": float(np.sqrt(np.nanmean((sim - meas) ** 2))),
                     "noise_rms": float(np.sqrt(np.nanmean((meas - true) ** 2))),
                     "evals": fit["fit"]["n_eval"], "sec": fit["seconds"],
                     # 方向性偏差：H 减去该例实际抽到的噪声均值；V 直接取“拟合 − 真实”
                     "hbias": float(np.nanmean(sim[:, 0] - true[:, 0]) - np.nanmean(meas[:, 0] - true[:, 0])),
                     "vbias": float(np.nanmean(sim[:, 1] - true[:, 1])),
                     "noiseH": float(np.nanmean(meas[:, 0] - true[:, 0])), "hraw": float(np.nanmean(sim[:, 0] - true[:, 0])),
                     "hsign": float(np.sign(true[4, 0])),   # 第一眼位 H 的方向（外斜 < 0、内斜 > 0），用于按偏斜方向归一
                     "at_bound": [b[0] for b, v in zip(PARAMS[cls], xf)
                                  if min(abs(v - b[1]), abs(v - b[2])) < 1e-3 * (b[2] - b[1])]})
    print(f"{len(rows)} 例")
    for cls in ("C1", "C2", "C3", "C4"):
        sub = [r for r in rows if r["cls"] == cls]
        if not sub:
            continue
        err = np.array([r["err"] for r in sub])
        print(f"\n{cls}（{len(sub)} 例）参数 {sub[0]['names']}")
        print("  参数绝对误差 中位数:", np.round(np.median(np.abs(err), axis=0), 3),
              " 90% 分位:", np.round(np.quantile(np.abs(err), 0.9, axis=0), 3))
        for sev in ("mild", "moderate", "severe"):
            s = [r for r in sub if r["sev"] == sev]
            print(f"  {sev:8s} 拟合模型 vs 真实 九方位 RMS 中位 {np.median([r['rms_true'] for r in s]):.2f} PD"
                  f"（标准解剖 {[round(r['rms_true'], 2) for r in s if r['anat'] == 0]}）；"
                  f"测量噪声 RMS 中位 {np.median([r['noise_rms'] for r in s]):.2f}")
    print(f"\n仿真次数 中位 {np.median([r['evals'] for r in rows]):.0f}，耗时 中位 {np.median([r['sec'] for r in rows]):.0f} s")
    print(f"逐例：拟合模型 vs 真实 RMS < 该例测量噪声 RMS 的 {sum(r['rms_true'] < r['noise_rms'] for r in rows)}/{len(rows)} 例；"
          f"最大 RMS {max(r['rms_true'] for r in rows):.3g} PD")
    print("参数顶到边界：", [(r["id"], r["at_bound"]) for r in rows if r["at_bound"]] or "无")
    print("\n方向性偏差（均值 ± 标准误，PD）：H 已减该例噪声均值；V 为拟合 − 真实")
    for cls in ("C1", "C2", "C3", "C4"):
        for sev in ("mild", "moderate", "severe"):
            s = [r for r in rows if r["cls"] == cls and r["sev"] == sev]
            if len(s) < 2:
                continue
            hb, vb = np.array([r["hbias"] for r in s]), np.array([r["vbias"] for r in s])
            se = lambda a: a.std(ddof=1) / np.sqrt(len(a))  # noqa: E731
            print(f"  {cls} {sev:8s} H {hb.mean():+.3f} ± {se(hb):.3f}   V {vb.mean():+.3f} ± {se(vb):.3f}")
    print("按偏斜方向归一的 H 偏差（× sign(真实第一眼位 H)，正 = 拟合偏斜偏大；C1/C2 中偶数号解剖为外斜、奇数号为内斜，"
          "带符号均值会把“偏向较小偏斜”相互抵消）")
    for cls in ("C1", "C2"):
        for sev in ("mild", "moderate", "severe"):
            s = [r for r in rows if r["cls"] == cls and r["sev"] == sev]
            if len(s) < 2:
                continue
            hn = np.array([r["hbias"] * r["hsign"] for r in s])
            print(f"  {cls} {sev:8s} {hn.mean():+.3f} ± {hn.std(ddof=1) / np.sqrt(len(hn)):.3f}")
    c1 = [r for r in rows if r["cls"] == "C1" and r["sev"] == "mild"]
    if len(c1) > 2:
        e = np.array([r["err"][0] for r in c1])
        big = np.array([r["hraw"] * r["hsign"] for r in c1])
        print(f"C1 轻度集合偏移误差：带符号 正 {int((e > 0).sum())}、负 {int((e < 0).sum())}；"
              f"按偏斜方向 偏大 {int((big > 0).sum())}、偏小 {int((big < 0).sum())}；"
              f"拟合 H 偏差与噪声均值的相关 r = {np.corrcoef([r['hraw'] for r in c1], [r['noiseH'] for r in c1])[0, 1]:.2f}")


if __name__ == "__main__":
    main()
