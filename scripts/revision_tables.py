"""Supplementary tables of the revision (Markdown) from the stored outputs -> validation/revision/tables_new.md
usage: python scripts/revision_tables.py   (after revision_sim.py)"""
import sys, io, json, contextlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
buf = io.StringIO()
with contextlib.redirect_stdout(buf): import revision_stats as S
R = ROOT / "validation/revision"; out = []
c, VIS = S.c, S.VIS; NAME = dict(zip(VIS, ["8 weeks", "6 months", "12 months", "36 months"]))
sg = lambda x, d=2: f"{x:+.{d}f}".replace("-", "−")
f = lambda x, d=2: f"{x:.{d}f}".replace("-", "−")
ci = lambda q, d=2, s=False: f"({(sg if s else f)(q[0], d)} to {(sg if s else f)(q[1], d)})"
def table(cap, head, rows):
    out.append(f": **Supplementary Table {cap}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n")
PN = [("pred_L1", "StrabSim"), ("pred_table", "Dose table"), ("cv_const", "Constant"), ("cv_const_proc", "Constant by procedure"), ("cv_ols", "Regression"), ("cv_ext", "Extended regression"), ("cv_off", "StrabSim + offset"), ("cv_off_proc", "StrabSim + offset by procedure")]

# S6, S7 calibration
cal = json.load(open(R / "calibration.json")); J = np.array(cal[0]["jac"]); cov = np.linalg.inv(J.T @ J); x = np.array(cal[0]["x"]); se = np.sqrt(np.diag(cov)); co = cov / np.outer(se, se); s2 = np.sum(np.square(cal[0]["z"])) / 6
from scipy.stats import t as T
P1 = [(1.320, .195, .044)]
nm = ["Orbital stiffness scale (multiplies $k_p$, $k_3$)", "Upper innervation limit $e_{\\max}$ (%)", "Muscle strength scale (multiplies $\\lambda_i$)"]; lp = ["1.320", "48.9", "0.915"]; dg = [3, 1, 3]
rows = [(nm[i], f(x[i], dg[i]), f(se[i], 2 if i != 1 else 1), ci((x[i] - 1.96 * se[i], x[i] + 1.96 * se[i]), 2 if i != 1 else 1), ci((x[i] - T.ppf(.975, 6) * se[i] * s2**.5, x[i] + T.ppf(.975, 6) * se[i] * s2**.5), 2 if i != 1 else 1), *[f(co[i, j]) for j in range(3)], lp[i]) for i in range(3)]
rows += [("Retained fraction, inferior oblique myectomy", "0.183", "", "", "", "", "", "", "0.195"), ("Retained fraction, superior oblique tenotomy", "0.205", "", "", "", "", "", "", "0.044"), ("Sum of squared residuals $\\sum_j z_j^2$", "37.6", "", "", "", "", "", "", "72.4")]
table(f"S6.** Calibrated parameters of the main model (L1, active pulleys) with standard errors (SE), confidence intervals (CI) and correlations, and of the passive-pulley variant (L1′). SE from the Jacobian of the weighted residuals. The first CI takes the standard deviations of the targets as known; the second inflates them by the square root of the reduced sum of squares ({f(s2, 1)}; 6 degrees of freedom) and uses the t distribution, which accounts for the misfit of the model.", ["Parameter", "L1", "SE", "95% CI", "95% CI, inflated for misfit", "r with stiffness", "r with $e_{\\max}$", "r with strength", "L1′"], rows)
SC = {"all": "All nine targets (frozen model)", "without LR rec. bilateral": "Without bilateral LR recession", "without LR rec. unilateral": "Without unilateral LR recession", "without MR rec. bilateral": "Without bilateral MR recession", "without minimum tension": "Without minimum tension", "without adduction": "Without adduction range", "without abduction": "Without abduction range", "without LR 8 mm ratio": "Without rotation ratio, LR 8 mm", "without LR 12 mm ratio": "Without rotation ratio, LR 12 mm", "without MR 8.5 mm ratio": "Without rotation ratio, MR 8.5 mm", "without the 3 rotation ratios": "Without the three rotation ratios", "without the 3 dose-responses": "Without the three dose–responses", "SD of dose-responses x2": "SD of the dose–responses doubled", "SD of rotation ratios x2": "SD of the rotation ratios doubled", "curvature a = 6.24 g (6.93 %)": "Robinson's curvature constant of 6.24 g ($a$ = 6.93%)"}
y6 = c["obs_Follow-Up-06mos"].to_numpy(); ok = np.isfinite(y6); b = c.bl.to_numpy(); rows = []; pre = c.H_pre.to_numpy(); CALR = []
for q in cal:
    p = np.array(q["pred"], float); e = (p - y6)[ok]; z = q["z"]
    r = (SC[q["name"]], f(q["x"][0]), f(q["x"][1], 1), f(q["x"][2]), f(z[2]), f(z[7]), f(z[8]), f((p - pre)[b].mean(), 1), f((p - pre)[~b].mean(), 1), f(np.abs(e).mean())); rows.append(r); CALR.append((q["name"], np.abs(e).mean(), (p - pre)[b].mean(), (p - pre)[~b].mean()))
table("S7.** Sensitivity of the calibration to the choice, weighting and parameterization of the targets, and effect on the predictions for the 263 IXT1 patients. Post hoc; the frozen model was not changed. z, residual in standard deviations (SD), also given for targets left out of the fit; correction, mean predicted correction; LR, MR, lateral and medial rectus; BLR, bilateral lateral rectus recession; R&R, recess–resect; MAE, mean absolute error.", ["Targets", "Stiffness scale", "$e_{\\max}$ (%)", "Strength scale", "z, MR dose–response", "z, LR 12 mm ratio", "z, MR 8.5 mm ratio", "Correction BLR (Δ)", "Correction R&R (Δ)", "MAE at 6 months (Δ)"], rows)

# S9 bands
rows = []
for v in VIS:
    d, y = S.D[v]; rows.append((f"**{NAME[v]} (n = {len(d)})**", *[""] * 7))
    for k, n in PN:
        e = d[k].to_numpy() - y; a = np.abs(e); q = np.percentile(e, [5, 50, 95]); rows.append((n, f(a.mean()), f"{100*(a<=5).mean():.0f} ({100*S.bmean(a<=5)[0]:.0f}–{100*S.bmean(a<=5)[1]:.0f})", f"{100*(a<=10).mean():.0f} ({100*S.bmean(a<=10)[0]:.0f}–{100*S.bmean(a<=10)[1]:.0f})", f"{100*(a>15).mean():.0f}", f"{100*(a>20).mean():.0f}", f"{sg(q[1],1)} ({sg(q[0],1)} to {sg(q[2],1)})", "—" if k == "pred_L1" else sg(S.bdiff(d.pred_L1.to_numpy(), d[k].to_numpy(), y)[0]) + " " + ci(S.bdiff(d.pred_L1.to_numpy(), d[k].to_numpy(), y, cl=d.site.to_numpy())[1], s=True)))
table("S9.** Distribution of the individual errors of all predictors in IXT1. Cross-validated predictors use ten folds stratified by procedure, so their mean absolute errors (MAE) differ by up to 0.06 Δ from Table 4, which uses the unstratified folds of the analysis plan. MAE difference, StrabSim minus the predictor (positive: StrabSim is less accurate), with 95% confidence interval (CI) from a bootstrap that resamples the clinical sites (35; 32 at 36 months). The extended regression adds age, distance control, near and remote deviation, stereoacuity, refraction and subtype to the predictors of the regression.", ["Predictor", "MAE (Δ)", "Within ±5 Δ, % (95% CI)", "Within ±10 Δ, % (95% CI)", "Error >15 Δ, %", "Error >20 Δ, %", "Median error (5th to 95th percentile), Δ", "MAE difference (95% CI), Δ"], rows)

# S10 categories
rows = []
for v in VIS:
    d, y = S.D[v]; t = S.cat(y); rows.append((f"**{NAME[v]}: observed {(t==0).sum()} / {(t==1).sum()} / {(t==2).sum()}**", *[""] * 5))
    for k, n in PN[:2] + PN[2:6]:
        q = S.cat(d[k].to_numpy()); M = np.array([[((t == i) & (q == j)).sum() for j in range(3)] for i in range(3)]); N = M.sum(); po, pe = np.trace(M) / N, (M.sum(0) * M.sum(1)).sum() / N**2
        rows.append((n, f"{M[:,0].sum()} / {M[:,1].sum()} / {M[:,2].sum()}", f"{100*po:.0f}", f((po - pe) / (1 - pe) + 0.0) if pe < 1 else "—", f"{M[0,0]} of {M[0].sum()}", f"{M[2,2]} of {M[2].sum()}"))
table("S10.** Prediction of motor outcome categories in IXT1: residual or recurrent exodeviation of at least 10 Δ, satisfactory alignment, and esodeviation of at least 6 Δ, by prism and alternate cover test at distance. The thresholds are those of the motor criteria of the trial, which applied them to the simultaneous prism and cover test.", ["Predictor", "Predicted exodeviation / satisfactory / esodeviation", "Agreement, %", "Cohen's κ", "Exodeviation correctly predicted", "Esodeviation correctly predicted"], rows)

# subgroups: main Table 5 (6 months) and S11 (8 weeks)
LAB = {"Basic type": "Basic", "Pseudo divergence excess type": "Pseudo-divergence excess", "a 16-20": "16–20 Δ", "b 21-30": "21–30 Δ", "c >30": ">30 Δ", "a 3-<5": "3 to <5 years", "b 5-<11": "5 to <11 years", "a <10": "<10 Δ", "b dist>=near+10": "≥10 Δ", "a 0-2": "0–2 (better)", "b 3-5": "3–5 (worse)", "a 40-60": "40–60 arcsec", "b 100-400": "100–400 arcsec", "a <5": "<5 Δ", "b >=5": "≥5 Δ", "a <=-0.5": "≤ −0.5 D", "b >-0.5": "> −0.5 D"}
GN = {"Type": "Subtype", "Preop distance": "Preoperative distance deviation", "Age": "Age", "Dist-near": "Distance minus near deviation", "Distance control": "Control score at distance", "Stereo": "Near stereoacuity", "Largest-distance": "Largest minus distance deviation", "SE": "Spherical equivalent", "Procedure": "Procedure"}
def subg(v):
    d, y = S.D[v]; er = (d.pred_L1 - y).to_numpy(); et = np.abs(d.pred_table - y).to_numpy(); ec = np.abs(d.cv_const_proc - y).to_numpy(); rows = []
    for lab, fn in S.G:
        if lab == "Cohort": continue
        z = np.asarray(fn(d)); rows.append((f"**{GN[lab]}**", *[""] * 6))
        for q in sorted(set(z)):
            m = z == q; a = np.abs(er[m]); g = lambda k: sg(er[m & k].mean(), 1) if (m & k).sum() else "—"
            rows.append((LAB.get(str(q), str(q)), f"{m.sum()} ({d.bl[m].sum()})", f"{f(a.mean())} ({f(S.bmean(a)[0])}–{f(S.bmean(a)[1])})", f"{100*(a<=5).mean():.0f} / {100*(a<=10).mean():.0f}", f"{g(d.bl.to_numpy())} / {g(~d.bl.to_numpy())}", f(et[m].mean()), f(ec[m].mean())))
    return rows
H5 = ["Subgroup", "n (BLR)", "StrabSim MAE (95% CI), Δ", "Within ±5 / ±10 Δ, %", "StrabSim mean error, BLR / R&R, Δ", "Dose table MAE, Δ", "Constant by procedure MAE, Δ"]
table("S11.** Accuracy of the predictions at 8 weeks in subgroups of IXT1 (exploratory). Columns as in Table 5.", H5, subg(VIS[0]))
main5 = "| " + " | ".join(H5) + " |\n|" + "---|" * 7 + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in subg(VIS[1]))

# S12 regression of the error
names = ["R&R (vs. BLR)", "Age (per year)", "Control score at distance (per point)", "Preoperative distance deviation (per 10 Δ)", "Distance minus near deviation (per 10 Δ)", "Largest minus distance deviation (per 5 Δ)", "Near stereoacuity (per doubling of arcsec)", "Spherical equivalent (per dioptre)"]
rows = [[n] for n in names]; r2 = ["$R^2$ (procedure alone)"]
for v in VIS[:2]:
    d, y = S.D[v]; X = np.column_stack([~d.bl * 1., d.age, d.ctrl, d.dist / 10, d.disp / 10, (d.largest - d.dist) / 5, np.log2(d.stereo / 40), d.SE]); X = np.column_stack([np.ones(len(d)), X - X.mean(0)]).astype(float); er = (d.pred_L1 - y).to_numpy()
    for yy in (er, np.abs(er)):
        be, s, q, G_ = S.ols(X, yy, d.site.to_numpy()); q0 = S.ols(X[:, :2], yy, d.site.to_numpy())[2]; tc = T.ppf(.975, G_ - 1); r2.append(f"{f(q)} ({f(q0)})")
        for i in range(8): rows[i].append(f"{sg(be[i+1])} {ci((be[i+1]-tc*s[i+1], be[i+1]+tc*s[i+1]), s=True)}")
table("S12.** Association of baseline variables with the prediction error of StrabSim in IXT1 (exploratory). Coefficients (Δ) with 95% confidence intervals from linear regressions with all variables entered together and standard errors clustered by site; not adjusted for multiple testing. Signed error, predicted minus observed; a positive coefficient means more predicted overcorrection.", ["Variable", "Signed error, 8 weeks", "Absolute error, 8 weeks", "Signed error, 6 months", "Absolute error, 6 months"], rows + [r2])

# S13 inputs
q = pd.read_csv(R / "inputs.csv"); assert (q.PtID == c.PtID).all(); rows = []
for v in VIS:
    y = c[f"obs_{v}"].to_numpy(); o = np.isfinite(y); rows.append((f"**{NAME[v]}**", *[""] * 4))
    for n, p in (("Distance (analysis plan)", c.pred_L1), ("Largest at any distance", q.pred_largest), ("Deviation used for dosing", q.pred_dose_basis), ("Remote distance", q.pred_remote)):
        p = p.to_numpy(); e = (p - y)[o]; a = np.abs(e); bb = b[o]; rows.append((n, f"{f(a.mean())} ({f(S.bmean(a)[0])}–{f(S.bmean(a)[1])})", *[f"{sg(e[m].mean())} {ci(S.bmean(e[m]), s=True)}" for m in (bb, ~bb)], "—" if n.startswith("Distance") else f"{sg((a - np.abs((c.pred_L1.to_numpy() - y)[o])).mean())} {ci(S.bdiff(p[o], c.pred_L1.to_numpy()[o], y[o])[1], s=True)}"))
table("S13.** Effect of the preoperative deviation given to StrabSim in IXT1 (post hoc). All measurements are prism and alternate cover tests at enrollment, except that the deviation used for dosing was measured again before surgery in three patients. The outcome is the distance deviation in every row. MAE, mean absolute error; CI, confidence interval.", ["Input", "MAE (95% CI), Δ", "Mean error, BLR (95% CI), Δ", "Mean error, R&R (95% CI), Δ", "Change in MAE (95% CI), Δ"], rows)

# S14 availability
ms = lambda s, k, d=1: f"{f(s[k].mean(), d)} ± {f(s[k].std(), d)}"
g3 = list(S.grp.values()); A = [c[m] for m in g3]; una = c[~S.av]
def row(n, fn, diff=None): return (n, *[fn(s) for s in A], diff or "")
D = lambda k, d=1: (lambda r: f"{sg(r[0], d)} {ci(r[1], d, True)}")(S.bgroup(k))
nn = lambda k: (lambda s: f"{ms(s, k)} (n = {s[k].notna().sum()})"); pct = lambda m: (lambda s: f"{m(s).sum()} ({100*m(s).mean():.0f}%)")
table("S14.** Baseline characteristics, early outcomes and early prediction errors of the IXT1 patients with and without a 36-month outcome. Mean ± standard deviation or number (%). Difference, both groups without an outcome minus the group with an outcome, with 95% bootstrap confidence interval. PACT, prism and alternate cover test.", ["Variable", f"36-month outcome available (n = {len(A[0])})", f"Reoperated (n = {len(A[1])})", f"Lost to follow-up or withdrawn (n = {len(A[2])})", "Difference"],
      [row("Bilateral lateral rectus recession", pct(lambda s: s.bl)), row("Male", pct(lambda s: s.sex == "M")), row("Pseudo-divergence excess", pct(lambda s: s.type.str.startswith("Pse"))), row("Age (years)", lambda s: ms(s, "age"), D("age")), row("Preoperative distance exodeviation (Δ)", lambda s: ms(s, "dist"), D("dist")), row("Preoperative near exodeviation (Δ)", lambda s: ms(s, "near"), D("near")), row("Control score at distance (0–5)", lambda s: ms(s, "ctrl"), D("ctrl")), row("Near stereoacuity 40–60 arcsec", pct(lambda s: s.stereo <= 60)),
       row("Distance PACT at 8 weeks (Δ)", nn("obs_Follow-Up-08wks"), D("obs_Follow-Up-08wks")), row("Distance PACT at 6 months (Δ)", nn("obs_Follow-Up-06mos"), D("obs_Follow-Up-06mos")), row("Model error at 8 weeks (Δ)", nn("e8"), D("e8")), row("Model error at 6 months (Δ)", nn("e6"), D("e6"))])

# S15 noise
rows = []; lab = {"base": "Interobserver limits in childhood esotropia, ±4.1/±7.3 Δ [@pedig2009] (analysis plan)", "IXT Hatt 2012": "Test–retest coefficients in intermittent exotropia, 3.4/7.2 Δ [@hatt2012]", "IXT Hatt upper": "Upper 95% confidence limits of the same coefficients, 6.2/9.9 Δ", "twice base": "Twice the standard deviation of the first row", "within-patient": "Within-patient variation between consecutive 6-monthly examinations in IXT1"}
sl = c.slope.to_numpy()
for k, fn in S.S.items():
    n = next(v for a, v in lab.items() if k.startswith(a)); r = [n]
    for v in VIS[:2]:
        y = c[f"obs_{v}"].to_numpy(); o = np.isfinite(y); sp, so = fn(pre[o]), fn(y[o]); rm = np.sqrt(np.mean((c.pred_L1.to_numpy() - y)[o]**2)); f1, f2 = np.sqrt((sp**2 + so**2).mean()), np.sqrt(((sl[o] * sp)**2 + so**2).mean()); r += [f"{f(f1,1)} / {f(f2,1)}", f"{f(rm/f1,1)} / {f(rm/f2,1)}"]
    rows.append(r)
table("S15.** Measurement-noise floor of the root mean square error (RMSE) in IXT1 under alternative assumptions. In each cell, the first value adds the preoperative and the postoperative measurement variance (one-to-one propagation), and the second propagates the preoperative measurement error through the model with the derivative of the predicted postoperative with respect to the preoperative deviation (median " + f(np.median(sl)) + "; " + f(np.median(sl[b])) + " after BLR and " + f(np.median(sl[~b])) + " after R&R). Pairs of limits refer to deviations up to 20 Δ and above 20 Δ.", ["Measurement error", "Floor, 8 weeks (Δ)", "Model RMSE / floor, 8 weeks", "Floor, 6 months (Δ)", "Model RMSE / floor, 6 months"], rows)

# S16 anatomy
a = pd.read_csv(R / "anat_oat.csv"); st = a.iloc[0]; mc = np.load(R / "mc.npz"); rows = [("Standard anatomy", f(st.BLR_lo, 1), "", f(st.RR_lo, 1), "")]
for r in a.iloc[1:].itertuples(): rows.append((r.factor.replace("(6-year-olds, about ±2 SD)", "(about ±2 SD at 6 years)"), f"{f(r.BLR_lo,1)} / {f(r.BLR_hi,1)}", f(abs(r.BLR_hi - r.BLR_lo), 1), f"{f(r.RR_lo,1)} / {f(r.RR_hi,1)}", f(abs(r.RR_hi - r.RR_lo), 1)))
MC = {}; NV = {}
for k, n in (("anat", "Joint uncertainty of the anatomy"), ("cal", "Joint uncertainty of the three calibrated parameters"), ("both", "Both, anatomy and calibrated parameters")):
    m = mc[k]; bad = np.isnan(m).any(1); assert (np.isnan(m).all(1) == bad).all(); m = m[~bad]; NV[k] = len(m); sd = np.nanstd(m, 0, ddof=1); w = np.nanpercentile(m, 97.5, 0) - np.nanpercentile(m, 2.5, 0); g = [np.nanmean(m[:, z], 1) for z in (b, ~b)]; MC[k] = (np.median(sd), np.median(sd[b]), np.median(sd[~b]), np.median(w), [q.std() for q in g], np.isnan(m).mean(), [np.nanmean(m[:, z]) for z in (b, ~b)], np.median(w[b]), np.median(w[~b]))
    rows.append((n, f"SD {f(np.median(sd[b]),1)}", f(np.median(w[b]), 1), f"SD {f(np.median(sd[~b]),1)}", f(np.median(w[~b]), 1)))
mi = np.load(R / "mc_inflated.npz")
for k, n in (("cal", "Calibrated parameters, standard errors inflated for misfit"), ("both", "Anatomy and calibrated parameters, inflated")):
    m = mi[k]; m = m[~np.isnan(m).any(1)]; NV[k + "_i"] = len(m); sd = m.std(0, ddof=1); w = np.percentile(m, 97.5, 0) - np.percentile(m, 2.5, 0)
    rows.append((n, f"SD {f(np.median(sd[b]),1)}", f(np.median(w[b]), 1), f"SD {f(np.median(sd[~b]),1)}", f(np.median(w[~b]), 1)))
table("S16.** Sensitivity of the predicted postoperative deviation to the anatomy, and propagation of anatomical and calibration uncertainty. Upper rows: one factor at a time, standard patient with the mean preoperative exotropia (28.1 Δ) and mean doses of IXT1 (6.7 mm per eye for BLR; 6.6 and 5.3 mm for R&R). Lower rows: joint draws applied to all 263 patients (" + f"{NV['anat']}, {NV['cal']}, {NV['both']}, {NV['cal_i']} and {NV['both_i']}" + " valid draws of 300 in the order of the rows; draws without a solution were excluded); median over patients of the standard deviation (SD) and of the width of the central 95% of the predictions. The distributions are given in Supplementary Methods S7.", ["Factor", "BLR, predicted deviation (Δ)", "BLR, range (Δ)", "R&R, predicted deviation (Δ)", "R&R, range (Δ)"], rows)

# S17 V angle
vp = pd.read_csv(R / "vp_angle.csv"); rows = []
for d in sorted(vp.deg.unique()):
    r = [f"±{d}°"]
    for io_ in (True, False):
        s = vp[(vp.deg == d) & (vp.io.astype(bool) == io_)]; o = s.P_first.notna() & s.P.notna(); u = s[o]; r += [f"{f(s.c.median(),1)} ({f(s.c.min(),1)}–{f(s.c.max(),1)}), n = {s.c.notna().sum()} of {len(s)}", f"{sg(-(u.P-u.P_pre).mean(),1)} / {sg(-(u.P_first-u.P_pre).mean(),1)} (n = {len(u)})"] if len(u) else ["no solution", "—"]   # P = up minus down, negative for a V pattern
    rows.append(r)
table("S17.** Sensitivity of the V-pattern predictions to the vertical gaze angle at which the pattern is simulated (post hoc; ±25° in the analysis plan). For each angle, the inferior oblique (IO) contracture and the vergence offset were solved again to reproduce the measured preoperative pattern. Contracture: median (range), number of patients for whom a solution exists. Change of the V-pattern magnitude (negative: decrease): model / observed at the first examination, in the patients in whom both are defined; after IO weakening at ±35°, the model gave no postoperative pattern for three patients.", ["Gaze angle", "IO weakening: contracture (mm)", "IO weakening: change (Δ)", "No vertical surgery: contracture (mm)", "No vertical surgery: change (Δ)"], rows)

# S19 kappa
rows = []
for v, yy in S.Y.items():
    rr = np.flatnonzero(~c.bl & np.isfinite(yy)); bb = np.flatnonzero(c.bl & np.isfinite(yy)); r = [{"1wk": "1 week", **NAME}[v], f"{f(np.nanmean((yy-pre)[b]),1)} / {f(np.nanmean((yy-pre)[~b]),1)}"]
    e = c.pred_L1.to_numpy() - yy; r += [f"{sg(np.nanmean(e[b]),1)} / {sg(np.nanmean(e[~b]),1)}"]
    rng = np.random.default_rng(11); aa, b0 = e[~b & np.isfinite(e)], e[b & np.isfinite(e)]; r.append(f"{sg(aa.mean()-b0.mean(),1)} {ci(S.pc([rng.choice(aa,len(aa)).mean()-rng.choice(b0,len(b0)).mean() for _ in range(2000)]),1,True)}")
    for corr in (0, 1):
        rng = np.random.default_rng(7); q_ = S.pc([S.kap(yy, rng.choice(rr, len(rr)), rng.choice(bb, len(bb)), corr) for _ in range(2000)]); r.append(f"{f(S.kap(yy, rr, bb, corr))} {ci(q_)}")
    rows.append(r)
table("S19.** Observed correction, mean model error and equivalent medial rectus resection fraction in IXT1 by visit (post hoc). The predicted mean correction is 24.1 Δ after BLR and 33.0 Δ after R&R at every visit, because the model is static. The equivalent fraction is the factor on the nominal medial rectus resection that makes the mean predicted R&R correction equal to the observed one, either assuming that the lateral rectus part is predicted exactly, or after scaling the lateral rectus part by the ratio of observed to predicted correction after BLR at the same visit. The fraction changes with the visit and is not a property of the muscle. CI, 95% bootstrap confidence interval.", ["Visit", "Observed correction, BLR / R&R (Δ)", "Mean error, BLR / R&R (Δ)", "Difference of the mean errors, R&R − BLR (95% CI), Δ", "Equivalent fraction, lateral rectus part exact (95% CI)", "Equivalent fraction, lateral rectus part scaled (95% CI)"], rows)
(ROOT / "validation/revision/tables_new.md").write_text("\n".join(out)); (ROOT / "validation/revision/main_table5.md").write_text(main5 + "\n")
print("MC", {k: [np.round(np.array(z, float), 2).tolist() for z in v] for k, v in MC.items()}); print("CAL", [(n, *[round(float(z), 2) for z in v]) for n, *v in CALR]); print("corr", co.round(2).tolist(), "SE", se.round(3), "s2", s2)

y6_ = c["obs_Follow-Up-06mos"].to_numpy(); ok = np.isfinite(y6_)
for k in ("anat", "cal", "both"):
    m = mc[k][~np.isnan(mc[k]).any(1)]; pm = m.mean(0); mae = np.abs(m[:, ok] - y6_[ok]).mean(1); cor = m - pre
    print(k, len(m), "MAE of the mean prediction", np.abs(pm - y6_)[ok].mean().round(2), "MAE over draws", np.percentile(mae, [2.5, 50, 97.5]).round(2), "mean correction BLR/RR", cor[:, b].mean().round(1), cor[:, ~b].mean().round(1), "95% of group means", np.percentile(cor[:, b].mean(1), [2.5, 97.5]).round(1), np.percentile(cor[:, ~b].mean(1), [2.5, 97.5]).round(1), "RR-BLR", np.percentile(cor[:, ~b].mean(1) - cor[:, b].mean(1), [2.5, 97.5]).round(1))
print(vp[vp.deg == 35].describe().T)
