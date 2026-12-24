"""Post hoc analyses of the revision from the stored predictions of the frozen model (no refitting of the model).
usage: python scripts/revision_stats.py > validation/revision/stats.txt   (aggregate results only)"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import validate_ixt1 as V
warnings.filterwarnings("ignore")
c = pd.read_csv(ROOT / "validation/ixt1/predictions.csv")
c["pred_table"] = [V.table_pred(r) for r in c.itertuples()]
c["bl"] = (c.proc == "BLR")
o = V.read("IXT1OcuAlign"); e = o[o.Visit == "Enrollment"].set_index("PtID"); ro = V.read("PtRoster").set_index("PtID")
g = lambda s: c.PtID.map(s)
num = lambda s: pd.to_numeric(s, errors="coerce")
c["age"], c["site"], c["stereo"] = g(ro.AgeAsofEnrollDt), g(ro.SiteID), g(ro.BaselineStereo)
c["stratum"] = g(ro.ParentStratumID)
c["ctrl"], c["ctrln"], c["type"] = g(num(e.ContIntExoDi)), g(num(e.ContIntExoNr)), g(e.IXTClassType)
c["near"] = -g(V.signed_h(e.PACTHSizeNr, e.PACTHTypeNr)); c["rem"] = -g(V.signed_h(e.PACTHSizeRDi, e.PACTHTypeRDi))
c["dist"] = -c.H_pre; c["disp"] = c.dist - c.near; c["largest"] = c[["dist", "near", "rem"]].max(axis=1)
r = V.read("IXT1CycRef"); r = r[r.Visit == "Enrollment"].set_index("PtID")
cy = lambda q: num(q).fillna(0) / 2      # no cylinder recorded = 0
c["SE"] = g((num(r.CRSphOD) + cy(r.CRCylOD) + num(r.CRSphOS) + cy(r.CRCylOS)) / 2)
c["sex"] = g(V.read("IXT1Demographics").drop_duplicates("PtID").set_index("PtID").Sex)
VIS = ["Follow-Up-08wks", "Follow-Up-06mos", "Follow-Up-12mos", "Follow-Up-36mos"]
pc = lambda a: np.percentile(a, [2.5, 97.5])
P = print
fmt = lambda v, ci: f"{v:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f})"

def strat_folds(d, k=10, seed=0):
    rng = np.random.default_rng(seed); f = np.zeros(len(d), int)
    for b in (True, False):
        i = np.flatnonzero(d.bl.to_numpy() == b); f[rng.permutation(i)] = np.arange(len(i)) % k
    return f
def design(d, kind):
    one = np.ones(len(d)); lr = d.LatRectRecRight + d.LatRectRecLeft; mr = d.MedRectResRight + d.MedRectResLeft
    base = [one, d.H_pre, lr, mr]
    if kind == "ols": return np.column_stack(base)
    x = base + [d.age, d.ctrl, d.near, d.rem, np.log2(d.stereo / 40), d.SE.fillna(d.SE.median()), d.type.str.startswith("Pseudo") * 1.0]
    return np.column_stack(x).astype(float)
def cv(d, y, kind, seed=0):
    f = strat_folds(d, seed=seed); out = np.zeros(len(d)); b = d.bl.to_numpy(); p = d.pred_L1.to_numpy()
    for k in range(10):
        tr, te = f != k, f == k
        if kind == "const": out[te] = y[tr].mean()
        elif kind == "const_proc":
            for q in (True, False): out[te & (b == q)] = y[tr & (b == q)].mean()
        elif kind == "off": out[te] = p[te] + (y - p)[tr].mean()
        elif kind == "off_proc":
            for q in (True, False): out[te & (b == q)] = p[te & (b == q)] + (y - p)[tr & (b == q)].mean()
        elif kind == "ols":
            X = design(d, "ols"); out[te] = X[te] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        else:   # ridge, penalty chosen in the training folds
            X = design(d, "ext"); m, s = X[tr][:, 1:].mean(0), X[tr][:, 1:].std(0); Z = (X[:, 1:] - m) / s
            def fit(i, lam): 
                ym = y[i].mean(); zm = Z[i].mean(0); A = Z[i] - zm
                w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[i] - ym)); return lambda q: ym + (Z[q] - zm) @ w
            idx = np.flatnonzero(tr); inner = np.random.default_rng(100 + k).permutation(len(idx)) % 5; best = None
            for lam in (1, 3, 10, 30, 100, 300, 1000, 3000):
                er = np.mean([np.mean((fit(idx[inner != j], lam)(idx[inner == j]) - y[idx[inner == j]]) ** 2) for j in range(5)])
                if best is None or er < best[0]: best = (er, lam)
            out[te] = fit(idx, best[1])(np.flatnonzero(te))
    return out
def bdiff(a, b, y, n=2000, cl=None, seed=2):
    d = np.abs(a - y) - np.abs(b - y); rng = np.random.default_rng(seed)
    if cl is None: return d.mean(), pc(d[rng.integers(0, len(y), (n, len(y)))].mean(1))
    gs = [d[cl == s] for s in np.unique(cl)]
    return d.mean(), pc([np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))]).mean() for _ in range(n)])
def bmean(x, n=2000, cl=None, seed=1):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if cl is None: return pc(x[rng.integers(0, len(x), (n, len(x)))].mean(1))
    gs = [x[cl == s] for s in np.unique(cl)]
    return pc([np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))]).mean() for _ in range(n)])
def sub(v):
    d = c[np.isfinite(c[f"obs_{v}"])].reset_index(drop=True); return d, d[f"obs_{v}"].to_numpy()

KINDS = ["const", "const_proc", "ols", "ext", "off", "off_proc"]
P("## 1 accuracy bands, stratified folds")
D = {}
for v in VIS:
    d, y = sub(v); d["pred_true_const"] = 0.0
    for k in KINDS: d[f"cv_{k}"] = cv(d, y, k)
    D[v] = (d, y); P("\n" + v, len(d), "obs mean by proc", y[d.bl].mean().round(2), y[~d.bl].mean().round(2), "SD", y[d.bl].std(ddof=1).round(2), y[~d.bl].std(ddof=1).round(2))
    for k in ["pred_L1", "pred_table"] + [f"cv_{q}" for q in KINDS]:
        er = d[k].to_numpy() - y; a = np.abs(er); m5, m10 = a <= 5, a <= 10
        P(f"{k:14s} MAE {a.mean():.2f} RMSE {np.sqrt((er**2).mean()):.2f} | <=5: {100*m5.mean():.1f} ({'–'.join('%.1f'%q for q in 100*bmean(m5))}) <=10: {100*m10.mean():.1f} ({'–'.join('%.1f'%q for q in 100*bmean(m10))}) >15: {100*(a>15).mean():.1f} >20: {100*(a>20).mean():.1f} | err pct 5/25/50/75/95 {np.percentile(er,[5,25,50,75,95]).round(1)} | BLR {a[d.bl].mean():.2f}/{er[d.bl].mean():+.2f} RR {a[~d.bl].mean():.2f}/{er[~d.bl].mean():+.2f}")
    for k in ["pred_table"] + [f"cv_{q}" for q in KINDS]:
        P(f"  MAE diff L1 - {k}: {fmt(*bdiff(d.pred_L1.to_numpy(), d[k].to_numpy(), y))}  cluster(site) {fmt(*bdiff(d.pred_L1.to_numpy(), d[k].to_numpy(), y, cl=d.site.to_numpy()))}")
    a = np.abs(d.pred_L1 - y).to_numpy(); P("  L1 MAE cluster CI", bmean(a, cl=d.site.to_numpy()).round(2), "iid", bmean(a).round(2), "sites", d.site.nunique())
    er = (d.pred_L1 - y).to_numpy(); k_ = d.groupby("site").size(); s = pd.Series(er).groupby([d.site.values]); 
    n0 = (len(d) - (k_**2).sum() / len(d)) / (len(k_) - 1); msb = (s.size() * (s.mean() - er.mean())**2).sum() / (len(k_) - 1); msw = ((er - s.transform("mean"))**2).sum() / (len(d) - len(k_)); P(f"  ICC site of error {(msb-msw)/(msb+(n0-1)*msw):.3f}")
    for lab, m in (("BLR", d.bl.to_numpy()), ("RR", ~d.bl.to_numpy())): P(f"  mean error {lab} cluster CI {fmt(er[m].mean(), bmean(er[m], cl=d.site.to_numpy()[m]))}")
rs = []
for sd in range(50):
    for v in VIS[:2]:
        d, y = D[v]; rs.append((v, *[np.abs(cv(d, y, k, seed=sd) - y).mean() for k in KINDS]))
P("\nrepeated CV (50 random fold assignments), mean MAE\n", pd.DataFrame(rs, columns=["v"] + KINDS).groupby("v").agg(["mean", "std"]).round(3).T.unstack().to_string())

P("\n## 2 motor categories (PACT distance; residual exo >=10, eso >=6)")
cat = lambda h: np.where(h <= -10, 0, np.where(h >= 6, 2, 1))
for v in VIS:
    d, y = D[v]; t = cat(y); P(v, "observed exo/satisf/eso", np.bincount(t, minlength=3), "BLR", np.bincount(t[d.bl], minlength=3), "RR", np.bincount(t[~d.bl], minlength=3))
    for k in ["pred_L1", "pred_table", "cv_const", "cv_ols", "cv_ext"]:
        q = cat(d[k].to_numpy()); M = np.array([[((t == i) & (q == j)).sum() for j in range(3)] for i in range(3)]); n = M.sum()
        po, pe = np.trace(M) / n, (M.sum(0) * M.sum(1)).sum() / n**2
        P(f"  {k:10s} agree {100*po:.1f}% kappa {(po-pe)/(1-pe) if pe<1 else np.nan:.2f} sens exo {M[0,0]}/{M[0].sum()} eso {M[2,2]}/{M[2].sum()} ppv exo {M[0,0]}/{M[:,0].sum()} eso {M[2,2]}/{M[:,2].sum()} M(obs rows)={M.tolist()}")
    def auc(s, z): a, b = s[z], s[~z]; return ((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean())
    p = d.pred_L1.to_numpy(); P(f"  AUC L1: residual exo {auc(-p, t==0):.2f}, eso {auc(p, t==2):.2f}; within BLR {auc(-p[d.bl], t[d.bl]==0):.2f}/{auc(p[d.bl], t[d.bl]==2):.2f} RR {auc(-p[~d.bl], t[~d.bl]==0):.2f}/{auc(p[~d.bl], t[~d.bl]==2):.2f}")

P("\n## 3 subgroups")
G = [("Procedure", lambda d: np.where(d.bl, "BLR", "R&R")), ("Type", lambda d: d.type), ("Preop distance", lambda d: np.where(d.dist <= 20, "a 16-20", np.where(d.dist <= 30, "b 21-30", "c >30"))),
     ("Age", lambda d: np.where(d.age < 5, "a 3-<5", "b 5-<11")), ("Dist-near", lambda d: np.where(d.disp >= 10, "b dist>=near+10", "a <10")),
     ("Distance control", lambda d: np.where(d.ctrl <= 2, "a 0-2", "b 3-5")), ("Stereo", lambda d: np.where(d.stereo <= 60, "a 40-60", "b 100-400")),
     ("Largest-distance", lambda d: np.where(d.largest - d.dist >= 5, "b >=5", "a <5")), ("SE", lambda d: np.where(d.SE <= -.5, "a <=-0.5", "b >-0.5")), ("Cohort", lambda d: d.stratum)]
for v in VIS[:2]:
    d, y = D[v]; P(v); er = (d.pred_L1 - y).to_numpy(); et = (d.pred_table - y).to_numpy()
    for lab, f in G:
        z = np.asarray(f(d))
        for q in sorted(set(z)):
            m = z == q; P(f"  {lab:18s} {str(q):24s} n={m.sum():3d} BLR {d.bl[m].sum():3d} MAE {np.abs(er[m]).mean():5.2f} ({'–'.join('%.2f'%x for x in bmean(np.abs(er[m])))}) mean err {fmt(er[m].mean(), bmean(er[m]))} table MAE {np.abs(et[m]).mean():.2f} const_proc {np.abs(d.cv_const_proc-y)[m].mean():.2f}")
P("\nmultivariable, cluster-robust (site)")
def ols(X, y, cl):
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; u = y - X @ b; S = [X[cl == s].T @ u[cl == s] for s in np.unique(cl)]
    G_ = len(S); n, k = X.shape; Vv = XtX @ sum(np.outer(s, s) for s in S) @ XtX * G_ / (G_ - 1) * (n - 1) / (n - k); return b, np.sqrt(np.diag(Vv)), 1 - (u @ u) / ((y - y.mean())**2).sum(), G_
from scipy.stats import t as T
for v in VIS:
    d, y = D[v]; er = (d.pred_L1 - y).to_numpy()
    names = ["R&R", "age /yr", "dist control /pt", "preop dist /10", "dist-near /10", "largest-dist /5", "log2 stereo", "SE /D"]
    X = np.column_stack([~d.bl * 1., d.age, d.ctrl, d.dist / 10, d.disp / 10, (d.largest - d.dist) / 5, np.log2(d.stereo / 40), d.SE.fillna(d.SE.median())]); X = np.column_stack([np.ones(len(d)), X - X.mean(0)]).astype(float)
    for lab, yy in (("signed error", er), ("|error|", np.abs(er))):
        b, s, r2, G_ = ols(X, yy, d.site.to_numpy()); _, _, r0, _ = ols(X[:, :2], yy, d.site.to_numpy()); tc = T.ppf(.975, G_ - 1); pv = 2 * T.sf(np.abs(b / s), G_ - 1)
        P(v, lab, f"R2 {r2:.3f} (procedure only {r0:.3f})"); P("   " + "; ".join(f"{n} {b[i+1]:+.2f} ({b[i+1]-tc*s[i+1]:+.2f},{b[i+1]+tc*s[i+1]:+.2f}) p={pv[i+1]:.3f}" for i, n in enumerate(names)))
P("SE missing", c.SE.isna().sum())

P("\n## 4 flow, missing data")
m = V.read("IXT1MaskedExam"); m["H"] = V.signed_h(m.PACTHSizeDi, m.PACTHTypeDi); w = o[o.Visit.isin(["Follow-Up-01wks", "Follow-Up-08wks"])].copy(); w["H"] = V.signed_h(w.PACTHSizeDi, w.PACTHTypeDi)
A = pd.concat([w[["PtID", "Visit", "H"]], m[["PtID", "Visit", "H"]]]).drop_duplicates(["PtID", "Visit"])
t = V.read("IXT1TreatUsed"); t["k"] = t.Visit.map({q: i for i, q in enumerate(V.ORDER)}); first = t[t.ReOperation == "Yes"].groupby("PtID").k.min(); c["reop_k"] = g(first)
en = V.read("IXT1Rand"); P("enrolled", ro.shape[0], "randomized", en.PtID.nunique(), "operated", len(c), "reoperated", c.reop_k.notna().sum(), "BLR", (c.reop_k.notna() & c.bl).sum())
W = A.pivot(index="PtID", columns="Visit", values="H"); att = A.assign(a=1).pivot(index="PtID", columns="Visit", values="a")
last_k = A.assign(k=A.Visit.map({q: i for i, q in enumerate(V.ORDER)})).dropna(subset=["k"]).groupby("PtID").k.max(); c["last_k"] = g(last_k)
for v in ["Follow-Up-01wks"] + VIS:
    k = V.ORDER.index(v)
    for lab, mk in (("BLR", c.bl), ("RR", ~c.bl)):
        s = c[mk]; re = s.reop_k <= k; ex = s.PtID.map(att[v]).notna(); hh = s.PtID.map(W[v]).notna(); lost = ~ex & ~re & ~(s.last_k > k)
        P(f"{v} {lab}: n {len(s)}, PACT analysed {(hh & ~re).sum()}, reoperated at/before {re.sum()}, exam without PACT {(ex & ~hh & ~re).sum()}, visit missed (seen later) {(~ex & ~re & (s.last_k > k)).sum()}, no further exam {lost.sum()}")
fs = V.read("IXT1PtFinalStatus"); P(fs[fs.PtID.isin(c.PtID)].IXT1FinStatReas.value_counts().to_dict())
av = c["obs_Follow-Up-36mos"].notna(); grp = {"available": av, "reoperated": ~av & c.reop_k.notna(), "missing": ~av & c.reop_k.isna()}
c["e8"], c["e6"] = c.pred_L1 - c["obs_Follow-Up-08wks"], c.pred_L1 - c["obs_Follow-Up-06mos"]
for k, mk in grp.items():
    s = c[mk]; ms = lambda q: f"{s[q].mean():.2f}±{s[q].std():.2f} (n={s[q].notna().sum()})"
    P(k, len(s), "BLR", s.bl.sum(), "male", (s.sex == "M").sum(), "PDE", s.type.str.startswith("Pse").sum(), "| age", ms("age"), "dist", ms("dist"), "near", ms("near"), "ctrl", ms("ctrl"), "stereo<=60", (s.stereo <= 60).sum(), "obs8w", ms("obs_Follow-Up-08wks"), "obs6m", ms("obs_Follow-Up-06mos"), "err8w", ms("e8"), "err6m", ms("e6"), "|err8w|", f"{s.e8.abs().mean():.2f}")
def bgroup(q, f=lambda x: x):
    a, b = f(c[q][av]).dropna().to_numpy(), f(c[q][~av]).dropna().to_numpy(); rng = np.random.default_rng(3); D_ = [b[rng.integers(0, len(b), len(b))].mean() - a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]; return b.mean() - a.mean(), pc(D_)
for q in ["age", "dist", "near", "ctrl", "obs_Follow-Up-08wks", "obs_Follow-Up-06mos", "e8", "e6"]: P("  unavailable - available", q, fmt(*bgroup(q)))
P("  |e8|", fmt(*bgroup("e8", np.abs)))
# IPW at 36 months
def logit(X, z):
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); b = b + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(len(b)), X.T @ (z - p))
    return 1 / (1 + np.exp(-X @ b))
X = np.column_stack([np.ones(len(c)), c.bl, c.age, c.dist / 10, c.ctrl, c["obs_Follow-Up-08wks"].fillna(c["obs_Follow-Up-08wks"].mean()) / 10, (c["obs_Follow-Up-08wks"].abs().fillna(0)) / 10]).astype(float)
y36 = c["obs_Follow-Up-36mos"].to_numpy()
def ipw(i):
    a = av.to_numpy()[i]; p = logit(X[i], a * 1.); ww = 1 / p[a]; er = (c.pred_L1.to_numpy() - y36)[i][a]; et = (c.pred_table.to_numpy() - y36)[i][a]; b = c.bl.to_numpy()[i][a]; av_ = lambda q, mk=slice(None): np.average(q[mk], weights=ww[mk])
    return [av_(np.abs(er)), av_(np.abs(et)), av_(er, b), av_(er, ~b)]
rng = np.random.default_rng(5); full = ipw(np.arange(len(c))); bt = np.array([ipw(rng.integers(0, len(c), len(c))) for _ in range(500)])
P("IPW 36mo: MAE L1, MAE table, bias BLR, bias RR:", [f"{a:.2f} ({x:.2f}–{y_:.2f})" for a, x, y_ in zip(full, *np.percentile(bt, [2.5, 97.5], axis=0))])
# last observation before reoperation / dropout
kk = {q: i for i, q in enumerate(V.ORDER)}
for v in VIS[1:]:
    k = kk[v]
    def locf(r):
        for j in range(k, 0, -1):
            if not (r.reop_k <= j) and r.PtID in W.index:
                h = W.at[r.PtID, V.ORDER[j]]
                if np.isfinite(h): return h
        return np.nan
    l = np.array([locf(r) for r in c.itertuples()]); ok = np.isfinite(l); re = (c.reop_k <= k).to_numpy()
    for lab, use in (("reoperated carried forward only", ok & (re | c[f"obs_{v}"].notna().to_numpy())), ("all carried forward", ok)):
        er = (c.pred_L1.to_numpy() - l)[use]; et = (c.pred_table.to_numpy() - l)[use]; b = c.bl.to_numpy()[use]
        P(f"{v} {lab}: n {use.sum()} MAE L1 {np.abs(er).mean():.2f} table {np.abs(et).mean():.2f} bias BLR {er[b].mean():+.2f} RR {er[~b].mean():+.2f}")
P("last deviation before reoperation:", [ (("BLR" if r.bl else "RR"), next((W.at[r.PtID, V.ORDER[j]] for j in range(int(r.reop_k)-1, -1, -1) if np.isfinite(W.at[r.PtID, V.ORDER[j]])), None)) for r in c[c.reop_k.notna()].itertuples()])
# paired drift
for lab, mk in (("BLR", c.bl), ("RR", ~c.bl)):
    for v in VIS[1:]:
        q = (c[f"obs_{v}"] - c["obs_Follow-Up-08wks"])[mk].dropna(); P(f"paired drift 8wk -> {v} {lab}: {fmt(q.mean(), bmean(q))} n={len(q)}")
h1 = c.PtID.map(W["Follow-Up-01wks"])
for lab, mk in (("BLR", c.bl), ("RR", ~c.bl)):
    q = (c.pred_L1 - h1)[mk].dropna(); P(f"1 week {lab}: mean error {fmt(q.mean(), bmean(q)) if len(q) else 'n/a'} n={len(q)}")

P("between-procedure contrast of the mean error (R&R minus BLR) and accuracy incl. 1 week")
Y = {"1wk": h1.to_numpy(float), **{v: c[f"obs_{v}"].to_numpy(float) for v in VIS}}; rng = np.random.default_rng(11)
for v, yy in Y.items():
    er = c.pred_L1.to_numpy() - yy; et = c.pred_table.to_numpy() - yy; a, b = er[~c.bl & np.isfinite(er)], er[c.bl & np.isfinite(er)]
    d_ = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]; cr = yy - c.H_pre.to_numpy()
    P(f"{v}: {fmt(a.mean() - b.mean(), pc(d_))}; MAE L1 {np.nanmean(np.abs(er)):.2f} table {np.nanmean(np.abs(et)):.2f}; observed correction BLR {np.nanmean(cr[c.bl]):.1f} RR {np.nanmean(cr[~c.bl]):.1f}")
P("model correction BLR/RR, all patients", (c.pred_L1 - c.H_pre)[c.bl].mean().round(1), (c.pred_L1 - c.H_pre)[~c.bl].mean().round(1))
P("\n## 5 noise floor")
inp = ROOT / "validation/revision/inputs.csv"
if inp.exists():
    q = pd.read_csv(inp).set_index("PtID"); slope = c.PtID.map((q.pred_plus1 - q.pred_minus1) / 2)
    P("d(post)/d(pre): median", slope.median().round(3), "range", slope.min().round(3), slope.max().round(3), "BLR/RR median", slope[c.bl].median().round(3), slope[~c.bl].median().round(3))
    c["slope"] = slope; hi = lambda h, a, b: np.where(np.abs(h) > 20, b, a)
    S = {"base ±4.1/±7.3 (single)": lambda h: hi(h, 4.1, 7.3) / 1.96, "IXT Hatt 2012 3.4/7.2 (test-retest)": lambda h: hi(h, 3.4, 7.2) / 1.96 / np.sqrt(2),
         "IXT Hatt upper CI 6.2/9.9": lambda h: hi(h, 6.2, 9.9) / 1.96 / np.sqrt(2), "twice base": lambda h: 2 * hi(h, 4.1, 7.3) / 1.96}
    seq = ["Follow-Up-06mos", "Follow-Up-12mos", "Follow-Up-18mos", "Follow-Up-24mos", "Follow-Up-30mos", "Follow-Up-36mos"]; df = []
    for r_ in c.itertuples():
        for a, b in zip(seq[:-1], seq[1:]):
            if not (r_.reop_k <= kk[b]) and r_.PtID in W.index: df.append(W.at[r_.PtID, b] - W.at[r_.PtID, a])
    df = np.array(df, float); df = df[np.isfinite(df)]; sw = df.std(ddof=1) / np.sqrt(2); P(f"within-patient SD between consecutive 6-monthly masked exams: {sw:.2f} (n pairs {len(df)})")
    S["within-patient SD of 6-monthly exams"] = lambda h: np.full(len(h), sw)
    for v in VIS[:2]:
        d = c[c[f"obs_{v}"].notna()]; y = d[f"obs_{v}"].to_numpy(); rm = np.sqrt(np.mean((d.pred_L1 - y)**2)); rc = np.sqrt(np.mean((D[v][0].cv_const - D[v][1])**2))
        for k, f in S.items():
            sp, so = f(d.H_pre.to_numpy()), f(y); f1 = np.sqrt((sp**2 + so**2).mean()); f2 = np.sqrt(((d.slope * sp)**2 + so**2).mean())
            P(f"{v} {k}: one-to-one {f1:.2f} (L1 RMSE/floor {rm/f1:.2f}), propagated {f2:.2f} ({rm/f2:.2f}; const {rc/f2:.2f})")
    P("\n## 6 alternative inputs")
    for v in VIS:
        d = c[c[f"obs_{v}"].notna()].copy(); y = d[f"obs_{v}"].to_numpy(); qq = q.loc[d.PtID]
        V_ = {"distance PACT (primary)": d.pred_L1.to_numpy(), "largest at enrolment": qq.pred_largest.to_numpy(), "deviation used for dosing": qq.pred_dose_basis.to_numpy(), "remote distance": qq.pred_remote.to_numpy(),
              "correction at dosing deviation, applied to distance": d.H_pre.to_numpy() + (qq.pred_dose_basis - qq.H_dose_basis).to_numpy()}
        for k, p in V_.items():
            er = p - y; b = d.bl.to_numpy(); P(f"{v} {k}: MAE {np.abs(er).mean():.2f} ({'–'.join('%.2f'%x for x in bmean(np.abs(er)))}) bias BLR {fmt(er[b].mean(), bmean(er[b]))} RR {fmt(er[~b].mean(), bmean(er[~b]))} diff vs primary {fmt(*bdiff(p, d.pred_L1.to_numpy(), y))}")
    P("H_dose_basis vs dist: same", int((q.H_dose_basis.to_numpy() == q.H_pre.to_numpy()).sum()), "median larger by", np.median(q.H_pre - q.H_dose_basis), "n larger>=5", int((q.H_pre - q.H_dose_basis >= 5).sum()), "n larger", int((q.H_pre - q.H_dose_basis > 0).sum()), "missing", int(q.H_dose_basis.isna().sum()))

P("\n## 7 equivalent resection fraction by visit")
kg = pd.read_csv(ROOT / "validation/ixt1/kappa_grid.csv"); assert (kg.PtID.to_numpy() == c.PtID.to_numpy()).all()
gr = V.KGRID; K = kg[[f"k{x:.3f}" for x in gr]].to_numpy(); pre = c.H_pre.to_numpy(); L1 = c.pred_L1.to_numpy(); P("grid", gr.min(), gr.max())
def kap(y_, i, j, corr):
    m_ = K[i].mean(0); tgt = y_[i].mean()
    if corr: tgt = tgt + 16.1 * (1 - (y_[j] - pre[j]).mean() / (L1[j] - pre[j]).mean())   # LR part (16.1) scaled by observed/predicted BLR correction
    k_ = np.polyfit(m_, gr, 2)                                 # smooth, allows slight extrapolation
    return np.interp(tgt, m_, gr) if m_.min() <= tgt <= m_.max() else np.polyval(k_, tgt)
for v, yy in Y.items():
    rng = np.random.default_rng(7); rr = np.flatnonzero(~c.bl & np.isfinite(yy)); bb = np.flatnonzero(c.bl & np.isfinite(yy))
    for corr in (0, 1):
        b_ = [kap(yy, rng.choice(rr, len(rr)), rng.choice(bb, len(bb)), corr) for _ in range(2000)]; P(v, "LR part scaled to BLR result" if corr else "LR part assumed exact", f"{kap(yy, rr, bb, corr):.2f}", pc(b_).round(2))
P("precision: SD of error 6mo by proc", *[ (np.std((D[VIS[1]][0].pred_L1 - D[VIS[1]][1])[m_], ddof=1).round(2), int(m_.sum())) for m_ in (D[VIS[1]][0].bl, ~D[VIS[1]][0].bl)])
P("\nbaseline: age median", c.age.describe().round(2).to_dict(), "sex", c.sex.value_counts().to_dict(), "stratum", c.stratum.value_counts().to_dict(), "ctrl", c.ctrl.value_counts().to_dict(), "sites", c.site.nunique())
