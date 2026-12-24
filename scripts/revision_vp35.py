"""V pattern at the vertical gaze angles, with the contracture bracket reduced where the fixating eye cannot reach the position at 25 mm"""
import sys; from pathlib import Path; R0=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R0),str(R0/'scripts')]
import numpy as np, pandas as pd, revision_sim as R, validate_vpattern as VP
from multiprocessing import Pool
from scipy.optimize import brentq
from sim.model import load_eye
from sim import benchmark as B, pathology as pa, surgery as su
from sim.binocular import normal_patient
def one(a):
    deg,r=a; g=np.radians(deg); eye=load_eye(); n=normal_patient(eye); plan,fix=VP.plan_of(r,"base")
    def patt(p):
        d=B._dev(p,fix,[(0.,g),(0.,-g)]); return d[0,0]-d[1,0]
    def state(c): 
        p=pa.io_contracture(n,c) if c>0 else n
        return pa.tonic(p,B._tonic_for(p,fix,r.H_pre))
    def f(c):
        try: return patt(state(c))-r.P_pre
        except Exception: return np.nan
    cs=np.arange(0,25.01,1.); v=np.array([f(c) for c in cs]); c0=np.nan
    if np.isfinite(v[0]) and v[0]<=0: c0=0.
    else:
        k=[i for i in range(len(cs)-1) if np.isfinite(v[i]) and np.isfinite(v[i+1]) and v[i]*v[i+1]<=0]
        if k: c0=brentq(f,cs[k[0]],cs[k[0]+1],xtol=1e-6)
    if not np.isfinite(c0): return (deg,r.pt,r.io,np.nan,np.nan,np.nan,r.P_pre,r.H_first,r.P_first)
    try:
        q=su.apply_plan(state(c0),plan); return (deg,r.pt,r.io,c0,VP._primary(q,fix,0),patt(q),r.P_pre,r.H_first,r.P_first)
    except Exception: return (deg,r.pt,r.io,c0,np.nan,np.nan,r.P_pre,r.H_first,r.P_first)
if __name__=="__main__":
    c=VP.load_cohort(); jobs=[(d,r) for d in (15,20,25,30,35) for r in c.itertuples(index=False,name=None)]
    cols=list(c.columns); from types import SimpleNamespace as N
    with Pool(int(sys.argv[1])) as p: rows=p.map(one,[(d,N(**dict(zip(cols,r)))) for d,r in jobs],chunksize=1)
    d=pd.DataFrame(rows,columns="deg pt io c H P P_pre H_first P_first".split()); old=pd.read_csv(R.OUT/"vp_angle.csv")
    if len(old): 
        m=d.merge(old,on=["deg","pt"],suffixes=("","_o")); print("max diff to first run", np.nanmax(np.abs(m.c-m.c_o)), np.nanmax(np.abs(m.P-m.P_o))); print("solved now / before", m.groupby("deg").agg(now=("c","count"),before=("c_o","count"),P=("P","count")))
    d.to_csv(R.OUT/"vp_angle.csv",index=False); print("done")
