"""one-at-a-time anatomy table only (the full run is revision_sim.py)"""
import sys; from pathlib import Path; R0=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R0),str(R0/'scripts')]
import numpy as np, pandas as pd, revision_sim as R
from sim.model import load_eye
eye=load_eye(); b=R.two(eye); rows=[("standard",*b,*b)]
for k,lo,hi in R.OAT: rows.append((k,*R.two(R.vary(eye,**lo)),*R.two(R.vary(eye,**hi))))
d=pd.DataFrame(rows,columns=["factor","BLR_lo","RR_lo","BLR_hi","RR_hi"]); assert d.notna().all().all(); d.to_csv(R.OUT/"anat_oat.csv",index=False); print(d.round(1).to_string())
from sim.binocular import normal_patient
from sim import benchmark as B
for q in (30,33,35):
    for c in (0,5.):
        p=normal_patient(eye); p=R.pa.io_contracture(p,c) if c else p
        try: print(q,c,np.round(B._dev(p,"R",[(0.,np.radians(q)),(0.,-np.radians(q))]),1).tolist())
        except Exception as e: print(q,c,type(e).__name__,e)
