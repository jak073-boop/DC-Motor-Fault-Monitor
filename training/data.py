import glob, os, numpy as np, pandas as pd
REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B=[f"b{i}" for i in range(8)]
F=["spd","log_vib","pk_hz","cent_hz"]+[f"r{i}" for i in range(8)]
CL={"normal":0,"mech":1,"elec":2}
def addfeat(d):
    d["log_vib"]=np.log10(d.vib_mg.clip(lower=1))
    S=10**d[B].values-1; T=S.sum(1,keepdims=True)
    for i in range(8): d[f"r{i}"]=np.log10(np.clip(S[:,i],0,None)/T[:,0]+1e-6)
    return d
def dev_windows(path=os.path.join(REPO,"data","dev")):
    fr=[]
    for f in sorted(glob.glob(f"{path}/run*.csv")):
        d=pd.read_csv(f); d=d[(d.state==3)&(d.run_ok==1)&(d.t_run_s>=1)].reset_index(drop=True)
        st=d.vib_mg<60; d=d[~(st|st.shift(1,fill_value=False)|st.shift(-1,fill_value=False))].copy()
        d["spd"]=(d.speed=="hi").astype(float); d["y"]=d.label.map(CL)
        r=int(d.run_id.iloc[0])
        d["group"]=("check" if r<=4 else "A" if r<=10 else "B" if r<=16 else "C" if r<=23 else "D" if r<=31 else
                    ("M2a" if r in (32,33,34,38,39,40,46,47,50) else "M2b"))
        d["src"]="dev"; d["unit"]=f"run{r}"
        fr.append(d)
    return addfeat(pd.concat(fr,ignore_index=True))
def trial_windows(fin, apply_ms=1000, tag="T"):
    tr=pd.read_csv(f"{fin}/trials.csv"); tr["attempt"]=tr.groupby("trial").cumcount()+1
    fr=[]
    for r in tr.itertuples():
        f=f"{fin}/trial_{r.trial:03d}.csv" if r.attempt==1 else f"{fin}/trial_{r.trial:03d}_a{r.attempt}.csv"
        try: d=pd.read_csv(f)
        except FileNotFoundError: continue
        d=d[(d.state==3)&d.p_normal.notna()&(d.vib_mg>=60)].copy()
        if r.label=="normal": d["y"]=0
        else:
            on=r.onset_ms; st=d.ms-256
            d["y"]=np.where(d.ms<=on,0,np.where(st>=on+apply_ms,CL[r.label],-1)); d=d[d.y>=0]
        d["spd"]=d.spd.astype(float); d["group"]=tag; d["src"]="trial"; d["unit"]=f"t{r.trial}a{r.attempt}"
        d["label"]=r.label; d["speed"]=np.where(d.spd==1,"hi","lo")
        fr.append(d)
    return addfeat(pd.concat(fr,ignore_index=True))
