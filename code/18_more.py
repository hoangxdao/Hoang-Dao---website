import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv'); m=c[(c.year>=2020)&(c.year<=2024)].copy()
m['T']=m.nat*m.lai*m.year.isin([2023,2024]); R={}
# leave one province out
lo=[]
for k in m.code.unique():
    f=pf.feols(f'ns ~ T | {FE}',data=m[m.code!=k],weights='n'); lo.append((k,float(f.coef().iloc[0])))
lo=pd.DataFrame(lo,columns=['code','b']); R['loo']=[lo.b.min(),lo.b.max(),int(lo.loc[lo.b.idxmin(),'code']),int(lo.loc[lo.b.idxmax(),'code'])]
# AR CI and pre-test for broadband
ict=pd.read_csv('../data/provinces_ict.csv').set_index('code'); bb=np.log(ict[['brcd','brdd','mob']].clip(lower=.5)).mean(1); bb=(bb-bb.mean())/bb.std()
mm=m[m.code.isin(bb.dropna().index)].copy(); mm['bb']=mm.code.map(bb); mm['Zb']=mm.nat*mm.bb*mm.year.isin([2023,2024])
acc=[]
for t0 in np.arange(-0.10,0.15,0.0025):
    mm['yt']=mm.ns-t0*mm['T']; f=pf.feols(f'yt ~ Zb | {FE}',data=mm,weights='n',vcov=V)
    if f.pvalue().iloc[0]>0.05: acc.append(round(t0,4))
R['ar_ci']=[min(acc),max(acc)] if acc else None; R['ar_n']=len(acc)
for t in [2020,2021,2023,2024]: mm[f'z{t}']=mm.nat*mm.bb*(mm.year==t)
f=pf.feols('ns ~ z2020+z2021+z2023+z2024 | '+FE,data=mm,weights='n',vcov=V); R['bb_event']={k:[float(b),float(s)] for k,b,s in zip(f.coef().index,f.coef(),f.se())}
# margins
b,s=0.0023752,0.0050030; R['margins']={d:float(1-norm.cdf((b+d)/s)) for d in [0.01,0.0125,0.015,0.02,0.03]}
# top10 by math tercile
m3=pd.read_csv('../data/cells_mter.csv'); m3=m3[(m3.year>=2020)&(m3.year<=2024)]
for t in [1,2,3]:
    d=m3[m3.mter==t].copy(); d['T']=d.nat*d.lai*d.year.isin([2023,2024]); f=pf.feols(f'top10 ~ T | {FE}',data=d,weights='n',vcov=V); R[f'top10_m{t}']=[float(f.coef().iloc[0]),float(f.se().iloc[0])]
json.dump(R,open('../out/R8.json','w'),indent=1,default=float); import pprint; pprint.pprint(R)
