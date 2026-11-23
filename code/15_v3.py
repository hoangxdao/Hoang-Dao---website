import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
from scipy.optimize import minimize
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv'); main=c[(c.year>=2020)&(c.year<=2024)].copy()
p=pd.read_csv('../data/provinces.csv').set_index('code'); R={}
def est(df,y='ns',x='lai',post=(2023,2024),w='n'):
    df=df.copy(); df['T']=df.nat*df[x]*df.year.isin(post)
    m=pf.feols(f'{y} ~ T | {FE}',data=df,weights=w,vcov=V); return float(m.coef().iloc[0]),float(m.se().iloc[0])
def tost(b,s,d=0.015): return float(max(1-norm.cdf((b+d)/s),1-norm.cdf((d-b)/s)))
lai=main.groupby('code').lai.first()
# per-SD rescaling of alternative codings
rk=p.ai.rank(); rkz=(rk-rk.mean())/rk.std(); main['rk']=main.code.map(rkz)
med=p.ai.median(); binv=(p.ai>med).astype(float); main['bin']=main.code.map(binv)
dl=lai[binv[lai.index]==1].mean()-lai[binv[lai.index]==0].mean()
cod={}
b,s=est(main); cod['Baseline (log, per SD)']=(b,s)
b,s=est(main,x='rk'); slope=np.polyfit(lai.values, main.groupby('code').rk.first().loc[lai.index].values,1)[0]; cod['Rank (per SD of log exposure)']=(b*slope,s*slope)
b,s=est(main,x='bin'); cod['Binary (per SD of log exposure)']=(b/dl,s/dl)
b,s=est(main[~main.code.isin([1,2,4])]); cod['Drop three cities']=(b,s)
R['codings']={k:[v[0],v[1],tost(*v)] for k,v in cod.items()}; R['dl']=float(dl); R['rank_slope']=float(slope)
# binned scatter: province DDD
g=main.groupby(['code','year','nat']).apply(lambda x: np.average(x.ns,weights=x.n)).unstack('nat'); g['gap']=g[1]-g[0]; g=g.reset_index()
g['post']=g.year.isin([2023,2024]); pv=g.groupby(['code','post']).gap.mean().unstack(); pv['d']=pv[True]-pv[False]; pv['lai']=lai
pv['bin']=pd.qcut(pv.lai,7,labels=False); bs=pv.groupby('bin')[['lai','d']].mean()
R['binned']=bs.round(4).values.tolist(); R['prov_slope']=list(np.polyfit(pv.lai,pv.d,1))
# province-baseline terciles of Literature
base=c[(c.year>=2020)&(c.year<=2022)].groupby('code').apply(lambda x: np.average(x.ns,weights=x.n))
ter=pd.qcut(base,3,labels=[1,2,3]); R['baseter']={int(t):list(est(main[main.code.map(ter)==t])) for t in [1,2,3]}
# SDID on province gap series, treated = above-median exposure
Y=g.pivot(index='code',columns='year',values='gap'); tr=(binv.loc[Y.index]==1).values
pre=[2020,2021,2022]; post=[2023,2024]
def sdid(Y,tr):
    Yc,Yt=Y[~tr],Y[tr]; N0=len(Yc)
    # unit weights: match treated pre-trajectory (with intercept), ridge
    zeta=(Yc[post].values.std()*1e-1)+1e-6
    def lossw(w):
        w=np.abs(w)/np.abs(w).sum(); r=Yc[pre].values.T@w - Yt[pre].values.mean(0); r=r-r.mean(); return (r**2).sum()+zeta**2*len(pre)*(w**2).sum()
    w=minimize(lossw,np.ones(N0)/N0,method='L-BFGS-B').x; w=np.abs(w)/np.abs(w).sum()
    def lossl(l):
        l=np.abs(l)/np.abs(l).sum(); r=Yc[pre].values@l - Yc[post].values.mean(1); r=r-r.mean(); return (r**2).sum()
    l=minimize(lossl,np.ones(len(pre))/len(pre),method='L-BFGS-B').x; l=np.abs(l)/np.abs(l).sum()
    dt=Yt[post].values.mean()-Yt[pre].values.mean(0)@l
    dc=w@(Yc[post].values.mean(1)-Yc[pre].values@l)
    return dt-dc
att=sdid(Y,tr); jk=[]
for i in range(len(Y)):
    keep=np.ones(len(Y),bool); keep[i]=False; jk.append(sdid(Y[keep],tr[keep]))
jk=np.array(jk); se=np.sqrt((len(jk)-1)/len(jk)*((jk-jk.mean())**2).sum())
R['sdid']=[float(att),float(se),float(att/dl),float(se/dl)]
# 2025 as second post period (new curriculum tracks)
cols=['SBD','year','Toan','NguVan','VatLy','HoaHoc','SinhHoc','LichSu','DiaLy']
d=pd.read_parquet('../data/candidates.parquet',columns=cols); d=d[d.year.isin([2020,2021,2022,2025])]
d['code']=d.SBD.str[:2].astype(int)
sci=d[['VatLy','HoaHoc','SinhHoc']].notna().sum(1); soc=d[['LichSu','DiaLy']].notna().sum(1)
old=d.year<2025
natf=np.where(old,(sci==3),(sci>=1)&(soc==0)); socf=np.where(old,(soc==2)&(sci==0),(soc>=1)&(sci==0))
d=d[(natf|socf)].dropna(subset=['NguVan','Toan']).copy(); d['nat']=natf[(natf|socf)].astype(int) if False else 0
d['nat']=((d[['VatLy','HoaHoc','SinhHoc']].notna().sum(1)>=1)&(d[['LichSu','DiaLy']].notna().sum(1)==0)).astype(int)
d.loc[d.year<2025,'nat']=(d.loc[d.year<2025,['VatLy','HoaHoc','SinhHoc']].notna().all(1)).astype(int)
d=d[d.code.isin(lai.index)]
d['pr']=d.groupby('year').NguVan.rank(pct=True); N=d.groupby('year').NguVan.transform('size'); d['ns']=norm.ppf(d.pr-0.5/N)
d['prm']=d.groupby('year').Toan.rank(pct=True); d['nsm']=norm.ppf(d.prm-0.5/N); d['lai']=d.code.map(lai)
cc=d.groupby(['code','year','nat']).agg(ns=('ns','mean'),nsm=('nsm','mean'),n=('ns','size'),lai=('lai','first')).reset_index()
cc['dns']=cc.ns-cc.nsm
R['y2025']={y:list(est(cc,y,post=(2025,))) for y in ['ns','nsm','dns']}
R['n2025']=cc[cc.year==2025].groupby('nat').n.sum().to_dict()
json.dump(R,open('../out/R5.json','w'),indent=1,default=str); import pprint; pprint.pprint(R,width=150)
