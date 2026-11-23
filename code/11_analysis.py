import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv')
SCAN=[(2018,5),(2018,14),(2018,23)]  # 2018 grading-fraud provinces (Ha Giang, Son La, Hoa Binh)
for y,k in SCAN: c=c[~((c.year==y)&(c.code==k))]
R={}
def ddd(df,y,x='lai',post=(2023,2024),fe=FE,w='n'):
    df=df.copy(); df['T']=df.nat*df[x]*df.year.isin(post)
    m=pf.feols(f'{y} ~ T | {fe}',data=df,weights=w,vcov=V); return m.coef().iloc[0],m.se().iloc[0],m.pvalue().iloc[0],m
main=c[(c.year>=2020)&(c.year<=2024)]
for y in ['ns','pr','zr','bot20','top20','top10','nsm','prm','pre','diff','lt5','ge8']:
    b,s,p,_=ddd(main,y); R[f'main_{y}']=(b,s,p)
    b,s,p,_=ddd(c,y); R[f'long_{y}']=(b,s,p)
# event study 2017-2024 ref 2022
ev={}
for y in ['ns','bot20','top10','nsm','pre','lt5','ge8']:
    d=c.copy(); yrs=[t for t in range(2017,2025) if t!=2022]
    for t in yrs: d[f'e{t}']=d.nat*d.lai*(d.year==t)
    m=pf.feols(f'{y} ~ '+'+'.join(f'e{t}' for t in yrs)+f' | {FE}',data=d,weights='n',vcov=V)
    ev[y]={int(k[1:]):(b,s) for k,b,s in zip(m.coef().index,m.coef(),m.se())}
R['event']=ev
# deciles
R['dec']={q:ddd(main,f'dec{q}')[:2] for q in range(10)}
# groups: stakes dose
g=pd.read_csv('../data/cells_grp.csv'); g=g[(g.year>=2020)&(g.year<=2024)]
for a,bb in [('natA','soc'),('natD','soc'),('natA','natD')]:
    d=g[g.grp.isin([a,bb])].copy(); d['nat']=(d.grp==a).astype(int)
    for y in ['ns','bot20','nsm']:
        R[f'grp_{a}_{bb}_{y}']=ddd(d,y)[:3]
# math terciles
m3=pd.read_csv('../data/cells_mter.csv'); m3=m3[(m3.year>=2020)&(m3.year<=2024)]
for t in [1,2,3]:
    R[f'mter{t}']=ddd(m3[m3.mter==t],'ns')[:3]
# composition: province-year
pv=c.groupby(['code','year']).apply(lambda x: pd.Series({'natsh':(x.n*x.nat).sum()/x.n.sum(),'trsh':x.n.sum()/x.N_all.iloc[0],'lai':x.lai.iloc[0],'N':x.N_all.iloc[0]})).reset_index()
pv=pv[(pv.year>=2020)&(pv.year<=2024)]
pv['T']=pv.lai*pv.year.isin([2023,2024])
for y in ['natsh','trsh']:
    m=pf.feols(f'{y} ~ T | code + year',data=pv,weights='N',vcov=V); R[f'comp_{y}']=(m.coef().iloc[0],m.se().iloc[0],m.pvalue().iloc[0])
# level design: province-year Lit-minus-math normal scores (all track candidates)
lv=c.copy(); lv['dns']=lv.ns-lv.nsm
lv=lv.groupby(['code','year']).apply(lambda x: pd.Series({'dns':np.average(x.dns,weights=x.n),'ns':np.average(x.ns,weights=x.n),'lai':x.lai.iloc[0],'n':x.n.sum()})).reset_index()
lv=lv[(lv.year>=2020)&(lv.year<=2024)]; lv['T']=lv.lai*lv.year.isin([2023,2024])
for y in ['dns','ns']:
    m=pf.feols(f'{y} ~ T | code + year',data=lv,weights='n',vcov=V); R[f'level_{y}']=(m.coef().iloc[0],m.se().iloc[0],m.pvalue().iloc[0])
# controls: reweight / covariate trends: pre-period mean of ns interacted with track-year
pre=main[main.year<=2022].groupby(['code','nat']).ns.mean().rename('ns0'); d=main.join(pre,on=['code','nat'])
d['T']=d.nat*d.lai*d.year.isin([2023,2024])
for t in range(2020,2025): d[f'c{t}']=d.ns0*(d.year==t)*d.nat
m=pf.feols('ns ~ T + '+'+'.join(f'c{t}' for t in range(2021,2025))+f' | {FE}',data=d,weights='n',vcov=V); R['ctrl_basetrend']=(m.coef()['T'],m.se()['T'],m.pvalue()['T'])
# wild cluster bootstrap (restricted, Rademacher)
rng=np.random.default_rng(1)
d=main.copy(); d['T']=d.nat*d.lai*d.year.isin([2023,2024])
m=pf.feols(f'ns ~ T | {FE}',data=d,weights='n',vcov=V); t0=m.tstat().iloc[0]
r=pf.feols(f'ns ~ 1 | {FE}',data=d,weights='n'); d['fit']=r.predict(); d['u']=d.ns-d.fit
codes=d.code.unique(); ts=[]
for b in range(999):
    w=dict(zip(codes,rng.choice([-1,1],len(codes)))); d['ys']=d.fit+d.u*d.code.map(w)
    ts.append(pf.feols(f'ys ~ T | {FE}',data=d,weights='n',vcov=V).tstat().iloc[0])
R['wcb_p']=float(np.mean(np.abs(ts)>=abs(t0)))
# randomization inference: permute exposure across provinces
lai=d.groupby('code').lai.first(); bs=[]
b0=m.coef().iloc[0]
for b in range(999):
    perm=dict(zip(lai.index,rng.permutation(lai.values))); d['lp']=d.code.map(perm); d['Tp']=d.nat*d.lp*d.year.isin([2023,2024])
    bs.append(pf.feols(f'ns ~ Tp | {FE}',data=d,weights='n').coef().iloc[0])
R['ri_p']=float(np.mean(np.abs(bs)>=abs(b0)))
# Romano-Wolf across outcomes
d=main.copy(); d['T']=d.nat*d.lai*d.year.isin([2023,2024])
try:
    ms=pf.feols('ns + bot20 + top20 + top10 ~ T | '+FE,data=d,weights='n',vcov=V)
    rw=pf.rwolf(ms.to_list(),param='T',reps=999,seed=2)
    R['rwolf']=rw.to_dict()
except Exception as e: R['rwolf']=str(e)
json.dump(R,open('../out/R2.json','w'),default=lambda o: float(o) if hasattr(o,'__float__') else str(o),indent=1)
for k,v in R.items():
    if k not in ('event','dec','rwolf'): print(k,v)
print('dec',{q:(round(a,4),round(s,4)) for q,(a,s) in R['dec'].items()})
for y,e in ev.items(): print(y,{t:(round(a,4),round(s,4)) for t,(a,s) in e.items()})
print(R['rwolf'])
