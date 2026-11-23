import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv'); c['dns']=c.ns-c.nsm
main=c[(c.year>=2020)&(c.year<=2024)].copy()
R={}
def est(df,y,x='lai',post=(2023,2024),w='n'):
    df=df.copy(); df['T']=df.nat*df[x]*df.year.isin(post)
    m=pf.feols(f'{y} ~ T | {FE}',data=df,weights=w,vcov=V); return [float(m.coef().iloc[0]),float(m.se().iloc[0]),float(m.pvalue().iloc[0])]
p=pd.read_csv('../data/provinces.csv'); rk=p.set_index('code').ai.rank(); main['rk']=main.code.map((rk-rk.mean())/rk.std())
main['bin']=main.code.map((p.set_index('code').ai>p.ai.median()).astype(float))
main['raw']=main.code.map((p.set_index('code').ai-p.ai.mean())/p.ai.std())
rob={'Baseline':est(main,'ns'),'Exposure as rank':est(main,'ns','rk'),'Exposure in levels':est(main,'ns','raw'),'Binary exposure (above median)':est(main,'ns','bin'),
 'Drop Hanoi, HCMC, Da Nang':est(main[~main.code.isin([1,2,4])],'ns'),'Unweighted':est(main,'ns',w=None),
 '2023 only':est(main[main.year!=2024],'ns',post=(2023,)),'2024 only':est(main[main.year!=2023],'ns',post=(2024,)),
 'Drop 2021 (pre-period 2020, 2022)':est(main[main.year!=2021],'ns'),'Long panel 2017-2024 (fraud provinces 2018 dropped)':est(c[~((c.year==2018)&c.code.isin([5,14,23]))],'ns'),
 'Literature minus mathematics (within candidate)':est(main,'dns')}
R['rob']=rob
g=pd.read_csv('../data/cells_grp.csv'); g=g[(g.year>=2020)&(g.year<=2024)]; g['dns']=g.ns-g.nsm
for a,bb in [('natA','soc'),('natD','soc'),('natA','natD')]:
    d=g[g.grp.isin([a,bb])].copy(); d['nat']=(d.grp==a).astype(int)
    R[f'grp_{a}_{bb}']={y:est(d,y) for y in ['ns','nsm','dns','bot20']}
m3=pd.read_csv('../data/cells_mter.csv'); m3=m3[(m3.year>=2020)&(m3.year<=2024)]; m3['dns']=m3.ns-m3.nsm
R['mter']={int(t):{y:est(m3[m3.mter==t],y) for y in ['ns','dns','bot20']} for t in [1,2,3]}
# Honest DiD, relative magnitudes: event study 2020-2024 ns
d=main.copy(); yrs=[2020,2021,2023,2024]
for t in yrs: d[f'e{t}']=d.nat*d.lai*(d.year==t)
m=pf.feols('ns ~ '+'+'.join(f'e{t}' for t in yrs)+f' | {FE}',data=d,weights='n',vcov=V)
b=m.coef(); Vc=m._vcov; idx=list(b.index)
avg=np.array([0,0,.5,.5]); bpost=float(avg@b.values); sepost=float(np.sqrt(avg@Vc@avg))
pre=[b['e2020']-b['e2021'], b['e2021']-0.0]; Mpre=float(max(abs(x) for x in pre))
hd={}
for Mbar in [0,0.25,0.5,1.0,1.5,2.0]:
    hd[Mbar]=[bpost-Mbar*Mpre-1.96*sepost, bpost+Mbar*Mpre+1.96*sepost]
R['honest']={'bpost':bpost,'sepost':sepost,'Mpre':Mpre,'bounds':hd,'es':{k:[float(b[k]),float(m.se()[k])] for k in idx}}
# Romano-Wolf stepdown with wild cluster bootstrap (unrestricted, Rademacher), 4 outcomes
outs=['ns','bot20','top20','top10']; d=main.copy(); d['T']=d.nat*d.lai*d.year.isin([2023,2024])
fits={};B={};T0={}
for y in outs:
    mm=pf.feols(f'{y} ~ T | {FE}',data=d,weights='n',vcov=V); B[y]=float(mm.coef().iloc[0]); T0[y]=abs(float(mm.tstat().iloc[0])); d[f'f_{y}']=mm.predict(); d[f'u_{y}']=d[y]-d[f'f_{y}']
rng=np.random.default_rng(7); codes=d.code.unique(); TS=[]
for r in range(499):
    w=d.code.map(dict(zip(codes,rng.choice([-1,1],len(codes))))); row={}
    for y in outs:
        d['ys']=d[f'f_{y}']+d[f'u_{y}']*w; mm=pf.feols(f'ys ~ T | {FE}',data=d,weights='n',vcov=V)
        row[y]=abs((float(mm.coef().iloc[0])-B[y])/float(mm.se().iloc[0]))
    TS.append(row)
TS=pd.DataFrame(TS); order=sorted(outs,key=lambda y:-T0[y]); pv={}; prev=0
for i,y in enumerate(order):
    mx=TS[order[i:]].max(axis=1); pr=float((mx>=T0[y]).mean()); prev=max(prev,pr); pv[y]=prev
R['rw']={'p':pv,'t':T0,'b':B}
# wild cluster bootstrap p for main per outcome (unrestricted symmetric)
R['wcb_unres']={y:float((TS[y]>=T0[y]).mean()) for y in outs}
json.dump(R,open('../out/R3.json','w'),indent=1)
import pprint; pprint.pprint(R,width=160)
