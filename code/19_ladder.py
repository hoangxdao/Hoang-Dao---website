import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
cols=['SBD','year','Toan','NguVan','NgoaiNgu','VatLy','HoaHoc','SinhHoc','LichSu','DiaLy']
d=pd.read_parquet('../data/candidates.parquet',columns=cols); d=d[(d.year>=2020)&(d.year<=2024)]
d['code']=d.SBD.str[:2].astype(int)
nat=d[['VatLy','HoaHoc','SinhHoc']].notna().all(1); soc=d[['LichSu','DiaLy']].notna().all(1)
d=d[nat^soc].dropna(subset=['Toan','NguVan']).copy(); d['nat']=nat[d.index].astype(int)
N=d.groupby('year').NguVan.transform('size')
for s in ['NguVan','Toan','NgoaiNgu','VatLy','HoaHoc']: d['pr_'+s]=d.groupby('year')[s].rank(pct=True)
d['ns']=norm.ppf(d.pr_NguVan-0.5/N); d['nsm']=norm.ppf(d.pr_Toan-0.5/N); d['dns']=d.ns-d.nsm
d['gap']=-d[['pr_VatLy','pr_HoaHoc']].mean(1)
n=d[d.nat==1].dropna(subset=['gap']).copy()
n['rung']=n.groupby('year').gap.transform(lambda x: pd.qcut(x,4,labels=False))+1
p=pd.read_csv('../data/provinces.csv').set_index('code'); la=np.log(p.ai); z=(la-la.mean())/la.std(); n['lai']=n.code.map(z)
cells=n.groupby(['code','year','rung']).agg(ns=('ns','mean'),dns=('dns','mean'),nsm=('nsm','mean'),n=('ns','size'),lai=('lai','first')).reset_index()
FE='code^year + code^rung + year^rung'; V={'CRV1':'code'}; R={}
cells['P']=cells.year.isin([2023,2024]).astype(int)
for r in [2,3,4]: cells[f'T{r}']=(cells.rung==r)*cells.lai*cells.P
for y in ['ns','dns','nsm']:
    f=pf.feols(f'{y} ~ T2+T3+T4 | {FE}',data=cells,weights='n',vcov=V); R[y]={k:[float(b),float(s)] for k,b,s in zip(f.coef().index,f.coef(),f.se())}
# linear ladder slope: rung index
cells['Tl']=(cells.rung-1)*cells.lai*cells.P
for y in ['ns','dns']:
    f=pf.feols(f'{y} ~ Tl | {FE}',data=cells,weights='n',vcov=V); R[y+'_slope']=[float(f.coef().iloc[0]),float(f.se().iloc[0])]
json.dump(R,open('../out/R9.json','w'),indent=1); import pprint; pprint.pprint(R)
for t in [2020,2021,2023,2024]: cells[f'e{t}']=(cells.rung-1)*cells.lai*(cells.year==t)
for y in ['ns','dns','nsm']:
    f=pf.feols(f'{y} ~ e2020+e2021+e2023+e2024 | {FE}',data=cells,weights='n',vcov=V); print(y,{k:(round(b,4),round(s,4)) for k,b,s in zip(f.coef().index,f.coef(),f.se())})
