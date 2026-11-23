import pandas as pd, numpy as np
cols=['SBD','year','Toan','NguVan','NgoaiNgu','MaMonNgoaiNgu','VatLy','HoaHoc','SinhHoc','LichSu','DiaLy','GDCD']
d=pd.read_parquet('../data/candidates.parquet',columns=cols); d=d[(d.year>=2017)&(d.year<=2024)]
d['code']=d.SBD.str[:2].astype(int)
p=pd.read_csv('../data/provinces.csv'); d=d.merge(p[['code','ai']],on='code')
nat=d[['VatLy','HoaHoc','SinhHoc']].notna().all(axis=1); soc=d[['LichSu','DiaLy']].notna().all(axis=1)
d['all_cand']=1
tot=d.groupby(['code','year']).size().rename('N_all')
d=d[(nat^soc)].dropna(subset=['Toan','NguVan']).copy()
d['nat']=nat[d.index].astype(int)
for s in ['NguVan','Toan','NgoaiNgu','VatLy','HoaHoc','LichSu','DiaLy']:
    d['pr_'+s]=d.groupby('year')[s].rank(pct=True,method='average')
# orientation within natural track using non-literature papers only
d['sci']=d[['pr_VatLy','pr_HoaHoc']].mean(axis=1)
d['grp']=np.where(d.nat==0,'soc',np.where(d.pr_NgoaiNgu.isna(),'natA',np.where(d.sci>=d.pr_NgoaiNgu,'natA','natD')))
d['eng_en']=(d.MaMonNgoaiNgu.astype(str).str.upper().str.strip()=='N1').astype(float)
d['mter']=pd.qcut(d.groupby('year').pr_Toan.rank(pct=True),3,labels=[1,2,3]).astype(int)
for q in range(10): d[f'dec{q}']=((d.pr_NguVan>q/10)&(d.pr_NguVan<=(q+1)/10)).astype(float)
d['bot20']=(d.pr_NguVan<=0.2).astype(float); d['top20']=(d.pr_NguVan>0.8).astype(float); d['top10']=(d.pr_NguVan>0.9).astype(float)
d['diff']=d.pr_NguVan-d.pr_Toan
from scipy.stats import norm
N=d.groupby('year').pr_NguVan.transform('size')
d['ns']=norm.ppf(d.pr_NguVan - 0.5/N)
d['zr']=d.groupby('year').NguVan.transform(lambda x:(x-x.mean())/x.std())
d['nsm']=norm.ppf(d.pr_Toan - 0.5/N)
d['lt5']=(d.NguVan<5).astype(float); d['ge8']=(d.NguVan>=8).astype(float)
la=np.log(p.set_index('code').ai); z=(la-la.mean())/la.std(); d['lai']=d.code.map(z)
agg=dict(pr=('pr_NguVan','mean'),prm=('pr_Toan','mean'),pre=('pr_NgoaiNgu','mean'),diff=('diff','mean'),ns=('ns','mean'),zr=('zr','mean'),nsm=('nsm','mean'),bot20=('bot20','mean'),top20=('top20','mean'),top10=('top10','mean'),
         lt5=('lt5','mean'),ge8=('ge8','mean'),raw=('NguVan','mean'),n=('pr_NguVan','size'),lai=('lai','first'),**{f'dec{q}':(f'dec{q}','mean') for q in range(10)})
c=d.groupby(['code','year','nat']).agg(**agg).reset_index().merge(tot.reset_index(),on=['code','year'])
c.to_csv('../data/cells_track.csv',index=False)
g=d.groupby(['code','year','grp']).agg(**agg).reset_index(); g.to_csv('../data/cells_grp.csv',index=False)
m=d.groupby(['code','year','nat','mter']).agg(**agg).reset_index(); m.to_csv('../data/cells_mter.csv',index=False)
print(c.groupby(['year','nat']).n.sum().unstack()); print(g.groupby(['year','grp']).n.sum().unstack())
