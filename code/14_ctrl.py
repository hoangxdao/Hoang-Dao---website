import pandas as pd,numpy as np,pyfixest as pf,json,warnings;warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat';V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv'); m=c[(c.year>=2020)&(c.year<=2024)].copy()
b=c[(c.year>=2020)&(c.year<=2022)].groupby('code').apply(lambda x: pd.Series({'eng0':np.average(x.pre,weights=x.n),'math0':np.average(x.prm,weights=x.n),'logN0':np.log(x.N_all.mean())}))
b=(b-b.mean())/b.std(); m=m.join(b,on='code'); m['T']=m.nat*m.lai*m.year.isin([2023,2024])
X=[]
for v in ['eng0','math0','logN0']:
    for t in [2020,2021,2023,2024]:
        m[f'{v}_{t}']=m[v]*m.nat*(m.year==t); X.append(f'{v}_{t}')
r={}
for y in ['ns','bot20','top10']:
    f=pf.feols(f'{y} ~ T + '+'+'.join(X)+f' | {FE}',data=m,weights='n',vcov=V); r[y]=[float(f.coef()['T']),float(f.se()['T']),float(f.pvalue()['T'])]
pv=c[(c.year>=2020)&(c.year<=2022)].groupby('code').apply(lambda x: pd.Series({'eng':np.average(x.pre,weights=x.n),'math':np.average(x.prm,weights=x.n),'lit':np.average(x.pr,weights=x.n),'natsh':(x.n*x.nat).sum()/x.n.sum(),'logN':np.log(x.N_all.mean()),'lai':x.lai.iloc[0]}))
r['corr']=pv.corr()['lai'].round(2).to_dict()
json.dump(r,open('../out/R4.json','w'),indent=1); print(r)
