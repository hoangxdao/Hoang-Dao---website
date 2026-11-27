import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv')
pre=c[c.year.between(2020,2022)]
w=lambda d,v: np.average(d[v],weights=d.n)
pv=pre.groupby('code').apply(lambda d: pd.Series({'eng':w(d,'pre'),'mat':w(d,'prm'),'logn':np.log(d.n.sum()),'lai':d.lai.iloc[0]})).reset_index()
ict=pd.read_csv('../data/provinces_ict.csv'); print(ict.columns.tolist())
z=lambda x:(x-x.mean())/x.std()
ict['bb']=z(z(ict.mob)+z(ict.brdd)+z(ict.brcd))
pv=pv.merge(ict[['code','bb']],on='code',how='left')
out={}
for name,cols in [('eng_mat_size',['eng','mat','logn']),('eng_mat_size_bb',['eng','mat','logn','bb'])]:
    d=pv.dropna(subset=cols).copy()
    X=np.column_stack([np.ones(len(d))]+[d[k] for k in cols]); beta=np.linalg.lstsq(X,d.lai,rcond=None)[0]
    d['res']=z(d.lai-X@beta); r2=1-np.var(d.lai-X@beta)/np.var(d.lai)
    m=c[c.year.between(2020,2024)].merge(d[['code','res']],on='code')
    m['T']=m.nat*m.res*m.year.isin([2023,2024])
    f=pf.feols(f'ns ~ T | {FE}',data=m,weights='n',vcov=V); b,s=f.coef()['T'],f.se()['T']
    out[name]=dict(b=round(b,4),s=round(s,4),r2=round(r2,2),n=int(d.shape[0]),p_loss=round(1-norm.cdf((b+0.015)/s),4),p_gain=round(norm.cdf((b-0.015)/s),4))
print(json.dumps(out)); json.dump(out,open('../out/resid.json','w'))
