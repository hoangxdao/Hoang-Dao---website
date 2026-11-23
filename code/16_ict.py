import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
ict=pd.read_csv('../data/provinces_ict.csv').set_index('code')
c=pd.read_csv('../data/cells_track.csv'); m=c[(c.year>=2020)&(c.year<=2024)&c.code.isin(ict.dropna().index)].copy()
lai=m.groupby('code').lai.first()
z=lambda s:(s-s.mean())/s.std()
X=pd.DataFrame({'lai':lai})
for v in ['brcd','brdd','mob','inet','hh']:
    X[v]=z(np.log(ict.loc[lai.index,v].clip(lower=0.5)))
X['bbidx']=z(X[['brcd','brdd','mob']].mean(1))
R={'corr':X.corr()['lai'].round(3).to_dict()}
import statsmodels.formula.api as smf
fs=smf.ols('lai~bbidx',X).fit(cov_type='HC1'); R['fs_cross']=[fs.params['bbidx'],fs.bse['bbidx'],fs.fvalue,fs.rsquared]
fs2=smf.ols('lai~brcd+brdd+mob',X).fit(cov_type='HC1'); R['fs_cross3']=[fs2.fvalue,fs2.rsquared]
m['bb']=m.code.map(X.bbidx); m['P']=m.year.isin([2023,2024]).astype(int)
m['T']=m.nat*m.lai*m.P; m['Zb']=m.nat*m.bb*m.P
ols=pf.feols(f'ns ~ T | {FE}',data=m,weights='n',vcov=V); R['ols_sample']=[float(ols.coef().iloc[0]),float(ols.se().iloc[0])]
rf=pf.feols(f'ns ~ Zb | {FE}',data=m,weights='n',vcov=V); R['reduced']=[float(rf.coef().iloc[0]),float(rf.se().iloc[0])]
fst=pf.feols(f'T ~ Zb | {FE}',data=m,weights='n',vcov=V); R['fs_cell']=[float(fst.coef().iloc[0]),float(fst.se().iloc[0]),float(fst.tstat().iloc[0])**2]
iv=pf.feols(f'ns ~ 1 | {FE} | T ~ Zb',data=m,weights='n',vcov=V); R['iv']=[float(iv.coef().iloc[0]),float(iv.se().iloc[0])]
for y in ['dns','bot20']:
    if y=='dns': m['dns']=m.ns-m.nsm
    ivy=pf.feols(f'{y} ~ 1 | {FE} | T ~ Zb',data=m,weights='n',vcov=V); R['iv_'+y]=[float(ivy.coef().iloc[0]),float(ivy.se().iloc[0])]
json.dump(R,open('../out/R6.json','w'),indent=1,default=float); import pprint; pprint.pprint(R)
