import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv')
for y,k in [(2018,5),(2018,14),(2018,23)]: c=c[~((c.year==y)&(c.code==k))]
p=pd.read_csv('../data/provinces_trends2.csv')
ser={'ChatGPT|74':'edu','ChatGPT|958':'jobedu','chatgpt_space':'space','chatgpt_viet':'viet','vanmau_pre':'vanmau','chatgpt_early':'early'}
for k,v in ser.items():
    x=np.log(p[k]+1) if (p[k]==0).any() else np.log(p[k])
    p['z_'+v]=(x-x.mean())/x.std()
    p['zero_'+v]=(p[k]==0).astype(int)
c=c.merge(p[['code']+[f'z_{v}' for v in ser.values()]+[f'zero_{v}' for v in ser.values()]],on='code')
main=c[(c.year>=2020)&(c.year<=2024)].copy()
out={}
def est(df,y,x,extra=''):
    d=df.copy(); d['T']=d.nat*d[x]*d.year.isin([2023,2024])
    f=f'{y} ~ T{extra} | {FE}'
    m=pf.feols(f,data=d,weights='n',vcov=V); b,s=m.coef()['T'],m.se()['T']
    return dict(b=round(b,4),s=round(s,4),p=round(m.pvalue()['T'],3),ni=round(1-norm.cdf((b+0.015)/s),4),n_prov=d.code.nunique())
for v in ser.values():
    out[v]={y:est(main,y,'z_'+v) for y in ['ns','diff','bot20']}
# horse race: main lai plus edu-specific
main['T2']=main.nat*main.z_viet*main.year.isin([2023,2024])
m=pf.feols(f'ns ~ T + T2 | {FE}',data=main.assign(T=main.nat*main.lai*main.year.isin([2023,2024])),weights='n',vcov=V)
out['horse_lai_viet']={k:(round(b,4),round(s,4)) for k,b,s in zip(m.coef().index,m.coef(),m.se())}
# vanmau heterogeneity: lai effect in high vs low pre-AI model-essay demand
main['hiVM']=(main.z_vanmau>main.groupby('code').z_vanmau.first().median()).astype(int)
for h in [0,1]:
    out[f'vm{h}']={y:est(main[main.hiVM==h],y,'lai') for y in ['ns','diff']}
json.dump(out,open('../out/trends2.json','w'),indent=1); print(json.dumps(out,indent=1))
