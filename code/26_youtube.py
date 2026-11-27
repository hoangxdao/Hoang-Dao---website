import pandas as pd, numpy as np, json, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
iso={g:n for g,n,v in json.load(open('../data/trends_chatgpt_2022-12_2024-06.json'))}
p=pd.read_csv('../data/provinces.csv'); n2c=dict(zip(p.name,p.code))
yt=json.load(open('../data/trends_youtube.json')); p['yt']=p.code.map({n2c[iso[g]]:v for g,v in yt.items()})
p['zyt']=(np.log(p.yt)-np.log(p.yt).mean())/np.log(p.yt).std()
c=pd.read_csv('../data/cells_track.csv'); m=c[c.year.between(2020,2024)].merge(p[['code','zyt']],on='code')
print('n prov',p.yt.notna().sum(),' corr with baseline log exposure', round(np.corrcoef(np.log(p.yt), np.log(p.ai))[0,1],2))
out={}
for y in ['ns','nsm','bot20']:
    m['T']=m.nat*m.zyt*m.year.isin([2023,2024]); f=pf.feols(f'{y} ~ T | {FE}',data=m,weights='n',vcov=V); b,s=f.coef()['T'],f.se()['T']
    out[y]=(round(b,4),round(s,4),round(1-norm.cdf((b+0.015)/s),4),round(norm.cdf((b-0.015)/s),4))
for yy in [2020,2021,2023,2024]: m[f'e{yy}']=m.nat*m.zyt*(m.year==yy)
f=pf.feols(f'ns ~ e2020 + e2021 + e2023 + e2024 | {FE}',data=m,weights='n',vcov=V); out['event']={k:(round(f.coef()[k],4),round(f.se()[k],4)) for k in ['e2020','e2021','e2023','e2024']}
print(json.dumps(out)); json.dump(out,open('../out/youtube.json','w'))
