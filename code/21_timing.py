import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv')
p=pd.read_csv('../data/provinces_trends2.csv')
iso={g:n for g,n,v in json.load(open('../data/trends_chatgpt_2022-12_2024-06.json'))}
n2c=dict(zip(p.name,p.code)); late=json.load(open('../data/trends_late.json'))
p['late']=p.code.map({n2c[iso[g]]:v for g,v in late.items()})
z=lambda x:(np.log(x)-np.log(x).mean())/np.log(x).std()
p['z23']=z(p.chatgpt_early); p['z24']=z(p.late); p['dz']=p.z24-p.z23
print('corr z23 z24',np.corrcoef(p.z23,p.z24)[0,1].round(3),'sd dz',p.dz.std().round(3))
c=c.merge(p[['code','z23','z24','dz']],on='code'); m=c[(c.year>=2020)&(c.year<=2024)].copy()
m['zt']=np.where(m.year==2023,m.z23,np.where(m.year==2024,m.z24,0))
out={}
def f(fml,d=m):
    r=pf.feols(fml+f' | {FE}',data=d,weights='n',vcov=V); return {k:(round(b,4),round(s,4),round(pv,3)) for k,b,s,pv in zip(r.coef().index,r.coef(),r.se(),r.pvalue())}
for y in ['ns','diff','bot20']:
    m['T']=m.nat*m.zt; out['cohort_'+y]=f(f'{y} ~ T')
# timing: separate main exposure (lai) post and the 2024 change in relative exposure
m['Tmain']=m.nat*m.lai*m.year.isin([2023,2024]); m['T24']=m.nat*m.dz*(m.year==2024)
for y in ['ns','diff']:
    out['timing_'+y]=f(f'{y} ~ Tmain + T24')
b,s,_=out['cohort_ns']['T']; out['cohort_ns_tost']=(round(1-norm.cdf((b+0.015)/s),4),round(norm.cdf((b-0.015)/s),4))
json.dump(out,open('../out/timing.json','w'),indent=1); print(json.dumps(out))
