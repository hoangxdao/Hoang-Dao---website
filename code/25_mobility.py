import pandas as pd, numpy as np, json, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
mob=pd.concat([pd.read_csv(f'../data/mobility_dl/{y}_VN_Region_Mobility_Report.csv') for y in (2020,2021,2022)])
mob=mob[mob.iso_3166_2_code.notna()]; mob['date']=pd.to_datetime(mob.date)
iso={g:n for g,n,v in json.load(open('../data/trends_chatgpt_2022-12_2024-06.json'))}
p=pd.read_csv('../data/provinces.csv'); n2c=dict(zip(p.name,p.code))
mob['code']=mob.iso_3166_2_code.map(lambda g: n2c.get(iso.get(g)))
print('provinces mapped', mob.code.nunique(), 'unmapped', mob[mob.code.isna()].iso_3166_2_code.unique()[:5])
rows=[]
for yr,(a,b) in {2020:('2020-02-15','2020-06-30'),2021:('2020-09-01','2021-06-30'),2022:('2021-09-01','2022-06-30')}.items():
    w=mob[(mob.date>=a)&(mob.date<=b)].groupby('code')[['residential_percent_change_from_baseline','workplaces_percent_change_from_baseline']].mean().reset_index()
    w['year']=yr; rows.append(w)
M=pd.concat(rows).rename(columns={'residential_percent_change_from_baseline':'res','workplaces_percent_change_from_baseline':'work'})
M.to_csv('../data/mobility_province_cohort.csv',index=False)
print(M.groupby('year')[['res','work']].describe().round(1).T)
c=pd.read_csv('../data/cells_track.csv'); m=c[c.year.between(2020,2024)].merge(M[['code','year','res']],on=['code','year'],how='left')
m['res']=m.res.fillna(0)   # 2023-2024: no disruption
m['T']=m.nat*m.lai*m.year.isin([2023,2024]); m['natres']=m.nat*m.res
out={}
f=pf.feols(f'ns ~ T + natres | {FE}',data=m,weights='n',vcov=V); out['main_ctrl']=(round(f.coef()['T'],4),round(f.se()['T'],4),round(f.coef()['natres'],5),round(f.se()['natres'],5))
b,s=f.coef()['T'],f.se()['T']; out['tost']=(round(1-norm.cdf((b+0.015)/s),4),round(norm.cdf((b-0.015)/s),4))
# event study with control
for ctrl in ['', ' + natres']:
    for y in [2020,2021,2023,2024]: m[f'e{y}']=m.nat*m.lai*(m.year==y)
    f=pf.feols(f'ns ~ e2020 + e2021 + e2023 + e2024{ctrl} | {FE}',data=m,weights='n',vcov=V)
    out['event'+(ctrl or '_none')]={k:(round(f.coef()[k],4),round(f.se()[k],4)) for k in ['e2020','e2021','e2023','e2024']}
print(json.dumps(out,indent=0)); json.dump(out,open('../out/mobility.json','w'))
