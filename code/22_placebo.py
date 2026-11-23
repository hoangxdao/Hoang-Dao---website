import pandas as pd, numpy as np, pyfixest as pf, json, warnings; warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv')
for y,k in [(2018,5),(2018,14),(2018,23)]: c=c[~((c.year==y)&(c.code==k))]
out={}
def ddd(d,post,y='ns'):
    d=d.copy(); d['T']=d.nat*d.lai*d.year.isin(post)
    m=pf.feols(f'{y} ~ T | {FE}',data=d,weights='n',vcov=V); return (round(m.coef()['T'],4),round(m.se()['T'],4),round(m.pvalue()['T'],3))
out['fake2022_on_2020_22']=ddd(c[c.year.between(2020,2022)],[2022])
out['fake2021_22_on_2020_22']=ddd(c[c.year.between(2020,2022)],[2021,2022])
out['fake2019_on_2017_19']=ddd(c[c.year.between(2017,2019)],[2019])
out['2023only_main']=ddd(c[c.year.between(2020,2023)],[2023])
out['2023only_main_diff']=ddd(c[c.year.between(2020,2023)],[2023],'nsm')
print(json.dumps(out))
