import pandas as pd, numpy as np, pyfixest as pf, warnings, json; warnings.filterwarnings('ignore')
FE='code^year + code^nat + year^nat'; V={'CRV1':'code'}
c=pd.read_csv('../data/cells_track.csv'); m=c[(c.year>=2020)&(c.year<=2024)].copy()
m['T']=m.nat*m.lai*m.year.isin([2023,2024]); m['tt']=(m.year-2022)*m.nat
R={}
f=pf.feols(f'ns ~ T | {FE} + code^nat[tt]' ,data=m,weights='n',vcov=V) if False else None
# province-track linear trends via interaction terms: include code-specific slope on tt using fixef slopes syntax
try:
    f=pf.feols(f'ns ~ T | code^year + code^nat + year^nat + code[tt]',data=m,weights='n',vcov=V); R['trend']=[float(f.coef().iloc[0]),float(f.se().iloc[0])]
except Exception as e: R['trend_err']=str(e)
# long panel with trends estimated over 2017-2022 too
L=c[~((c.year==2018)&c.code.isin([5,14,23]))&(c.year<=2024)].copy(); L['T']=L.nat*L.lai*L.year.isin([2023,2024]); L['tt']=(L.year-2022)*L.nat
try:
    f=pf.feols(f'ns ~ T | code^year + code^nat + year^nat + code[tt]',data=L,weights='n',vcov=V); R['trend_long']=[float(f.coef().iloc[0]),float(f.se().iloc[0])]
except Exception as e: R['trendL_err']=str(e)
ict=pd.read_csv('../data/provinces_ict.csv').set_index('code'); bb=np.log(ict[['brcd','brdd','mob']].clip(lower=.5)).mean(1); bb=(bb-bb.mean())/bb.std()
m['bb']=m.code.map(bb); mm=m.dropna(subset=['bb']).copy()
for t in [2020,2021,2023,2024]: mm[f'b{t}']=mm.bb*mm.nat*(mm.year==t)
f=pf.feols('ns ~ T + b2020+b2021+b2023+b2024 | '+FE,data=mm,weights='n',vcov=V); R['bbctrl']=[float(f.coef()['T']),float(f.se()['T'])]
json.dump(R,open('../out/R7.json','w'),indent=1); print(R)
