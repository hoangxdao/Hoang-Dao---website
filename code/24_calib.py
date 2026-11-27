import numpy as np, json
rng=np.random.default_rng(20261128); N=200000
# plausible ranges (illustrative): adoption gap phi, usage gradient du per SD exposure, homework-weight ratio r
phi=rng.uniform(0.2,0.8,N); du=rng.uniform(0.05,0.25,N); r=rng.uniform(1.0,1.3,N)
ratio=1-phi                      # G(V_h)/G(V_l)
phi_eff=1-r*ratio                # Prop 2 with weight ratio r
out={}
for lab,tl in [('event',0.0091),('honest',0.022)]:
    for D in [0.2,0.1,0.05]:
        excl=(phi_eff>0)&(D*phi_eff*du>tl)
        out[f'{lab}_D{D}']=round(excl.mean(),3)
    pos=phi_eff>0
    dmin=np.where(pos, tl/(phi_eff*du), np.inf)
    out[f'{lab}_median_Dmin']=round(float(np.median(dmin)),3)
    out[f'{lab}_p25_Dmin']=round(float(np.quantile(dmin,0.25)),3)
    out[f'{lab}_p75_Dmin']=round(float(np.quantile(dmin,0.75)),3)
out['share_phi_eff_nonpos']=round((phi_eff<=0).mean(),3)
print(json.dumps(out)); json.dump(out,open('../out/calib.json','w'))
