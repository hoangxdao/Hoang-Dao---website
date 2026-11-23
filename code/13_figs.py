import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
R2=json.load(open('../out/R2.json')); R3=json.load(open('../out/R3.json'))
ev=R2['event']; yrs=list(range(2017,2025)); BL='#1f4e79'; OR='#c55a11'
def getev(y): return [ev[y].get(str(t),[0,0])[0] if t!=2022 else 0 for t in yrs],[ev[y].get(str(t),[0,0])[1] if t!=2022 else 0 for t in yrs]
fig,ax=plt.subplots(1,4,figsize=(11,2.9))
for a,(y,t) in zip(ax,[('ns','Literature, mean normal score (SD)'),('bot20','Literature, bottom-20% share'),('top10','Literature, top-10% share'),('nsm','Mathematics placebo (SD)')]):
    b,s=getev(y); a.axhline(0,color='grey',lw=.6); a.axvline(2022.5,color='grey',ls=':',lw=.8); a.axvspan(2016.5,2019.5,color='#f0f0f0')
    a.errorbar(yrs,b,yerr=1.96*np.array(s),fmt='o',color=BL,capsize=2.5,ms=3.5); a.set_title(t,fontsize=8.5); a.set_xticks(yrs); a.set_xticklabels([str(x)[2:] for x in yrs])
fig.tight_layout(); fig.savefig('../out/fig_event.pdf'); fig.savefig('../out/fig_event.png',dpi=200)
# deciles
fig,ax=plt.subplots(figsize=(5,2.8)); d=R2['dec']; q=np.arange(1,11); b=[d[str(i)][0] for i in range(10)]; s=[d[str(i)][1] for i in range(10)]
ax.axhline(0,color='grey',lw=.6); ax.errorbar(q,b,yerr=1.96*np.array(s),fmt='o',color=BL,capsize=2.5,ms=3.5); ax.set_xticks(q); ax.set_xlabel('Decile of the national Literature distribution'); ax.set_ylabel('Change in share')
fig.tight_layout(); fig.savefig('../out/fig_dec.pdf'); fig.savefig('../out/fig_dec.png',dpi=200)
# honest DiD + break-even map
h=R3['honest']; Ms=sorted(float(k) for k in h['bounds']); lo=[h['bounds'][str(m) if str(m) in h['bounds'] else str(int(m)) if float(int(m))==m and str(int(m)) in h['bounds'] else repr(m)][0] for m in Ms]
B=h['bounds']; keys=sorted(B,key=float); Ms=[float(k) for k in keys]; lo=[B[k][0] for k in keys]; hi=[B[k][1] for k in keys]
fig,ax=plt.subplots(1,2,figsize=(9,3))
ax[0].fill_between(Ms,lo,hi,color=BL,alpha=.25); ax[0].plot(Ms,lo,color=BL); ax[0].plot(Ms,hi,color=BL); ax[0].axhline(0,color='grey',lw=.6)
ax[0].set_xlabel(r'$\bar M$ (post-period violation relative to largest pre-period change)'); ax[0].set_ylabel('SD per SD of exposure'); ax[0].set_title('Honest DiD bounds (relative magnitudes)',fontsize=8.5)
phi=np.linspace(0.02,1,200); du=np.linspace(0.01,0.4,200); P,Du=np.meshgrid(phi,du); pen=0.2*P*Du
for thr,ls,lab in [(abs(B['0'][0]),'-','baseline CI'),(abs(B['1.0'][0]),'--',r'honest, $\bar M=1$')]:
    cs=ax[1].contour(P,Du,pen,levels=[thr],colors=[OR],linestyles=[ls]); ax[1].clabel(cs,fmt={thr:lab},fontsize=7)
ax[1].contourf(P,Du,pen>=abs(B['0'][0]),levels=[.5,1.5],colors=['#f4d6c2'],alpha=.6)
ax[1].set_xlabel(r'Adoption gap $\phi$ between low- and high-stakes students'); ax[1].set_ylabel('Usage gap per SD of exposure'); ax[1].set_title('Trial-sized penalty (0.2 SD per user): ruled out in shaded area',fontsize=8.5)
fig.tight_layout(); fig.savefig('../out/fig_bounds.pdf'); fig.savefig('../out/fig_bounds.png',dpi=200)
# national means + fixed cutoff trap
nm=pd.read_csv('../out/national_means.csv',header=[0,1],index_col=0); nm=nm[nm.index<=2024]
fig,ax=plt.subplots(1,2,figsize=(9,2.9))
ax[0].plot(nm.index,nm[('NguVan','nat')],'o-',color=BL,label='Literature, science track',ms=3); ax[0].plot(nm.index,nm[('NguVan','soc')],'s-',color=OR,label='Literature, social track',ms=3)
ax[0].plot(nm.index,nm[('Toan','nat')],'o--',color='grey',label='Mathematics, science track',ms=3); ax[0].axvline(2022.5,color='grey',ls=':'); ax[0].legend(fontsize=7,frameon=False); ax[0].set_title('National mean marks (0 to 10)',fontsize=8.5)
for y,lab,off,col in [('lt5','Share below 5',-.1,BL),('ge8','Share 8 or above',.1,OR)]:
    b,s=getev(y); ax[1].errorbar(np.array(yrs)+off,b,yerr=1.96*np.array(s),fmt='o',capsize=2.5,ms=3.5,label=lab,color=col)
ax[1].axhline(0,color='grey',lw=.6); ax[1].axvline(2022.5,color='grey',ls=':'); ax[1].legend(fontsize=7,frameon=False); ax[1].set_title('Same design, fixed-cutoff outcomes',fontsize=8.5)
fig.tight_layout(); fig.savefig('../out/fig_trends.pdf'); fig.savefig('../out/fig_trends.png',dpi=200)
print('ok')
