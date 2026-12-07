import argparse,itertools,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from models import harmonic,double_well,hydrogen
from sampler import sample

def run(name,quick,seed):
    out=Path(__file__).parent/'results'/name; out.mkdir(parents=True,exist_ok=True)
    if name.startswith('harmonic'):
        d=int(name[-1]); factory=lambda p:harmonic(d,*p); grid=[(a,) for a in np.linspace(.3,.7,25)]; n,blocks=100000,100; ref=d/2
    elif name=='double_well':
        d=1; factory=lambda p:double_well(*p); grid=list(itertools.product(np.linspace(.3,1.2,10),np.linspace(.8,2.2,10))); n,blocks=10000,50
        x=np.linspace(-6,6,4001)[1:-1]; h=x[1]-x[0]; ref=float(eigh_tridiagonal(1/h**2+(x*x-1.5)**2,np.full(len(x)-1,-.5/h**2),select='i',select_range=(0,0))[0][0])
    else:
        d=6; factory=lambda p:hydrogen(*p); n,blocks=20000,50; ref=-1.17447
        z=np.linspace(.5,2,16)
        grid=[(v,0.,0.) for v in z] if name=='h2_plain' else list(itertools.product(z,[.25,.5,1.,1.5],[0.,.5,1.,1.5]))
    if quick:
        n=2000; blocks=20
        if name=='h2_jastrow': grid=list(itertools.product([.8,1.2,1.6],[.25,.5,1.],[0.,.5,1.]))
    rows=[]; best=None
    for i,p in enumerate(grid):
        res=sample(*factory(p),d,n,blocks,seed+i)
        row=[*p,res['mean'],res['stderr'],res['acceptance'],res['step']]; rows.append(row)
        if best is None or res['mean']<best[1]['mean']: best=(p,res)
    headers=({'double_well':['alpha','beta'],'h2_plain':['zeta','a','b'],'h2_jastrow':['zeta','a','b']}.get(name,['alpha']))+['energy','stderr','acceptance','step']
    with (out/'sweep.csv').open('w') as f: w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    p,res=best; final=sample(*factory(p),d,n*2,blocks,seed+100000)
    np.savetxt(out/'local_energy.csv',final['values'],header='local_energy',comments='')
    summary={'parameters':list(p),'scan_energy':res['mean'],'independent_energy':final['mean'],'stderr':final['stderr'],'acceptance':final['acceptance'],'reference':ref,'samples_per_grid_point':n,'blocks':blocks,'quick':quick,'seed':seed}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    r=np.array(rows); fig,ax=plt.subplots()
    if name=='double_well':
        c=ax.tricontourf(r[:,0],r[:,1],r[:,-4],levels=20);fig.colorbar(c,ax=ax,label='Energy');ax.scatter(*p,marker='x',c='red');ax.set(xlabel='alpha',ylabel='beta')
    elif name=='h2_jastrow':
        ax.scatter(r[:,0],r[:,-4],s=12);ax.set(xlabel='zeta (all a,b combinations)',ylabel='Energy')
    else:
        ax.errorbar(r[:,0],r[:,-4],yerr=r[:,-3],fmt='o-');ax.set(xlabel=headers[0],ylabel='Energy')
    if name!='double_well':ax.axhline(ref,ls='--',color='red',label='Reference');ax.legend()
    ax.set_title(name);fig.tight_layout();fig.savefig(out/'energy_sweep.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots();ax.hist(final['values'],bins=70,density=True);ax.axvline(final['mean'],color='black',ls='--',label='Independent mean');ax.set(xlabel='Local energy',ylabel='Probability density',title=name);ax.legend();fig.tight_layout();fig.savefig(out/'local_energy.png',dpi=150);plt.close(fig)
    print(name,summary,flush=True)

if __name__=='__main__':
    names=['harmonic_1','harmonic_2','double_well','h2_plain','h2_jastrow'];p=argparse.ArgumentParser();p.add_argument('--system',choices=['all']+names,default='all');p.add_argument('--quick',action='store_true');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    for name in names if a.system=='all' else [a.system]:run(name,a.quick,a.seed)
