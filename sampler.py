"""Parallel independent random-walk Metropolis chains; adaptation only during burn-in."""
import numpy as np

def sample(logpsi,energy,d,n,blocks,seed=42,chains=20,burn=500):
    if n% (chains*blocks): raise ValueError('n must be divisible by chains*blocks')
    rng=np.random.default_rng(seed); x=rng.normal(size=(chains,d)); lp=logpsi(x); step=1.; accepted=0
    def move(x,lp,step):
        y=x+rng.uniform(-step,step,x.shape); ly=logpsi(y)
        ok=np.log(rng.random(chains))<2*(ly-lp)
        return np.where(ok[:,None],y,x),np.where(ok,ly,lp),ok.sum()
    for i in range(burn):
        x,lp,k=move(x,lp,step); accepted+=k
        if (i+1)%50==0:
            step*=np.exp(np.clip(accepted/(50*chains)-.5,-.4,.4)); accepted=0
    accepted=0; values=[]
    for i in range(n//chains):
        x,lp,k=move(x,lp,step); accepted+=k; values.append(energy(x))
    v=np.asarray(values); bm=v.reshape(blocks,-1).mean(axis=1)
    return dict(mean=float(v.mean()),stderr=float(bm.std(ddof=1)/np.sqrt(blocks)),acceptance=accepted/n,step=step,values=v.ravel())
