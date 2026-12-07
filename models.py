"""Trial states and local energies in atomic/reduced units. Arrays end in coordinate dimension."""
import numpy as np
from scipy.special import logsumexp

def harmonic(d, alpha):
    def logpsi(x): return -alpha*np.sum(x*x, axis=-1)
    def energy(x): return d*alpha+(0.5-2*alpha**2)*np.sum(x*x, axis=-1)
    return logpsi, energy

def double_well(alpha,beta,h=1e-4):
    def logpsi(x): return -alpha*(x[...,0]**2-beta)**2
    def energy(x):
        l=logpsi(x)
        lap=(np.expm1(logpsi(x+h)-l)+np.expm1(logpsi(x-h)-l))/h**2
        return -0.5*lap+(x[...,0]**2-1.5)**2
    return logpsi,energy

def hydrogen(zeta,a=0.,b=0.,R=1.4):
    nuclei=np.array([[-R/2,0,0],[R/2,0,0]])
    def geometry(x):
        e=x.reshape(x.shape[:-1]+(2,3))
        dr=e[..., :,None,:]-nuclei
        r=np.maximum(np.linalg.norm(dr,axis=-1),1e-12)
        v=e[...,0,:]-e[...,1,:]
        s=np.maximum(np.linalg.norm(v,axis=-1),1e-12)
        return dr,r,v,s
    def logpsi(x):
        _,r,_,s=geometry(x)
        return logsumexp(-zeta*r,axis=-1).sum(axis=-1)+a*s/(1+b*s)
    def energy(x):
        dr,r,v,s=geometry(x)
        w=np.exp(-zeta*r-logsumexp(-zeta*r,axis=-1,keepdims=True))
        grad=-zeta*np.sum(w[...,None]*dr/r[...,None],axis=-2)
        lap=np.sum(w*(zeta*zeta-2*zeta/r),axis=(-1,-2))
        up=a/(1+b*s)**2; upp=-2*a*b/(1+b*s)**3
        jgrad=up[...,None]*v/s[...,None]
        lap+=2*(upp+2*up/s+up**2)+2*np.sum((grad[...,0,:]-grad[...,1,:])*jgrad,axis=-1)
        return -0.5*lap-np.sum(1/r,axis=(-1,-2))+1/s+1/R
    return logpsi,energy
