import unittest
import numpy as np
from models import harmonic,double_well,hydrogen
from sampler import sample
class Tests(unittest.TestCase):
    def test_exact_oscillators(self):
        for d in (1,2): np.testing.assert_allclose(harmonic(d,.5)[1](np.ones((8,d))),d/2)
    def test_double_well(self):
        x=np.array([[.1],[.7],[1.4]]); a,b=.4,1.2; t=x[:,0]; g=-4*a*t*(t*t-b); gp=-4*a*(3*t*t-b)
        np.testing.assert_allclose(double_well(a,b)[1](x),-.5*(gp+g*g)+(t*t-1.5)**2,atol=2e-6)
    def test_hydrogen_laplacian(self):
        x=np.array([[.2,.4,.3,-.6,.8,-.2]]);h=1e-4
        for a,b in [(0.,0.),(.5,.5)]:
            log,e=hydrogen(1.2,a,b); l=log(x);lap=0
            for j in range(6):
                dx=np.eye(6)[j]*h;lap+=(np.expm1(log(x+dx)-l)+np.expm1(log(x-dx)-l))/h**2
            r=x.reshape(2,3); V=-sum(np.linalg.norm(v-n)**-1 for v in r for n in [np.array([-.7,0,0]),np.array([.7,0,0])])+1/np.linalg.norm(r[0]-r[1])+1/1.4
            np.testing.assert_allclose(e(x),-.5*lap+V,atol=2e-6)
    def test_sampler(self):
        r=sample(*harmonic(1,.5),1,2000,20);self.assertAlmostEqual(r['mean'],.5);self.assertTrue(0<r['acceptance']<1)
