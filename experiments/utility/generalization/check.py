"""Exact integer cross-products for the diagonal fixture and negative controls."""
from run import groups
from plan import choose,route,menus,nnls
import numpy as np

def gates(w,n,r,c,delta):
    # Deviations at (0,0) and any missing diagonal entries. All clients identical.
    first=(4096*delta*n)**2
    p=first+max(r-c,0)*(4096**2*n)**2
    tail=1<<47
    trace=w*tail+(1<<48)
    den=n*n<<64
    return p*500**2<=den,w*500**2*(tail*p+(first<<48))<=trace*den

for (w,n),rs in groups.items():
    for c in rs:
        for r in rs:
            assert gates(w,n,r,c,512)==(c>=r,c>=r)
        assert gates(w,n,c,c,1600)==(True,False)
        assert gates(w,n,c,c,2300)==(False,False)
    assert choose(rs,lambda m:1)==[max(rs)]
    for m in menus(rs):
        assert len(m)<=2 and all(route(m,r)>=r for r in rs)
assert np.allclose(nnls([[1,1],[1,2]],[2,1]),[1.5,0])
print('PASS 72 rank/capacity gates, 48 negative controls, menu and fit checks')
