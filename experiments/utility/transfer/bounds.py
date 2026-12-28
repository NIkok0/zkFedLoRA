"""Double-bound check for the two-client transfer study on CPU."""
import numpy as np


def check(target,pair,t,x):
    # Products of Q16 factors are exact binary fractions for this bounded run.
    d=len(target)
    e=(np.asarray(pair[0] @ pair[1])-target)*(2<<32)
    assert np.array_equal(e,np.rint(e)) and np.max(np.abs(e))<2**52
    e=e.astype(np.int64).astype(object)
    p=int((e*e).sum())
    z=x.astype(object)@e
    q=d*(t*p+int((z*z).sum()))
    trace=d*t+int((x.astype(object)**2).sum())
    den=(2<<32)**2
    return dict(param=(p/den)**.5,act=(q/(trace*den))**.5,ok=(250000*p<=den and 250000*q<=den*trace))
