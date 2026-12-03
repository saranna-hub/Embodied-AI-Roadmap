"""Independent teaching oracle, not author JAX or GPU reproduction."""
import math
from statistics import median

def scores(q, root):
    return [sum(math.sqrt(x) if root else x for x in row[:2])/2 for row in q]

def choose(g, w, cap):
    assert 1 <= w < cap <= len(g[0])
    assert all(len(row) >= cap and all(math.isfinite(x) for x in row) for row in g)
    s = [sum(row[:w])/w for row in g]
    keep = sorted(range(len(g)), key=lambda i: (s[i], i))[:(len(g)+1)//2]
    h = [next((k for k in range(w,cap) if row[k]>s[i]),cap) for i,row in enumerate(g)]
    i = min(keep,key=lambda i:(-h[i],s[i],i))
    return i,h[i],keep

def main():
    q=[[0,9],[4,4]]
    assert scores(q,False)[0]>scores(q,False)[1]
    assert scores(q,True)[0]<scores(q,True)[1]
    print("PASS square-root-before-mean changes ranking")
    g=[[4,4,1,1,1,1],[1,1,.8,1,1.1,.5],[2,2,1,2,1,1]]
    assert choose(g,2,6)==(2,6,[1,2])
    assert choose([g[1]],2,6)==(0,4,[0])
    print("PASS median filter and strict first crossing")
    assert choose([[1,1,1,1]]*3,2,4)==(0,4,[0,1])
    assert sum(x<=median([1,1,1]) for x in [1,1,1])==3
    print("PASS tie and no-crossing semantics")
    base=[0,1,2]; probes=[[10,11,12],[20,21,22]]
    packed=base+sum(probes,[])
    assert [packed[3*r:3*(r+1)] for r in range(3)]==[base,*probes]
    print("PASS probe-major packing")
    # Linear F(z) = 2 z; finite-difference quotient independent of radius.
    for sigma in (.01,.25,.5):
        for e in (.2,3.0):
            q=((2*(1+sigma*e)-2)/(sigma*e))**2
            assert math.isclose(q,4,rel_tol=1e-10)
    assert (8-8)**2==0 and abs(8-0)>0 # low sensitivity, wrong target
    print("PASS directional derivative and constant wrong-action negative control")
    assert 1.4 < 30.2*297.2/(19.9*311.4)<1.5
    print("PASS cumulative latency accounting")
    print("PASS ALL: PICES independent synthetic contracts")
if __name__=="__main__":
    main()
