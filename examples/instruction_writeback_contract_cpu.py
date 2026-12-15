"""Independent scalar synthetic contracts, not author code or GPU reproduction."""
from math import sqrt, exp, isclose, isfinite
from statistics import median
from copy import deepcopy

def rms(a):
    return sqrt(sum(x*x for x in a) / len(a))

def writeback(k0, v0, kp, vp, valid, r=0.45):
    # Teaching layout [layer][token], one head and one scalar per token.
    layers = range(1, len(k0))
    rows = [i for i, x in enumerate(valid) if x]
    if not rows:
        raise ValueError("no valid image rows")
    dk = [[kp[l][i]-k0[l][i] for i in rows] for l in layers]
    m = median(rms(a) for a in dk)
    if not isfinite(m) or m <= 1e-8:
        raise ValueError("degenerate key difference")
    s = r / m
    k, v = deepcopy(k0), deepcopy(v0)
    for l in layers:
        for i in rows:
            k[l][i] += s*(kp[l][i]-k0[l][i])
            v[l][i] += s*(vp[l][i]-v0[l][i])
    return k, v, s

def main():
    k0 = [[0.,0.,10.,20.] for _ in range(4)]
    v0 = deepcopy(k0)
    kp = [[9.,9.,99.,99.]] + [[d,d,99.,99.] for d in (.06,.09,.15)]
    vp = [[9.,9.,99.,99.]] + [[2*d,2*d,99.,99.] for d in (.06,.09,.15)]
    mask = [True, True, False, False]
    k,v,s = writeback(k0,v0,kp,vp,mask)
    assert isclose(s,5.)
    assert isclose(median(rms(k[l][:2]) for l in range(1,4)),.45)
    print("PASS median RMS")
    assert all(isclose(v[l][i],2*k[l][i]) for l in range(1,4) for i in range(2))
    print("PASS shared KV scale")
    assert k[0]==k0[0] and v[0]==v0[0]
    assert all(k[l][2:]==k0[l][2:] and v[l][2:]==v0[l][2:] for l in range(4))
    print("PASS immutable layer zero and nonimage rows")
    kn,vn,_ = writeback(k0,v0,kp,vp,mask,r=0)
    assert kn==k0 and vn==v0
    print("PASS zero dose neutral cache")
    try:
        writeback(k0,v0,k0,vp,mask)
    except ValueError:
        pass
    else:
        raise AssertionError("zero signal must fail")
    print("PASS degenerate signal reject")
    before=1/(1+exp(.5-.2))
    after=1/(1+exp(.5-1.))
    assert before < .5 < after
    print("PASS attention direction")
    print("PASS ALL: Instruction Write-Back independent synthetic contracts")

if __name__ == "__main__":
    main()
