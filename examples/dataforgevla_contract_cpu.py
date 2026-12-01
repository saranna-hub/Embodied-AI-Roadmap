"""Independent synthetic contracts; no author archive, GPU or policy evaluation."""
from math import isclose, sqrt

def pairs(xs):
    return list(zip(xs[:-1], xs[1:]))

def chunk(xs, i, horizon):
    return [(xs[i+k+1], True) if i+k+1<len(xs) else (None, False)
            for k in range(horizon)]

def gate(scores):
    if len(scores)!=5 or any(type(x) is not int or x not in (0,1) for x in scores):
        raise ValueError("invalid judge output")
    return all(scores)

def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h

def check_split(train,test):
    # Group key must denote actual parent conditioning image, not generated clip.
    assert set(train).isdisjoint(test), "source leakage"

def main():
    assert 320*97+20*65==32340
    assert 32340-340==32000
    assert 281*96+19*64==28192
    print("PASS frame and accepted row arithmetic")
    frames=list(range(193))[::2]
    assert len(frames)==97 and isclose(frames[-1]/30,96/15)
    assert len(frames[::2])!=97
    print("PASS native versus export timebase")
    xs=[tuple([i]*13) for i in range(4)]
    assert pairs(xs)[0]==(xs[0],xs[1])
    assert len(pairs(xs))==3 and all(s!=a for s,a in pairs(xs))
    assert sum(len(pairs(e)) for e in (xs,xs))==6
    print("PASS next-target and episode isolation")
    assert chunk(xs,2,4)==[(xs[3],True),(None,False),(None,False),(None,False)]
    print("PASS horizon tail mask")
    assert gate([1]*5) and not gate([1,1,0,1,1])
    try: gate([1]*4)
    except ValueError: pass
    else: raise AssertionError("missing vote accepted")
    print("PASS fail-closed quality gate")
    check_split(["seed-a"],["seed-b"])
    try: check_split(["seed-a"],["seed-a"])
    except AssertionError: pass
    else: raise AssertionError("sibling leak accepted")
    print("PASS conditioning-image leakage")
    a,b=wilson(16,20),wilson(18,20)
    assert .583<a[0]<.585 and .918<a[1]<.921
    assert .698<b[0]<.701 and .971<b[1]<.973
    print("PASS Wilson intervals")
    print("PASS ALL: DataForgeVLA independent synthetic contracts")

if __name__=="__main__":
    main()
