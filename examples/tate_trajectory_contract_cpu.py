"""Independent scalar/axis-aligned teaching contracts; not author TATE code."""
from math import sqrt, isclose

def scene(obj, target, wh):
    if min(wh) <= 0:
        raise ValueError("invalid box")
    return tuple((a-b)/w for a,b,w in zip(obj,target,wh))

def phase(t, anchors):
    if any(b<=a for a,b in zip(anchors,anchors[1:])):
        raise ValueError("invalid anchors")
    for i,(a,b) in enumerate(zip(anchors,anchors[1:])):
        if a<=t<=b:
            return i+(t-a)/(b-a)
    raise ValueError("outside episode")

def inverse(q, anchors):
    if not 0<=q<=len(anchors)-1:
        raise ValueError("outside phase")
    i=min(int(q),len(anchors)-2)
    return anchors[i]+(q-i)*(anchors[i+1]-anchors[i])

def main():
    a=scene((400,200),(320,240),(160,80))
    b=scene((810,605),(650,725),(320,240))
    assert a==b==(.5,-.5)
    print("PASS scene affine invariance")
    q=phase(4,[0,2,6,8])
    assert q==1.5 and inverse(q,[0,1,3,4])==2
    assert inverse(q,[0,2,6,8])==4
    try:
        phase(1,[0,1,1])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate event")
    print("PASS phase alignment and reject duplicate")
    scale=sqrt(100/400)
    assert isclose(scale**2*400,100)
    assert 70+scale*(130-100)==85
    print("PASS scalar transport covariance and mean")
    clipped=max(.75,min(2.,scale))
    assert clipped**2*400!=100
    print("PASS clipping changes covariance")
    residual=(30,8)
    assert (scale*residual[0],.25*residual[1])==(15.,2.)
    print("PASS orthogonal residual retention")
    assert tuple((a+b)/2 for a,b in zip((0,2,4),(2,4,6)))==(1,3,5)
    assert isclose(68.13-46.25,21.88)
    assert isclose(83.13-65.63,17.50)
    assert 20+80==100
    print("PASS midpoint and data budget")
    print("PASS ALL: TATE independent synthetic contracts")

if __name__=="__main__":
    main()
