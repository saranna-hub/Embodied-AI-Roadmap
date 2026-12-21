"""Independent synthetic tests; not official model or GPU reproduction."""
import math
from math import sin, cos, sqrt, pi, isclose

def dot(a, b):
    return sum(x*y for x,y in zip(a,b))

def add(a,b):
    return tuple(x+y for x,y in zip(a,b))

def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))

def scale(a,s):
    return tuple(x*s for x in a)

def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def unit(a):
    n=sqrt(dot(a,a))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("degenerate vector")
    return scale(a,1/n)

def yaw(a):
    return ((cos(a),sin(a),0),(-sin(a),cos(a),0),(0,0,1))

def world(b,v):
    return tuple(sum(b[j][i]*v[j] for j in range(3)) for i in range(3))

def local(b,v):
    return tuple(dot(u,v) for u in b)

def close(a,b):
    return all(isclose(x,y,abs_tol=1e-9) for x,y in zip(a,b))

def decode6(a,b):
    u=unit(a)
    v=unit(sub(b,scale(u,dot(u,b))))
    return u,v,cross(u,v)

def masked_mse(errors, valid):
    good=[e*e for e,m in zip(errors,valid) if m]
    return sum(good)/len(good) if good else None

def grouped(groups):
    pairs=[(masked_mse(e,m),w) for e,m,w in groups]
    valid=[(loss,w) for loss,w in pairs if loss is not None]
    return sum(loss*w for loss,w in valid)/sum(w for _,w in valid) if valid else None

def main():
    b=yaw(pi/2)
    p=(2,3,0)
    pts=[(2,3.1,0),(2,3.2,0),(2,3.3,0)]
    ds=[local(b,sub(q,p)) for q in pts]
    assert close(ds[-1],(.3,0,0))
    assert close(add(p,world(b,ds[-1])),pts[-1])
    assert isclose(sum(v[0] for v in ds),.6)
    print("PASS fixed reference and cumulative negative control")

    g=yaw(.73)
    offset=(4,-1,2)
    p2=add(world(g,p),offset)
    q2=add(world(g,pts[-1]),offset)
    b2=yaw(pi/2+.73)
    assert close(local(b2,sub(q2,p2)),ds[-1])
    print("PASS global yaw and translation invariance")

    u,v,w=decode6((2,0,0),(1,4,0))
    assert isclose(dot(u,v),0) and isclose(dot(cross(u,v),w),1)
    try:
        decode6((1,0,0),(2,0,0))
    except ValueError:
        pass
    else:
        raise AssertionError("collinear rotation accepted")
    print("PASS 6D rotation and degeneracy rejection")

    raw=list(range(57))
    j,grip,pos,quat=raw[:29],raw[48:50],raw[50:53],raw[53:57]
    assert j[-1]==28 and grip==[48,49] and pos==[50,51,52] and quat[0]==53
    rot6=[1,0,0,0,1,0]
    assert len(rot6+j+grip)==37 and len(pos+rot6+j+grip)==40
    assert len(pos+quat+j+grip)==38 and 9+24*3+5*6+2*(8*3+1)==161
    print("PASS 57/37/40/38 ABI and human target dimensions")

    noise=(-2,3); target=(1,-1)
    v=sub(target,noise); x=noise
    for _ in range(10):
        x=add(x,scale(v,.1))
    assert close(x,target)
    assert not close(add(noise,scale(v,-1)),target)
    print("PASS positive-time flow Euler and wrong-sign control")

    groups=[([2,float("nan")],[True,False],1),([1]*10,[True]*10,1),([9],[False],4)]
    assert isclose(grouped(groups),2.5)
    assert grouped([([1],[False],1)]) is None
    print("PASS grouped mask and empty supervision")
    print("PASS ALL: Awaken-HI independent synthetic contracts")

if __name__=="__main__":
    main()
