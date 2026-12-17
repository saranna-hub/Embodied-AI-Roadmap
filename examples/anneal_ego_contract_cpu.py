"""Independent synthetic contracts, not Anneal author code or a model benchmark."""
from math import cos, sin, pi, exp, sqrt, isclose


def close(a, b):
    assert len(a) == len(b)
    assert all(isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b)), (a, b)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def rz(a, p):
    x, y, z = p
    return (cos(a)*x-sin(a)*y, sin(a)*x+cos(a)*y, z)


def masked_mse(pred, target, mask):
    return sum((p-t)**2*m for p,t,m in zip(pred,target,mask))/max(1,sum(mask))


def reflect(i, n):
    if n < 2:
        return 0
    period = 2*(n-1)
    j = i % period
    return min(j, period-j)


def fuse(integrated, anchor, *, radius=3, sigma=2.0, threshold=.5):
    n = len(integrated)
    assert n == len(anchor) and n > 0
    residual = [sub(a,b) for a,b in zip(anchor, integrated)]
    rms = sqrt(sum(sum(x*x for x in r) for r in residual)/n)
    if rms > threshold:
        return integrated, False
    weights = [exp(-.5*(j/sigma)**2) for j in range(-radius,radius+1)]
    filt = []
    for i in range(n):
        filt.append(tuple(sum(w*residual[reflect(i+j,n)][d]
                              for j,w in zip(range(-radius,radius+1), weights))
                          /sum(weights) for d in range(3)))
    return [add(t,sub(f,filt[0])) for t,f in zip(integrated,filt)], True


def resolve(rows, state=None):
    result = []
    last = 0
    for start, end, left, right in rows:
        if not (start >= last and end > start):
            raise ValueError("invalid times")
        if state is None and "=" in (left,right):
            raise ValueError("carry without prior state")
        state = (state[0] if left == "=" else left,
                 state[1] if right == "=" else right)
        result.append((start,end,*state))
        last = end
    return result


def main():
    sigma = .9
    x0, v = .2, -.18
    target_v = -x0/sigma
    assert isclose((sigma*(v-target_v))**2,(-sigma*v-x0)**2)
    assert isclose(masked_mse([2,999],[1,-999],[1,0]),1)
    print("PASS zero query and masked loss")

    p0 = (0.,0.,0.)
    t1 = add(p0,rz(0,(.1,0,0)))
    t2 = add(t1,rz(pi/2,(.01,0,0)))
    close(t2,(.1,.01,0))
    assert sub(t2,add(t1,(.01,0,0))) != (0.,0.,0.)
    hand_c = add((.1,0,.5),rz(pi/2,(.02,0,0)))
    close(hand_c,(.1,.02,.5))
    close(add(t2,rz(pi/2,hand_c)),(.08,.11,.5))
    print("PASS rotated SE3 and world hand")

    frames = [k/15 for k in range(241)]
    rows = frames[1:]
    assert len(rows)==240 and isclose(rows[-1],16)
    assert isclose(.3*(rows[0]-frames[0]),.02)
    assert (241-31)/15==14
    print("PASS next frame and explicit overlap")

    truth = [(i*.01,0.,0.) for i in range(100)]
    drift = [(i*.011,0.,0.) for i in range(100)]
    out, ok = fuse(drift,truth)
    assert ok
    close(out[0],(0,0,0))
    assert abs(out[-1][0]-truth[-1][0]) < abs(drift[-1][0]-truth[-1][0])
    wrong = [(x+2,y,z) for x,y,z in truth]
    reject, ok = fuse(drift,wrong)
    assert not ok and reject==drift
    print("PASS anchor origin and disagreement rejection")

    fx,fy,cx,cy = 500,480,320,240
    x,y,z=.1,.2,.5
    u,v = fx*x/z+cx,fy*y/z+cy
    sx,sy,u0,v0=.5,.75,40,20
    u2 = sx*fx*x/z+sx*(cx-u0)
    v2 = sy*fy*y/z+sy*(cy-v0)
    close((u2,v2),(sx*(u-u0),sy*(v-v0)))
    print("PASS calibrated crop and resize")

    out=resolve([(0,1,"hold","reach"),(1,2,"=","insert"),(2,3,"carry","carry")])
    assert out[1]==(1,2,"hold","insert")
    try:
        resolve([(0,1,"=","reach")])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unresolved first carry")
    print("PASS independent hand carry semantics")
    print("PASS ALL: Anneal independent synthetic contracts")


if __name__ == "__main__":
    main()
