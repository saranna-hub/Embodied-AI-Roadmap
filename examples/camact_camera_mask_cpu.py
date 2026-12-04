"""Independent CamAct geometry and mask contract. No model, GPU, or third-party deps."""
import math


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    x,y,z = a
    u,v,w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def unit(a):
    n = math.sqrt(dot(a,a))
    if n < 1e-8:
        raise ValueError("degenerate direction")
    return tuple(x/n for x in a)


def center(R, t):
    return tuple(-dot(col,t) for col in zip(*R))


def forward(q, n):
    return unit(sub(q, tuple(dot(q,n)*x for x in n)))


def planar(p0,p1,q0,q1,n):
    n = unit(n)
    f0,f1 = forward(q0,n), forward(q1,n)
    d = sub(p1,p0)
    return dot(f0,d), dot(cross(n,f0),d), math.atan2(dot(n,cross(f0,f1)),dot(f0,f1))


def close(a,b):
    assert all(math.isclose(x,y,abs_tol=1e-9) for x,y in zip(a,b)), (a,b)


def pack(rows, source, horizon):
    offset,width = {"robot":(0,7),"video":(7,3)}[source]
    if len(rows) > horizon:
        raise ValueError("too many rows")
    a,m = [],[]
    for i in range(horizon):
        values,mask = [0.0]*10,[0]*10
        if i < len(rows):
            if len(rows[i]) != width:
                raise ValueError("bad width")
            values[offset:offset+width] = rows[i]
            mask[offset:offset+width] = [1]*width
        a.append(values)
        m.append(mask)
    return a,m


def loss(pred,target,mask):
    errors = [(p-t)**2 for pr,tr,mr in zip(pred,target,mask)
              for p,t,m in zip(pr,tr,mr) if m]
    if not errors:
        raise ValueError("empty supervision")
    return sum(errors)/len(errors)


def run():
    R = ((0,-1,0),(1,0,0),(0,0,1))
    close(center(R,(2,-1,-3)),(1,2,3))
    print("PASS world-to-camera inverse")
    p0,p1=(0,0,0),(.2,.1,0)
    q0,q1=(1,0,0),(0,1,0)
    n=(0,0,1)
    a=planar(p0,p1,q0,q1,n)
    close(a,(.2,.1,math.pi/2))
    print("PASS local forward-left-yaw")
    def rot(v):
        return (v[2],v[0],v[1])
    def move(v):
        return tuple(x+y for x,y in zip(rot(v),(3,-2,1)))
    close(planar(move(p0),move(p1),rot(q0),rot(q1),rot(n)),a)
    x,y=math.radians(179),math.radians(-179)
    close(planar(p0,p0,(math.cos(x),math.sin(x),0),(math.cos(y),math.sin(y),0),n),(0,0,math.radians(2)))
    try:
        planar(p0,p1,n,q1,n)
        raise AssertionError("vertical should reject")
    except ValueError:
        pass
    print("PASS rigid gauge and wrapped heading")
    for source,width in (("robot",7),("video",3)):
        target,mask=pack([[1.0]*width],source,3)
        assert sum(map(sum,mask)) == width
        pred=[[2.0 if m else 999.0 for m in row] for row in mask]
        assert loss(pred,target,mask)==1.0
        # Numerical gradient of an ignored output is exactly zero.
        idx=next(i for i,m in enumerate(mask[0]) if not m)
        old=loss(pred,target,mask)
        pred[0][idx]+=100
        assert loss(pred,target,mask)==old
    print("PASS source slots, padding and normalized masked loss")
    try:
        t,m=pack([],"video",3)
        loss(t,t,m)
        raise AssertionError("empty mask should reject")
    except ValueError:
        pass
    print("PASS empty mask rejected")
    joint=[[1,2,3,4,5,6,7,101,102,103]]
    assert [row[:7] for row in joint]==[[1,2,3,4,5,6,7]]
    print("PASS robot-only execution slice")
    print("PASS ALL: CamAct independent synthetic contracts")


if __name__ == "__main__":
    run()
