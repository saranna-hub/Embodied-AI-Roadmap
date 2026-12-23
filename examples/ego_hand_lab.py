"""Synthetic EGO stereo + wrist checks. Python 3.9+, standard library, metres."""
from bisect import bisect_left
from math import atan2, cos, sin, radians, degrees, hypot, sqrt, dist
from statistics import mean

def dot(a, b):
    return sum(x*y for x, y in zip(a,b))

def add(a,b):
    return tuple(x+y for x,y in zip(a,b))

def scale(a,s):
    return tuple(x*s for x in a)

def sub(a,b):
    return add(a,scale(b,-1))

def yaw(p,theta):
    x,y,z=p
    return (x*cos(theta)+z*sin(theta), y, z*cos(theta)-x*sin(theta))

def match(times,t,limit):
    j=bisect_left(times,t)
    k=min((i for i in [j-1,j] if 0<=i<len(times)),
          key=lambda i:abs(times[i]-t), default=None)
    return k if k is not None and abs(times[k]-t)<=limit else None

# Ideal equidistant cameras, both looking down +Z, no higher-order distortion.
def pixel(p,f=240):
    x,y,z=p
    rho=hypot(x,y)
    if z<=0:
        raise ValueError("outside the synthetic front hemisphere")
    s=f*atan2(rho,z)/rho if rho else 0.
    return 320+s*x,240+s*y

def ray(uv,f=240):
    x,y=uv[0]-320,uv[1]-240
    r=hypot(x,y)
    s=sin(r/f)/r if r else 0.
    return x*s,y*s,cos(r/f)

def triangulate(c1,c2,u,v):
    # u,v are unit rays in the same body frame. Solve closest points.
    w=sub(c2,c1)
    b=dot(u,v)
    det=1-b*b
    if det < sin(radians(2))**2:
        return None
    a=(dot(w,u)-b*dot(w,v))/det
    d=(b*dot(w,u)-dot(w,v))/det
    if min(a,d)<=0:
        return None
    p=add(c1,scale(u,a))
    q=add(c2,scale(v,d))
    if dist(p,q)>0.003:
        return None
    return scale(add(p,q),.5)

def experiment(delay_ms=0):
    gt=(0.,0.,.50)
    l,r=(-.04,0.,0.),(.04,0.,0.)
    omega=radians(150)
    times=[i*20_000_000 for i in range(21)]
    # Frame 8 has an 8 ms skew. Frame 12 has an occluded wrist.
    other=[t+(8_000_000 if i==8 else 0) for i,t in enumerate(times)]
    errors=[]
    for i,t in enumerate(times):
        j=match(other,t,2_000_000)
        if j is None or i==12:
            continue
        alpha=(t-times[10])*1e-9*omega
        p=yaw(gt,-alpha)
        u,v=[ray(pixel(sub(p,c))) for c in [l,r]]
        xyz=triangulate(l,r,u,v)
        if xyz is None:
            continue
        delta=omega*delay_ms/1000
        pred=yaw(xyz,alpha+delta)
        # Synthetic wrist has identity orientation in world. Rotation about Y only.
        angle=abs(degrees(atan2(sin(delta),cos(delta))))
        errors.append((1000*dist(gt,pred),angle))
    n=len(times)
    return (len(errors),n,mean(p for p,_ in errors),mean(a for _,a in errors),
            sum(p<=5 and a<=1 for p,a in errors)/n)

if __name__=="__main__":
    assert match([],0,1) is None
    assert match([0,10],9,2)==1
    assert match([0,10],5,2) is None
    assert triangulate((0,0,0),(1,0,0),(0,0,1),(0,0,1)) is None
    assert triangulate((0,0,0),(1,0,0),ray((300,240)),ray((340,240))) is None
    for delay in (0,2,10):
        valid,n,mm,deg,rate=experiment(delay)
        assert (valid,n)==(19,21)
        assert abs(mm-1000*sin(radians(150*delay/1000)/2))<1e-7
        assert abs(deg-0.15*delay)<1e-9
        assert rate==(19/21 if delay<10 else 0.)
        print(f"delay={delay:2} ms   valid={valid}/{n}   mean={mm:.3f} mm, {deg:.2f} deg   joint_pass={rate:.1%}")
    print("PASS EGO hand geometry")
