"""Independent Gaia-VLA geometry contracts; no author model or weights."""
import math

def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(s,a): return tuple(s*x for x in a)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b):
    x,y,z=a; u,v,w=b
    return (y*w-z*v,z*u-x*w,x*v-y*u)
def norm(a): return math.sqrt(dot(a,a))
def unit(a): return mul(1/norm(a),a)
def mv(r,a): return tuple(dot(row,a) for row in r)
def tr(r): return tuple(zip(*r))
def mm(r,s): return tuple(tuple(dot(row,c) for c in tr(s)) for row in r)
def near(a,b):
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): near(x,y)
    else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9),(a,b)
def relative(we,wc):
    re,te=we; rc,tc=wc
    return mm(tr(re),rc),mv(tr(re),sub(tc,te))
def apply_world(s,p):
    r,t=s; rp,tp=p
    return mm(r,rp),add(mv(r,tp),t)
def attention(keys,values):
    weights=[math.exp(k-max(keys)) for k in keys]
    return dot(weights,values)/sum(weights)

def main():
    I=((1,0,0),(0,1,0),(0,0,1))
    R=((0,-1,0),(1,0,0),(0,0,1))
    we=(R,(.1,.2,0)); wc=(I,(.4,.2,0))
    re,te=relative(we,wc)
    near(add(mv(we[0],te),we[1]),wc[1])
    near(mm(we[0],re),wc[0])
    S=(R,(2,-3,1))
    near(relative(apply_world(S,we),apply_world(S,wc)),(re,te))
    print("PASS relative transform and gauge invariance")
    d=(0,0,1); o=(.3,0,0); m=cross(o,d)
    near(m,(0,-.3,0)); near(dot(d,m),0)
    near(cross(add(o,mul(4,d)),d),m)
    near(cross((.2,0,0),d),(0,-.2,0))
    t=(0,.1,0); rd=mv(R,d)
    near(cross(add(mv(R,o),t),rd),add(mv(R,m),cross(t,rd)))
    assert norm(sub(cross(add(mv(R,o),t),rd),mv(R,m)))>.09
    print("PASS Plucker moment and translation negative control")
    u,v=400,280; fx,fy,cx,cy=500,500,320,240
    q=unit(((u-cx)/fx,(v-cy)/fy,1))
    up,vp=(u-80)*.5,(v-40)*.5
    qp=unit(((up-(cx-80)*.5)/(fx*.5),(vp-(cy-40)*.5)/(fy*.5),1))
    near(q,qp)
    assert norm(sub(q,unit(((up-cx)/fx,(vp-cy)/fy,1))))>.1
    print("PASS crop and resize intrinsics")
    near(attention([0,0],[2,8]),5)
    near(attention([0,math.log(3)],[2,8]),6.5)
    print("PASS key-only geometry attention")
    near((.2+.4*1)*.01,.006)
    print("PASS timing error scale")
    print("PASS ALL: Gaia-VLA independent synthetic contracts")

if __name__=="__main__": main()
