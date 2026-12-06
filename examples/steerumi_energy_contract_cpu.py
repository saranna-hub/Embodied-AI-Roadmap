"""Independent synthetic SteerUMI contracts; standard library only."""
import math

def angle(q, r):
    qn, rn = math.hypot(*q), math.hypot(*r)
    if min(qn,rn) < 1e-12:
        raise ValueError("invalid quaternion")
    dot = abs(sum(a*b for a,b in zip(q,r))/(qn*rn))
    return 2*math.acos(min(1.,dot))

def energy(xs, y, dist):
    m = len(xs)
    if m < 2:
        raise ValueError("need independent samples")
    return (sum(dist(x,y) for x in xs)/m
            -sum(dist(xs[i],xs[j]) for i in range(m) for j in range(i+1,m))/(m*(m-1)))

def score_prefix(req, reply, human, hz, threshold):
    if any(req[key] != reply[key] for key in ("device","episode","version","id")):
        raise ValueError("mismatched reply")
    t, end = req["t"], reply["received"]
    if end < t:
        raise ValueError("negative latency")
    # integer sample-grid example; production matches actual timestamps.
    chunks = reply["chunks"]
    h = len(chunks[0])
    if not h or any(len(c)!=h for c in chunks):
        raise ValueError("bad shape")
    k = min(h, (end-t)*hz//1000)
    if k <= 0:
        return None
    for j in range(k):
        key = (t,j)
        if key not in human:
            return None  # unknown earlier crossing, fail closed
        if energy([c[j] for c in chunks],human[key],lambda a,b:abs(a-b)) > threshold:
            return t,j
    return None

def suffix(frames, onset):
    return [f for f in frames if f[0]>=onset and f[1]]

def project(p, camera, f=100):
    x,y,z = [a-b for a,b in zip(p,camera)]
    return None if z<=0 else (f*x/z,f*y/z)

def main():
    assert angle((1,0,0,0),(-1,0,0,0))==0
    assert abs(angle((1,0,0,0),(0,1,0,0))-math.pi)<1e-12
    print("PASS rotation sign and pi boundary")
    d=lambda x,y:abs(x-y)
    assert energy([-1,1],1,d)==0
    assert energy([-1,-1],1,d)==2
    assert energy([0,0],0,d)==0
    print("PASS pair normalization and multimodal energy")
    req=dict(device="left",episode="A",version="r1",id="q",t=1000)
    reply=dict(req,received=1300,chunks=[[0]*50,[0]*50])
    human={(1000,j):float(j>=3) for j in range(50)}
    assert score_prefix(req,reply,human,30,.5)==(1000,3)
    assert score_prefix(req,dict(reply,received=1100),human,30,.5) is None
    assert score_prefix(req,reply,{k:v for k,v in human.items() if k!=(1000,1)},30,.5) is None
    print("PASS nine-step overlap, earliest crossing and missing-frame rejection")
    try:
        score_prefix(req,dict(reply,version="r2"),human,30,.5)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted stale version")
    print("PASS request identity")
    frames=[(900,True),(1000,True),(1100,False),(1300,True)]
    assert suffix(frames,1000)==[(1000,True),(1300,True)]
    print("PASS observation onset suffix, valid-frame mask")
    assert project((1,0,2),(0,0,0))==(50,0)
    assert project((1,0,2),(1,0,0))==(0,0)
    assert project((1,0,-2),(0,0,0)) is None
    print("PASS current display projection and behind-camera rejection")
    ids=[("dev","ep"),("dev","ep"),("dev2","ep")]
    assert len(set(ids))==2
    print("PASS composite deduplication key")
    print("PASS ALL: SteerUMI independent synthetic contracts")

if __name__=="__main__":
    main()
