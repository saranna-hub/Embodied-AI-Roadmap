"""EgoLAM independent synthetic contracts, not the official training code."""
from math import cos, sin, pi, sqrt, isclose, isfinite
from statistics import median, pstdev

def mv(R,p):
    return tuple(sum(a*b for a,b in zip(row,p)) for row in R)
def tr(R):
    return tuple(zip(*R))
def mm(A,B):
    return tuple(tuple(sum(x*y for x,y in zip(row,col)) for col in zip(*B)) for row in A)
def add(a,b):
    return tuple(x+y for x,y in zip(a,b))
def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))
def rz(a):
    return ((cos(a),-sin(a),0),(sin(a),cos(a),0),(0,0,1))
def close(a,b):
    return all(isclose(x,y,abs_tol=1e-9) for x,y in zip(a,b))
def relative(Rwc0,pwc0,Rwc1,pwc1):
    return mm(tr(Rwc0),Rwc1),mv(tr(Rwc0),sub(pwc1,pwc0))
def in_cam(R,p,h):
    return mv(tr(R),sub(h,p))
def compensate(R0,p0,R1,p1,h0,h1):
    r,t=relative(R0,p0,R1,p1)
    return sub(add(mv(r,in_cam(R1,p1,h1)),t),in_cam(R0,p0,h0))
def masked_mse(pred,target,valid):
    errors=[(p-t)**2 for p,t,m in zip(pred,target,valid) if m]
    return sum(errors)/max(1,len(errors))
def ic(identity,real,pert):
    scales=[pstdev(col)+1e-6 for col in zip(*real)]
    def dist(xs):
        return median(sqrt(sum(((a-b)/s)**2 for a,b,s in zip(x,y,scales))) for x,y in zip(xs,identity))
    den=dist(real)
    return dist(pert)/den if den>0 else None
def label_pairs(episode_ids,timestamps,horizon):
    return [(i,j) for i in range(len(episode_ids)) for j in [i+horizon]
            if j<len(episode_ids) and episode_ids[i]==episode_ids[j]
            and all(episode_ids[k]==episode_ids[i] for k in range(i,j+1))
            and all(timestamps[k+1]>timestamps[k] for k in range(i,j))]
def online_obs(sequence,i):
    return tuple(sequence[:i+1])
if __name__=="__main__":
    R0,R1=rz(0.3),rz(-0.5)
    p0,p1=(0.,0.,0.),(.1,-.08,.03)
    h=(.4,.05,.2)
    assert close(compensate(R0,p0,R1,p1,h,h),(0,0,0))
    assert not close(sub(in_cam(R1,p1,h),in_cam(R0,p0,h)),(0,0,0))
    print("PASS static wrist under moving camera")
    delta=(.04,-.02,.01)
    assert close(compensate(R0,p0,R1,p1,h,add(h,delta)),mv(tr(R0),delta))
    print("PASS real wrist translation retained")
    Rwh0,Rwh1=rz(.8),rz(1.2)
    rel,_=relative(R0,p0,R1,p1)
    a=mm(tr(R0),Rwh0)
    b=mm(rel,mm(tr(R1),Rwh1))
    expected=mm(mm(tr(R0),Rwh1),tr(a))
    assert all(close(x,y) for x,y in zip(mm(b,tr(a)),expected))
    assert all(close(x,y) for x,y in zip(expected,rz(.4)))
    print("PASS common-frame relative rotation")
    assert masked_mse([3,0],[1,float('nan')],[True,False])==4
    assert masked_mse([float('nan')],[float('nan')],[False])==0
    print("PASS missing-label masked normalization")
    identity=[(0.,0.)]*3
    real=[(1.,1.),(2.,2.),(3.,3.)]
    assert isclose(ic(identity,real,[(.1,.1),(.2,.2),(.3,.3)]),.1)
    assert ic(identity,identity,identity) is None
    print("PASS intervention score collapse rejection")
    assert label_pairs([0,0,0,1,1,1],[0,1,2,0,1,2],2)==[(0,2),(3,5)]
    assert label_pairs([0,0,0],[0,0,2],2)==[]
    assert online_obs([1,2,3,4],1)==online_obs([1,2,99,999],1)
    print("PASS episode boundary and causal observation")
    print("PASS ALL: EgoLAM independent synthetic contracts")
