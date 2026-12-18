"""Independent synthetic Web-VLA contracts, not author model or benchmark."""
from math import isclose, sqrt, floor, isfinite

def close(a,b):
    assert isclose(a,b,abs_tol=1e-9), (a,b)

# Translation-only negative control: camera moves, wrist stays still.
def align(p_cam, camera_world, ref_world):
    return tuple(p+c-r for p,c,r in zip(p_cam,camera_world,ref_world))

assert align((.3,0,0),(.2,0,0),(0,0,0)) == (.5,0,0)
close(.3-.5,-.2)
print("PASS camera compensation")

# Half-open, disjoint slots must exhaust the ABI.
state=[(0,102),(102,116),(116,134),(134,136),(136,180),(180,192),(192,212)]
action=[(0,102),(102,116),(116,128),(128,130),(130,174),(174,192)]
for slots,dim in [(state,212),(action,192)]:
    assert [i for a,b in slots for i in range(a,b)] == list(range(dim))
assert 212*2==424 and 16*192==3072
print("PASS disjoint ABI")

def masked_mse(pred,target,mask):
    pairs=[(p,t) for p,t,m in zip(pred,target,mask) if m]
    if not pairs:
        return None
    assert all(isfinite(p) and isfinite(t) for p,t in pairs)
    return sum((p-t)**2 for p,t in pairs)/len(pairs)

close(masked_mse([0,2,float("nan")],[0,0,99],[1,1,0]),2)
assert masked_mse([1],[2],[0]) is None
print("PASS mask normalization and empty chunk")

def normalize(x,mu,sigma,valid):
    return (x-mu)/(sigma if sigma>1e-6 else 1.) if valid else 0.

close(normalize(3,3,0,True),0)
close(normalize(float("nan"),0,1,False),0)
print("PASS state validity and zero semantics")

# Exact noise prediction should recover the clean action and DDIM trajectory.
a0,eps,alpha,next_alpha=.75,-.3,.35,.8
noisy=sqrt(alpha)*a0+sqrt(1-alpha)*eps
hat=(noisy-sqrt(1-alpha)*eps)/sqrt(alpha)
close(hat,a0)
close(sqrt(next_alpha)*hat+sqrt(1-next_alpha)*eps,
      sqrt(next_alpha)*a0+sqrt(1-next_alpha)*eps)
print("PASS deterministic DDIM reconstruction")

# Independent largest-remainder correction, not author implementation.
def allocate(weights,budget):
    assert all(w>=0 for w in weights) and isclose(sum(weights),1)
    exact=[w*budget for w in weights]
    out=[floor(x) for x in exact]
    for i in sorted(range(len(weights)),key=lambda i:(-(exact[i]-out[i]),i))[:budget-sum(out)]:
        out[i]+=1
    return out

assert allocate([.31,.33,.36],13)==[4,4,5]
assert sum(allocate([.1,.2,.7],19))==19
print("PASS fixed mixture budget")
print("PASS ALL: Web-VLA independent synthetic contracts")
