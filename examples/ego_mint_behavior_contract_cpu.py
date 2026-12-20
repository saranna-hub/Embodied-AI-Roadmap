"""Independent CPU invariants, not Ego-MINT model reproduction."""
import math

def close(a,b):
    return math.isclose(a,b,abs_tol=1e-9)

def prefix(scales, delta=.5, gamma=.1):
    alive=True
    mask=[]
    for distances in scales:
        ok=all(d1 <= delta and d2-d1 >= gamma for d1,d2 in distances)
        alive=alive and ok
        mask.append(int(alive))
    return mask

def avg(values,mask):
    pairs=[v for v,m in zip(values,mask) if m]
    return sum(pairs)/len(pairs) if pairs else 0.

def main():
    # 1. First-camera anchor cancels camera translation for a static hand.
    world=.5
    camera0=.1
    for camera in [0.,.1,.2,.3]:
        current=world-camera
        initial=current+camera-camera0
        assert close(initial,.4)
    assert not close(world-.1,world-.3)
    print("PASS first-camera anchor")
    # 2. Virtual gripper midpoint and opening.
    thumb,idx,mid=0.,.04,.06
    q=.7*idx+.3*mid
    assert close(q,.046) and close((thumb+q)/2,.023)
    assert close(abs(thumb-q),.046)
    print("PASS virtual gripper geometry")
    # 3. Scalar toy shared codebook residual, not learned quantizer.
    codebook=[-1.,-.5,0.,.5,1.]
    target=[.8,1.2]
    mean=sum(target)/len(target)
    coarse=min(codebook,key=lambda x:abs(mean-x))
    fine=[min(codebook,key=lambda x:abs(t-coarse-x)) for t in target]
    # Use a finer-representable example for strict error decrease.
    target=[.5,1.5]
    mean=sum(target)/len(target)
    coarse=min(codebook,key=lambda x:abs(mean-x))
    fine=[min(codebook,key=lambda x:abs(t-coarse-x)) for t in target]
    assert sum((t-coarse-f)**2 for t,f in zip(target,fine)) < sum((t-coarse)**2 for t in target)
    print("PASS residual quantization")
    # 4. Failure at scale three blocks even a good scale four.
    scales=[[(.1,.4)],[(.2,.5)],[(.1,.12)],[(.2,.6)]]
    assert prefix(scales)==[1,1,0,0]
    assert prefix([[(.6,.9)],[(.1,.4)]])==[0,0]
    assert prefix([[(.1,.5),(.6,.9)]])==[0]
    print("PASS monotone prefix mask")
    # 5. Pure video adds no FM numerator or denominator.
    assert close(avg([4.,8.],[1,1]),avg([4.,8.,1e6],[1,1,0]))
    assert avg([1e6],[0])==0.
    print("PASS source-specific loss normalization")
    # 6. Exact constant flow integration from noise to action.
    action,noise=2.,-3.
    velocity=noise-action
    x=noise
    for _ in range(10):
        x-=.1*velocity
    assert close(x,action)
    assert not close(noise+velocity,action)
    print("PASS reverse flow integration")
    print("PASS ALL: Ego-MINT independent synthetic contracts")

if __name__=="__main__":
    main()
