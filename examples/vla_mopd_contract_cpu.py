"""Independent synthetic contracts, not the official trainer or a rollout benchmark."""
from math import isclose, nan

def step(x, v, delta):
    return x - delta * v

def masked_loss(rows, k, d):
    # rows: (valid, list of squared errors across K and d)
    n = sum(d for valid, _ in rows if valid)
    return sum(sum(errors) for valid, errors in rows if valid) / (2*k*max(1,n))

def route(task):
    return {"spatial": "ppo", "object": "base", "goal": "ppo", "libero10": "ppo10"}[task]

def main():
    x, dt, vs, vt = .8, .2, 1., 2.
    assert isclose(step(x,vs,dt),.6) and isclose(step(x,vt,dt),.4)
    assert isclose(.5*(step(x,vs,dt)-step(x,vt,dt))**2,.02)
    assert isclose(.5*(step(x,vs,dt/2)-step(x,vt,dt/2))**2,.005)
    print("PASS same-state Euler and squared time weighting")
    # Student flow state is fixed; teacher's own previous state is not a target input.
    teacher_v = lambda z: 2*z
    correct = step(.8, teacher_v(.8), .2)
    wrong = step(.5, teacher_v(.5), .2)
    assert not isclose(correct,wrong)
    print("PASS independent teacher chain negative control")
    assert isclose(masked_loss([(True,[4,4]),(False,[nan,nan])],2,1),2.)
    assert masked_loss([(False,[nan])],1,1)==0.
    print("PASS validity mask and empty batch")
    # Microbatch weighting vs global element weighting
    a=[(True,[8.])]
    b=[(True,[0.])]*9
    assert isclose((masked_loss(a,1,1)+masked_loss(b,1,1))/2,2.)
    assert isclose(masked_loss(a+b,1,1),.4)
    print("PASS microbatch versus global normalization")
    # Frozen-state projection derivative check
    loss=lambda w: .5*(step(.8,w*.8,.2)-step(.8,2.,.2))**2
    w=1.5; eps=1e-5
    analytic=.2**2*.8*(w*.8-2.)
    finite=(loss(w+eps)-loss(w-eps))/(2*eps)
    assert isclose(analytic,finite,abs_tol=1e-9)
    assert loss(w-.1*analytic)<loss(w)
    print("PASS local frozen-state gradient")
    assert route("spatial")=="ppo" and route("object")=="base"
    try:
        route("unknown")
    except KeyError:
        pass
    else:
        raise AssertionError("unrouted task must not be silently labeled")
    assert 1977/2000==.9885
    print("PASS reference routing and unknown-task rejection")
    print("PASS ALL: VLA-MOPD independent synthetic contracts")

if __name__ == "__main__":
    main()
