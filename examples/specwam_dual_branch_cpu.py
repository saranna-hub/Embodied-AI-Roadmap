"""Independent SpecWAM synthetic contracts; no model weights or GPU."""
import math

def decode(draft, noise, teacher, R, motion, tau, levels=(0.2, 0.8)):
    H = len(draft)
    if not H or not 0 < R <= H or not motion or len(set(motion)) != len(motion):
        raise ValueError("invalid prefix or motion mask")
    J = len(draft[0])
    if any(not 0 <= j < J for j in motion) or len(noise) != H:
        raise ValueError("invalid action shape")
    if not all(len(row) == J for row in draft + noise):
        raise ValueError("ragged action")
    if not (0 < levels[0] < levels[1] <= 1 and math.isfinite(tau) and tau >= 0):
        raise ValueError("invalid schedule or threshold")
    if not all(math.isfinite(x) for row in draft + noise for x in row):
        raise ValueError("non-finite input")
    xs = [[[ (1-s)*a+s*e for a,e in zip(d,n)]
           for d,n in zip(draft,noise)] for s in levels]
    us = teacher(xs, levels)
    if len(us) != 2 or any(len(u) != H or any(len(row) != J for row in u) for u in us):
        raise ValueError("teacher shape mismatch")
    candidates = [[[x-s*v for x,v in zip(xrow,urow)]
                   for xrow,urow in zip(x,u)] for x,u,s in zip(xs,us,levels)]
    if not all(math.isfinite(v) for c in candidates for row in c for v in row):
        raise ValueError("non-finite prediction")
    low, high = candidates
    score = max(math.sqrt(sum((low[i][j]-draft[i][j])**2 for j in motion)/len(motion))
                for i in range(R))
    return (low if score <= tau else high), score, candidates

def near(a,b):
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)

def test():
    calls = []
    d = [[0.,0.,0.], [0.,0.,0.], [0.,0.,0.]]
    e = [[1.,-1.,2.], [1.,-1.,2.], [1.,-1.,2.]]
    def teacher(xs, levels):
        calls.append((xs,levels))
        # Low correction 0.2 on motion dim 0; large gripper and tail
        # corrections intentionally ignored by the prefix gate.
        targets = [[[.2,0.,4.],[0.,0.,4.],[5.,0.,4.]],
                   [[.8,0.,0.],[.8,0.,0.],[.8,0.,0.]]]
        return [[[ (x-y)/s for x,y in zip(xr,yr)]
                 for xr,yr in zip(row,tgt)] for row,tgt,s in zip(xs,targets,levels)]
    out, g, cand = decode(d,e,teacher,2,[0,1],1.)
    assert near(g,.2/math.sqrt(2)) and near(out[0][0],.2)
    assert len(calls)==1 and len(calls[0][0])==2
    print("PASS one batched teacher call and corrected acceptance")
    assert all(near(calls[0][0][k][0][j],s*e[0][j])
               for k,s in enumerate((.2,.8)) for j in range(3))
    print("PASS shared-noise interpolation")
    out2,g2,_ = decode(d,e,teacher,2,[0,1],g)
    assert near(out2[0][0],.2) and near(g,g2)
    out3,_,_ = decode(d,e,teacher,2,[0,1],g/2)
    assert near(out3[0][0],.8)
    print("PASS threshold equality and high-noise redraw")
    _,gtail,_ = decode(d,e,teacher,3,[0,1],1.)
    _,ggrip,_ = decode(d,e,teacher,2,[0,1,2],1.)
    assert gtail > g and ggrip > g
    print("PASS executed-prefix and gripper-mask negative controls")
    def oracle(xs,levels):
        return [[[ (x-2)/s for x in row] for row in batch]
                for batch,s in zip(xs,levels)]
    out,_,_ = decode([[2.]], [[-1.]], oracle,1,[0],1.)
    assert near(out[0][0],2.)
    assert near((1-.8)*2+.8*(-1)+.8*(-3),-2.8)
    print("PASS reverse Euler sign and wrong-sign counterexample")
    for args in [(d,e,teacher,0,[0],1.),(d,e,teacher,2,[],1.),
                 (d,[[float("nan")]*3]*3,teacher,2,[0],1.)]:
        try:
            decode(*args)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("PASS invalid prefix, mask and nonfinite fail closed")
    print("PASS ALL: SpecWAM independent synthetic contracts")

if __name__ == "__main__":
    test()
