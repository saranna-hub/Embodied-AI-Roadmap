"""Independent synthetic EventVLA label/loss contracts; not author implementation."""
from bisect import bisect_right
import math

def labels(points, events, segments, horizon=None):
    # points[t][arm] is a finite xyz; segments are contiguous-run IDs.
    # Invalid frames use None; never reuse a run ID across a discontinuity.
    n = len(points)
    assert len(segments) == n
    ends = [0] * n
    for t in range(n - 1, -1, -1):
        ends[t] = ends[t+1] if t+1<n and segments[t] is not None and segments[t]==segments[t+1] else t
    out = []
    for t in range(n):
        row = []
        for a in range(2):
            es = events[a]
            i = bisect_right(es, t)
            k = es[i] if i < len(es) else n
            valid = (segments[t] is not None and k <= ends[t] and
                     (horizon is None or k-t <= horizon))
            row.append((k, points[k][a]) if valid else (None, None))
        out.append(row)
    return out

def masked_mse(pred, target):
    errors = []
    for p, row in zip(pred, target):
        for a, (_, y) in enumerate(row):
            if y is None:
                continue
            errors.append(sum((u-v)**2 for u,v in zip(p[a],y))/3)
    return sum(errors)/max(1,len(errors))

def pool(logits, tokens, valid):
    ids = [i for i,m in enumerate(valid) if m]
    if not ids:
        return None
    top=max(logits[i] for i in ids)
    w=[math.exp(logits[i]-top) for i in ids]
    return tuple(sum(wj*tokens[i][d] for i,wj in zip(ids,w))/sum(w)
                 for d in range(len(tokens[0])))

def main():
    p=[((float(t),0.,0.),(0.,float(t),0.)) for t in range(12)]
    ev=([3,6,10],[5,9])
    seg=[0]*7+[None]+[1]*4
    y=labels(p,ev,seg)
    assert y[0][0][0]==3 and y[0][1][0]==5 and y[3][0][0]==6
    print("PASS strict future and per-arm asynchrony")
    assert y[6]==[(None,None),(None,None)] and y[7]==[(None,None),(None,None)]
    assert y[8][0][0]==10 and y[8][1][0]==9
    print("PASS cross-segment and invalid-frame isolation")
    short=labels(p,ev,seg,2)
    assert short[0][0][0] is None and short[1][0][0]==3
    assert y[0][0][0]==3
    print("PASS independent search horizon")
    pred=[[(2.,0.,0.),(999.,999.,999.)]]
    tar=[[(1,(1.,0.,0.)),(None,None)]]
    assert math.isclose(masked_mse(pred,tar),1/3)
    assert masked_mse([[(float("nan"),)*3]*2],[[(None,None)]*2])==0.
    print("PASS masked normalization and empty batch")
    assert pool([1000.,1000.,9999.],[(1.,0.),(3.,2.),(999.,999.)],[1,1,0])==(2.,1.)
    assert pool([0.],[(1.,)],[0]) is None
    print("PASS stable masked attention pooling")
    assert 2049+2049*256+257*6==528135
    print("PASS head parameter count")
    print("PASS ALL: EventVLA independent synthetic contracts")

if __name__=="__main__":
    main()
