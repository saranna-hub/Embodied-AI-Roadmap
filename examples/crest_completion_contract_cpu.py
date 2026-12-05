"""Independent CPU contracts for CREST; no author code or model weights."""
import math

STOP = (0., 0., 0., 0., 0., 0., -1.)

def counts(length, events):
    if any(not 0 <= e < length for e in events) or list(events) != sorted(set(events)):
        raise ValueError("invalid event indices")
    return [sum(e < t for e in events) for t in range(length)]

def align(actions, event, horizon, start, goal, parent):
    # Independent convention: action[event] causes completion.
    if not 0 <= event < len(actions) or not 0 <= start <= event + 1:
        raise ValueError("invalid window")
    cut = next((t for t in range(event + 1, len(actions))
                if actions[t-1][-1] <= 0 < actions[t][-1]), len(actions))
    if cut <= event + 1:
        raise ValueError("no observed STOP target")
    out, mask = [], []
    for t in range(start, start + horizon):
        valid = t < cut
        out.append(actions[t] if valid and t <= event else STOP if valid else (0.,)*7)
        mask.append(valid)
    return out, mask, goal, parent

def norm_clip(g, c=1.):
    scale = max(1., math.hypot(*g)/c)
    return tuple(x/scale for x in g)

def softmax_top(scores, n):
    top = sorted(scores, key=lambda x: -x[1])[:n]
    m = top[0][1]
    w = [math.exp(s-m) for _, s in top]
    return [(key, p/sum(w)) for (key, _), p in zip(top, w)]

def main():
    assert counts(13, [3,11])[3:5] == [0,1]
    assert counts(13,[3,11])[9:13] == [1,1,1,2]
    try:
        counts(13,[3,3])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate event accepted")
    print("PASS strict event observation indices")
    actions = [(0.1,0.,0.,0.,0.,0.,-1.) for _ in range(10)]
    actions[8] = (0.,0.,0.,0.,0.,0.,1.)
    a,m,g,p = align(actions,5,8,3,2,"source-A")
    assert a[:3] == actions[3:6] and a[3:5] == [STOP,STOP]
    assert m == [True]*5+[False]*3 and a[5:] == [(0.,)*7]*3
    b,bm,bg,bp = align(actions,2,5,1,1,"source-A")
    assert b[1] == actions[2] and b[2] == STOP and bg != g and bp == p
    print("PASS preserve completion action, slice and parent identity")
    assert sum(m)==5 and not m[5] and all(math.isfinite(x) for row in a for x in row)
    print("PASS invalid tail mask")
    mix = -math.log(.5*.9+.5*.1)
    average = -.5*(math.log(.9)+math.log(.1))
    assert abs(mix-math.log(2))<1e-12 and mix<average
    print("PASS mixture NLL not mean CE")
    beam=softmax_top([(str(i),-10000-i) for i in range(8)],4)
    assert len(beam)==4 and beam[0][0]=="0" and abs(sum(w for _,w in beam)-1)<1e-12
    entropy=-sum(w*math.log(w) for _,w in beam)
    assert 0<entropy<math.log(4)
    print("PASS stable top-B and entropy")
    separate=tuple(x+y for x,y in zip(norm_clip((10.,0.)),norm_clip((0.,1.))))
    joint=norm_clip((10.,1.))
    assert separate==(1.,1.) and joint[1]<.11
    print("PASS independent gradient clipping geometry")
    ever=[True,True,False,True]
    retained=[True,False,False,True]
    assert all(not s or e for s,e in zip(retained,ever))
    assert sum(ever)/4==.75 and sum(retained)/4==.5
    print("PASS strict vs ever success")
    print("PASS ALL: CREST independent synthetic contracts")

if __name__ == "__main__":
    main()
