"""Independent TRACE teaching contracts; no author code, weights or GPU."""
import math

def crop(probs, qs, ks):
    if not qs or not ks or len(set(qs)) != len(qs) or len(set(ks)) != len(ks):
        raise ValueError("invalid token indices")
    if any(i < 0 or i >= len(probs) for i in qs):
        raise ValueError("query out of range")
    if any(j < 0 or j >= len(probs[i]) for i in qs for j in ks):
        raise ValueError("key out of range")
    return [[probs[i][j] for j in ks] for i in qs]

def mean_maps(maps):
    if not maps or not maps[0] or not maps[0][0]:
        raise ValueError("empty attention")
    h,w=len(maps[0]),len(maps[0][0])
    if any(len(m)!=h or any(len(row)!=w for row in m) for m in maps):
        raise ValueError("shape mismatch")
    if any(not math.isfinite(x) or not 0<=x<=1 for m in maps for row in m for x in row):
        raise ValueError("invalid probability")
    return [[sum(m[i][j] for m in maps)/len(maps) for j in range(w)] for i in range(h)]

def center(m):
    total=sum(sum(row) for row in m)
    if total<=0: raise ValueError("zero mass")
    return (sum(j*x for row in m for j,x in enumerate(row))/total,
            sum(i*x for i,row in enumerate(m) for x in row)/total)

def causal_prefix_mean(seq):
    # Educational causal aggregator, not a learned Transformer.
    return [sum(seq[:i+1])/(i+1) for i in range(len(seq))]

def alarm(scores, alpha, tau, k):
    if not 0<alpha<=1 or not 0<tau<1 or type(k)!=int or k<1:
        raise ValueError("invalid alarm rule")
    s=None; count=0; first=None; history=[]
    for i,p in enumerate(scores,1):
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError("invalid score")
        s=p if s is None else alpha*p+(1-alpha)*s
        history.append(s)
        count=count+1 if s>tau else 0
        if first is None and count>=k: first=i
    return first,history

def metrics(failed_alarm, success_alarm, horizon):
    if not failed_alarm or not success_alarm or horizon<=0:
        raise ValueError("invalid evaluation")
    if any(t is not None and not 0<=t<=horizon for t in failed_alarm+success_alarm):
        raise ValueError("invalid alarm time")
    tp=sum(t is not None for t in failed_alarm)
    tn=sum(t is None for t in success_alarm)
    return ((tp/len(failed_alarm)+tn/len(success_alarm))/2,
            (sum(1-t/horizon for t in failed_alarm if t is not None)/len(failed_alarm)+tn/len(success_alarm))/2)

if __name__=="__main__":
    m=crop([[.6,.3,.1],[.2,.2,.6]],[0,1],[1,2])
    assert math.isclose(sum(m[0]),.4)
    print("PASS crop after global softmax")
    assert mean_maps([[[.2,.4]],[[.4,.6]]]) == [[(.2+.4)/2,.5]]
    print("PASS denoising average")
    assert center([[0,0],[0,1]]) == (1,1) and center([[1,0],[0,0]]) == (0,0)
    print("PASS center displacement")
    assert causal_prefix_mean([1,2,3])==causal_prefix_mean([1,2,3,999])[:3]
    print("PASS causal prefix invariance (toy aggregator)")
    first,h=alarm([.2,.9,.9,.9,.9],.5,.8,2)
    assert first==5 and math.isclose(h[-1],.85625)
    assert alarm([.8,.8,.81,.8,.81,.81],1,.8,2)[0]==6
    print("PASS EMA strict threshold and reset")
    assert metrics([5,None],[None,None],10)==(.75,.625)
    print("PASS balanced accuracy and TWA")
    for bad in [float("nan"),1.2,-.1]:
        try: alarm([bad],.5,.8,2)
        except ValueError: pass
        else: raise AssertionError("bad score accepted")
    print("PASS invalid scores rejected")
    print("PASS ALL: TRACE independent synthetic contracts")
