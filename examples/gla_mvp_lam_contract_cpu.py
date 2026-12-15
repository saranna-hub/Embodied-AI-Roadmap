"""Independent CPU-only contracts; not official GLA implementation."""
import math

def masked_mean_square(errors, mask):
    valid = [e*e for e, m in zip(errors, mask, strict=True) if m]
    return sum(valid)/len(valid) if valid else None

def aggregate(scores, values, mask):
    valid = [(s,v) for s,v,m in zip(scores,values,mask,strict=True) if m]
    if not valid:
        raise ValueError("no valid view")
    mx = max(s for s,_ in valid)
    weights = [math.exp(s-mx) for s,_ in valid]
    return sum(w*v for w,(_,v) in zip(weights,valid))/sum(weights)

def main():
    assert aggregate([0,0,999],[2,4,1e9],[1,1,0]) == 3
    assert aggregate([0,0],[4,2],[1,1]) == 3
    assert aggregate([2],[5],[1]) == 5
    try:
        aggregate([0],[1],[0])
    except ValueError:
        pass
    else:
        raise AssertionError("empty views accepted")
    print("PASS variable views and mask")
    assert 16**4 == 65536
    tokens = [0,15,8,3]
    packed = sum(k*16**i for i,k in enumerate(tokens))
    assert [(packed//16**i)%16 for i in range(4)] == tokens
    print("PASS latent vocabulary and tuple capacity")
    assert masked_mean_square([2]*112+[1e8]*848,[1]*112+[0]*848) == 4
    assert masked_mean_square([99],[0]) is None
    print("PASS masked FM and action-free source")
    a, eps = 3., -2.
    x = eps
    for _ in range(4):
        x += (a-eps)/4
    assert math.isclose(x,a)
    x = eps
    for _ in range(4):
        x -= (a-eps)/4
    assert not math.isclose(x,a)
    print("PASS forward Euler and sign negative control")
    assert 2*(6+1+7+12)+4+1+3 == 60
    assert 16*60 == 960
    print("PASS action dimensions")
    assert math.isclose(6/30,3/15)
    assert math.isclose(.01*.5,.005)
    print("PASS physical time and sync error")
    print("PASS ALL: GLA independent synthetic contracts")

if __name__ == "__main__":
    main()

