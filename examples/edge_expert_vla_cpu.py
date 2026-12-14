"""Independent EE-VLA synthetic contracts (stdlib only; no model weights)."""
import math

def mask(groups, valid):
    return [[gj <= gi and vi and vj
             for gj, vj in zip(groups, valid)]
            for gi, vi in zip(groups, valid)]

def attention(scores, values, allowed):
    idx = [i for i, yes in enumerate(allowed) if yes]
    if not idx:
        return 0.0
    m = max(scores[i] for i in idx)
    w = [math.exp(scores[i] - m) for i in idx]
    return sum(v * values[i] for v, i in zip(w, idx)) / sum(w)

def main():
    g = [0, 0, 1, 1, 2, 2]
    m = mask(g, [True] * 6)
    assert m[0] == [True, True, False, False, False, False]
    assert m[2] == [True, True, True, True, False, False]
    assert all(m[4])
    assert all(mask([0, 2], [True, True])[1])
    print("PASS block direction and no-edge case")
    masked = mask(g, [True, True, False, True, True, True])
    assert all(not row[2] for row in masked)
    assert not any(masked[2])
    assert attention([0, 0], [4, 0], [True, False]) == 4
    assert attention([0, 0], [4, 0], [True, True]) == 2
    assert attention([0, 0], [4, 0], [False, False]) == 0
    print("PASS invalid edge masking and zero-value negative control")
    L, A, K, T, d = 300, 50, 4, 256, 1024
    B = K*T
    assert (L+B)**2-L**2 == 2*L*B+B*B == 1662976
    assert A*(L+B+A)-A*(L+A) == A*B == 51200
    assert (A+K)*(L+A+K)-A*(L+A) == K*(L+2*A+K) == 1616
    assert A*T == 12800 and d+L+2*A+K == 1428
    assert 1*8 < d+L+2*1+K
    print("PASS dense score and small-action counterexample")
    assert K*768*2*20 == 122880
    assert K*256*256*3*20 == 15728640
    assert 15728640/122880 == 128
    print("PASS raw payload accounting")
    a, eps, R = 2., -3., 10
    x = eps
    for _ in range(R):
        x -= (eps-a)/R
    assert math.isclose(x, a)
    print("PASS reverse-time Euler sign")
    print("PASS ALL: EE-VLA independent synthetic contracts")

if __name__ == "__main__":
    main()
