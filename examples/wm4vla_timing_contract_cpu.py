"""Independent WM4VLA synthetic timing and data contracts; no model reproduction."""
from math import ceil, isclose

def horizon(w, p, dt, aligned=False):
    assert min(w, p) >= 0 and dt > 0
    return ceil(w / dt) + ceil(p / dt) if aligned else ceil((w + p) / dt)

def pack(actions, h, D, m):
    if not (1 <= h <= D and len(actions) >= h):
        raise ValueError("unsupported or uncommitted horizon")
    if any(len(a) != m for a in actions[:h]):
        raise ValueError("action ABI")
    return [list(a) + [1] for a in actions[:h]] + [[0] * (m + 1) for _ in range(D-h)]

def sample(frames, actions, k, h, H):
    t = k + h
    if k < 0 or h < 1 or t >= len(frames) or t + H > len(actions):
        raise ValueError("cross-episode or incomplete sample")
    return frames[k], actions[k:t], frames[t], actions[t:t+H]

def accept_prediction(req_version, live_version, h, D, remaining):
    return req_version == live_version and 1 <= h <= min(D, remaining)

def main():
    assert [horizon(31.3, 63.7, 63.7/d) for d in (1,2,3,4)] == [2,3,5,6]
    assert horizon(31.3, 63.7, 50) == 2
    assert horizon(31.3, 63.7, 50, True) == 3
    assert horizon(0, 157.74, 50) == 4
    print("PASS continuous versus tick-aligned timing")
    a = pack([[0,0], [2,-1]], 2, 4, 2)
    assert a[0] == [0,0,1] and a[2] == [0,0,0]
    for h in (0,3,5):
        try: pack([[0,0], [2,-1]], h, 4, 2)
        except ValueError: pass
        else: raise AssertionError("invalid horizon accepted")
    print("PASS real-zero versus padded actions")
    f,p,t,u = sample(list(range(20)), list(range(100,120)), 3, 4, 5)
    assert (f,p,t,u) == (3,[103,104,105,106],7,[107,108,109,110,111])
    try: sample(list(range(20)), list(range(100,120)), 17, 4, 5)
    except ValueError: pass
    else: raise AssertionError("episode boundary")
    print("PASS target-time expert chunk and episode boundaries")
    assert accept_prediction(2,2,3,6,4)
    assert not accept_prediction(2,3,3,6,4)
    assert not accept_prediction(2,2,5,6,4)
    print("PASS committed queue version invalidation")
    z0, eps = 2.0, -3.0
    z, v = eps, eps-z0
    for _ in range(10): z += -0.1*v
    assert isclose(z,z0,abs_tol=1e-10)
    assert not isclose(eps+v,z0)
    print("PASS reverse flow sign")
    assert isclose((55.91-47.56)/(60.53-47.56),0.644,abs_tol=0.001)
    assert isclose(0.2*0.15,0.03)
    print("PASS oracle gain and physical latency error")
    print("PASS ALL: WM4VLA independent synthetic contracts")

if __name__ == "__main__":
    main()
