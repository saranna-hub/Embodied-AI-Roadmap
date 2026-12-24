"""Independent synthetic clock and pairing tests; no Aria hardware or SDK needed."""
from bisect import bisect_left


def map_ns(t, pairs, max_gap_ns):
    """Map a single monotonic clock segment; no extrapolation."""
    if len(pairs) < 2 or any(x1 <= x0 or y1 <= y0 for (x0,y0),(x1,y1) in zip(pairs,pairs[1:])):
        raise ValueError('invalid_or_reset_clock_segment')
    xs = [x for x, _ in pairs]
    j = bisect_left(xs, t)
    if j < len(xs) and xs[j] == t:
        return pairs[j][1]
    if j == 0 or j == len(xs):
        return None
    x0,y0 = pairs[j-1]
    x1,y1 = pairs[j]
    if x1-x0 > max_gap_ns:
        return None
    return y0 + ((t-x0)*(y1-y0)+(x1-x0)//2)//(x1-x0)


def nearest(ts, t, tolerance_ns):
    if not ts or any(a >= b for a,b in zip(ts,ts[1:])):
        raise ValueError('timestamps_not_strictly_increasing')
    j = bisect_left(ts,t)
    candidates = [i for i in (j-1,j) if 0 <= i < len(ts)]
    i = min(candidates,key=lambda i:(abs(ts[i]-t),ts[i]))
    return i if abs(ts[i]-t) <= tolerance_ns else None


def test():
    s = 10**9
    epoch = 1_700_000_000*s
    # 20 ppm fast reference relative to local, offset deliberately large.
    pairs = [(i*s, epoch+i*s+i*20_000) for i in range(4)]
    t = 1_500_000_000
    ref = map_ns(t,pairs,2*s)
    assert ref == epoch+t+30_000
    assert map_ns(ref,[(y,x) for x,y in pairs],2*s) == t
    print('PASS centered integer clock mapping and roundtrip')
    assert map_ns(-1,pairs,2*s) is None
    assert map_ns(4*s,pairs,2*s) is None
    assert map_ns(t,[pairs[0],pairs[-1]],2*s) is None
    try:
        map_ns(t,[pairs[0],pairs[1],pairs[0]],2*s)
    except ValueError:
        pass
    else:
        raise AssertionError('clock reset accepted')
    print('PASS reject reset, gaps and extrapolation')
    # Identical clock domains still do not guarantee identical exposure times.
    assert nearest([0,10,20],15,5) == 1
    assert nearest([0,10,20],15,4) is None
    anchor = [epoch+i*100_000_000 for i in range(4)]
    delayed = [v+57_325_000 for v in anchor]
    assert all(nearest(delayed,t,2_000_000) is None for t in anchor)
    print('PASS reject asynchronous exposures even with aligned clocks')
    # A nearest-neighbor lookup alone can reuse the same source frame.
    idx = [nearest([0,100],t,60) for t in [0,40,80]]
    assert idx == [0,0,1]
    assert len(set(idx)) < len(idx)
    print('PASS detect frame reuse on faster output grid')
    # 0.4 m lever arm at 1 rad/s with 10 ms skew -> 4 mm first-order error.
    assert abs(1000*.4*1*.010 - 4) < 1e-12
    print('PASS motion-dependent spatial error budget')
    print('PASS ALL: Aria Gen2 independent synthetic clock contracts')


if __name__ == '__main__':
    test()
