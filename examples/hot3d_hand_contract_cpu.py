"""Independent synthetic tests; not an official HOT3D benchmark."""
import csv
import io
import math
from bisect import bisect_left


def parse_mask(text):
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        key = (row['stream_id'], int(row['timestamp[ns]']))
        if key in out or row['mask'] not in ('True', 'False'):
            raise ValueError('duplicate key or invalid boolean')
        out[key] = row['mask'] == 'True'
    return out


def join_masks(keys, masks):
    # Missing evidence is explicitly unknown; only all True passes.
    return {k: all(m.get(k) is True for m in masks) for k in keys}


def nearest(t, ts, max_dt):
    i = bisect_left(ts, t)
    candidates = ts[max(0, i-1):i+1]
    if not candidates:
        return None
    s = min(candidates, key=lambda x: (abs(x-t), x))
    return s if abs(s-t) <= max_dt else None


def score(expected, pred, threshold=5):
    if not expected or not set(pred) <= set(expected):
        raise ValueError('invalid expected/pred keys')
    errors = [math.dist(expected[k], pred[k]) for k in expected if k in pred]
    n = len(expected)
    return len(errors)/n, sum(errors)/len(errors) if errors else None, sum(e <= threshold for e in errors)/n


def main():
    a = parse_mask('timestamp[ns],stream_id,mask\n100,cam0,True\n100,cam1,False\n')
    b = parse_mask('timestamp[ns],stream_id,mask\n100,cam1,True\n100,cam0,True\n101,cam0,True\n')
    assert join_masks(b, [a,b]) == {('cam1',100):False, ('cam0',100):True, ('cam0',101):False}
    print('PASS stream+timestamp keyed mask join and missing reject')
    try:
        parse_mask('timestamp[ns],stream_id,mask\n100,cam0,True\n100,cam0,False\n')
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate accepted')
    assert nearest(104, [100,110], 4) == 100
    assert nearest(105, [100,110], 4) is None
    print('PASS duplicate reject and nearest time bound')
    gt = {('s',t,side):(0 if side==0 else 100,0,0) for t in range(5) for side in (0,1)}
    sparse = {k:(p[0]+1,0,0) for k,p in gt.items() if k[1]==0}
    dense = {k:(p[0]+3,0,0) for k,p in gt.items()}
    assert score(gt,sparse)==(0.2,1.0,0.2)
    assert score(gt,dense)==(1.0,3.0,1.0)
    print('PASS missing prediction denominator: 1 mm / 20% vs 3 mm / 100%')
    swap = {k:gt[(k[0],k[1],1-k[2])] for k in gt}
    assert score(gt,swap)==(1.0,100.0,0.0)
    print('PASS identity swap despite full coverage')
    # At 30 Hz, a one-frame fault at frame 5 is invisible to stride-10 evaluation.
    errors = [100 if i==5 else 0 for i in range(30)]
    assert max(errors[::10])==0 and max(errors)==100
    print('PASS sparse evaluation aliases short failures')
    print('PASS ALL: HOT3D independent synthetic contracts')


if __name__ == '__main__':
    main()
