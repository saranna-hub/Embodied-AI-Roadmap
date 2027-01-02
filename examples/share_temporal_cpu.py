"""Independent synthetic geometry/causality checks; not SHaRe model inference."""
import numpy as np


def depth(d, f, b, cl, cr):
    den = d + cr - cl
    if den <= 0 or f <= 0 or b <= 0:
        raise ValueError('invalid rectified geometry')
    return f * b / den


def fuse(zm, zg, sm, sg, valid):
    if not valid:
        return zm
    if min(sm, sg) <= 0 or not np.isfinite([zm, zg, sm, sg]).all():
        raise ValueError('invalid uncertainty')
    w = sm**2 / (sm**2 + sg**2)
    return w * zg + (1-w) * zm


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def blend_rotation(r, prev, gain):
    # Independent 6D Gram-Schmidt residual oracle (column convention).
    a = np.eye(3)[:,:2] + gain * ((r.T @ prev)[:,:2] - np.eye(3)[:,:2])
    u = a[:,0] / np.linalg.norm(a[:,0])
    v = a[:,1] - u * (u @ a[:,1])
    if np.linalg.norm(v) < 1e-8:
        raise ValueError('degenerate rotation')
    v /= np.linalg.norm(v)
    return r @ np.column_stack((u,v,np.cross(u,v)))


def refine(rows):
    out = []
    for t, identity, valid, p, r in rows:
        if out and t <= out[-1][0]:
            raise ValueError('nonmonotonic time')
        use = bool(valid and out and out[-1][2] and identity == out[-1][1]
                   and 0 < t-out[-1][0] <= 0.080000001)
        if use:
            prev = out[-1]
            p = p + .25*(prev[3]-p)
            r = blend_rotation(r, prev[4], .25)
        out.append((t,identity,valid,p,r,use))
    return out


def main():
    assert abs(depth(62,600,.065,300,303)-.6) < 1e-12
    wrong = depth(62,600,.065,300,300)
    print(f'PASS principal point offset: omitted offset error {abs(wrong-.6)*1000:.2f} mm')
    assert abs(fuse(.65,.60,.04,.01,True)-.60294117647)<1e-9
    assert fuse(.65,float('nan'),.04,float('nan'),False)==.65
    print('PASS uncertainty and invalid depth fallback')
    r=blend_rotation(rz(np.deg2rad(-179)),rz(np.deg2rad(179)),.5)
    assert np.allclose(r.T@r,np.eye(3)) and abs(np.linalg.det(r)-1)<1e-10
    assert abs(abs(np.arctan2(r[1,0],r[0,0]))-np.pi)<1e-10
    print('PASS rotation wraparound and SO(3)')
    p=np.array([.1,0,.6]); I=np.eye(3)
    rows=[(0,'L',True,p,I),(.04,'L',True,p+.02,I),(.08,'L',False,p,I),(.12,'L',True,p,I),(.24,'L',True,p,I),(.28,'R',True,p,I)]
    res=refine(rows)
    assert [x[-1] for x in res]==[False,True,False,False,False,False]
    assert np.array_equal(res[3][3],p) and not res[2][2]
    print('PASS gap, missing hand, identity reset and no invented observation')
    for n in range(1,len(rows)+1):
        for a,b in zip(refine(rows[:n]),res[:n]):
            assert np.array_equal(a[3],b[3]) and np.array_equal(a[4],b[4])
    print('PASS prefix invariance')
    # A fixed world wrist appears to move in a translated camera.
    pw=np.array([.1,0,.6]); c0=np.zeros(3); c1=np.array([.04,0,0])
    raw0,raw1=pw-c0,pw-c1
    bad=.75*raw1+.25*raw0+c1
    assert np.allclose(raw0+c0,raw1+c1)
    assert abs(np.linalg.norm(bad-pw)-.01)<1e-12
    print('PASS camera motion negative control: camera-frame EMA creates 10 mm world error')
    print('PASS ALL: SHaRe independent synthetic contracts')


if __name__=='__main__':
    main()
