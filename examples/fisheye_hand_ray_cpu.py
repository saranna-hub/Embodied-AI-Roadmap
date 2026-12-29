"""Independent synthetic geometry checks; no trained model or real sensor."""
import numpy as np
from math import atan2, sin, cos, pi

K = np.array([300., 310., 320., 240.])  # fx, fy, cx, cy
D = np.array([.04, -.002, .0001, 0.])

def radial(t):
    return t * (1 + sum(k*t**(2*i+2) for i, k in enumerate(D)))

def project(p):
    r = np.linalg.norm(p[:2]); t = atan2(r, p[2])
    assert p[2] > 0
    xy = p[:2]/r*radial(t) if r else np.zeros(2)
    return xy*K[:2]+K[2:]

def ray(uv):
    xy = (uv-K[2:])/K[:2]; rd = np.linalg.norm(xy)
    if rd == 0: return np.array([0.,0.,1.])
    lo, hi = 0., 1.4  # calibrated monotonic domain of this toy camera
    if rd > radial(hi): raise ValueError('outside calibrated angular domain')
    for _ in range(60):
        mid = (lo+hi)/2
        if radial(mid) < rd: lo = mid
        else: hi = mid
    t = (lo+hi)/2
    return np.r_[xy/rd*sin(t), cos(t)]

def triangulate(centers, rays, min_angle_deg=2.):
    if len(rays) < 2: raise ValueError('too few views')
    angles = [np.arccos(np.clip(abs(a@b),0,1))*180/pi for i,a in enumerate(rays) for b in rays[i+1:]]
    if max(angles) < min_angle_deg: raise ValueError('poor parallax')
    H = np.zeros((3,3)); b = np.zeros(3)
    for c,d in zip(centers,rays):
        M = np.eye(3)-np.outer(d,d); H += M; b += M@c
    p = np.linalg.solve(H,b)
    if any((p-c)@d <= 0 for c,d in zip(centers,rays)): raise ValueError('negative depth')
    return p

p = np.array([.24,.09,.42]); cs = [np.array([-.06,0.,0.]), np.array([.06,0.,0.])]
uv = [project(p-c) for c in cs]; ds = [ray(u) for u in uv]
assert max(np.linalg.norm(project(d)-u) for d,u in zip(ds,uv)) < 1e-8
assert np.linalg.norm(triangulate(cs,ds)-p) < 1e-9
print('PASS fisheye ray roundtrip and metric triangulation')
wrong = [np.r_[(u-K[2:])/K[:2],1.] for u in uv]; wrong = [d/np.linalg.norm(d) for d in wrong]
e = np.linalg.norm(triangulate(cs,wrong)-p)*1000
assert e > 5
print(f'PASS wrong pinhole negative control: {e:.2f} mm')
for cc,dd in [(cs[:1],ds[:1]),(cs,[ds[0],ds[0]])]:
    try: triangulate(cc,dd)
    except ValueError: pass
    else: raise AssertionError('degenerate input accepted')
print('PASS missing view and parallel rays rejected')
# A virtual crop rotation maps original rays into a new camera, not just new K.
a=.3; R=np.array([[cos(a),0,-sin(a)],[0,1,0],[sin(a),0,cos(a)]])
d=ds[0]; q=R@d; crop=np.array([240.,240.])*q[:2]/q[2]+128
back=R.T@np.r_[(crop-128)/240,1.]; back/=np.linalg.norm(back)
assert np.linalg.norm(back-d)<1e-10
print('PASS virtual camera crop inverse rotation')
# Two perfect images can be inconsistent in time: use moving hand in second view.
p_late=p+np.array([.01,0,0]); mixed=[ds[0],ray(project(p_late-cs[1]))]
e=np.linalg.norm(triangulate(cs,mixed)-p)*1000
assert e>5
print(f'PASS 10 mm inter-view motion negative control: {e:.2f} mm')
print('PASS ALL: independent fisheye hand ray contracts')
