from math import sin, cos, sqrt, pi, hypot

def signal(t):
    return 1.4 + 0.45*sin(2*pi*0.7*t) + 0.22*cos(2*pi*1.13*t)

def fit(cam, imu_fn, candidates):
    def loss(dt):
        return sum((w-imu_fn(t+dt))**2 for t,w in cam)/len(cam)
    return min(candidates, key=loss), loss

candidates=[i/1000 for i in range(-40,41)]
true_dt=0.013
cam=[(i/20, signal(i/20+true_dt)) for i in range(1,201)]
dt, loss=fit(cam,signal,candidates)
assert abs(dt-true_dt)<1e-12 and loss(-dt)>1e-5
print('PASS offset sign and varying motion',dt,loss(-dt))
_, flat=fit([(i/20,1.0) for i in range(1,201)],lambda t:1.0,candidates)
assert max(map(flat,candidates))-min(map(flat,candidates))==0
print('PASS constant-rate degeneracy')
# J=[1,omega]; normal matrix determinant = n*sum(omega^2)-sum(omega)^2

def det(ws):
    return len(ws)*sum(w*w for w in ws)-sum(ws)**2
assert det([1.0]*20)==0 and det([signal(i/20) for i in range(20)])>0
print('PASS rotation/time coupling rank')
# lever arm displacement for rotation theta, exact circle chord
r=0.4; omega=2.0; dt=0.01
err=2*r*sin(omega*dt/2)
assert 0.00799<err<0.00801
print('PASS static wrist world error mm',err*1000)
# 180deg rotation about z; inverse translation -R^T t = (1,2,-3)
p=(4.,5.,6.); t=(1.,2.,3.)
q=(-p[0]+t[0],-p[1]+t[1],p[2]+t[2]); p2=(-q[0]+t[0],-q[1]+t[1],q[2]-t[2])
assert p2==p
print('PASS transform roundtrip')
print('PASS ALL: Kalibr synthetic observability contracts')
