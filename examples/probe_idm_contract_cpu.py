"""Independent ProBE synthetic contracts; no model or GPU."""
from math import cos, sin, pi, isclose

def close(a,b):
    assert isclose(a,b,abs_tol=1e-10), (a,b)

def rot(x,y,angle):
    return cos(angle)*x-sin(angle)*y,sin(angle)*x+cos(angle)*y

u=rot(10,0,-pi/6)
close(u[0],5*3**.5)
close(u[1],-5)
p=rot(*u,pi/6)
close(p[0],10)
close(p[1],0)
print("PASS action-frame inverse")

def losses(e):
    m=sum(e)/len(e)
    return m*m,sum(x*x for x in e)/len(e)

close(losses([1,-1])[0],0)
close(losses([1,-1])[1],1)
e=[1,2,4]
a,b=losses(e)
close(b-a,sum((x-sum(e)/len(e))**2 for x in e)/len(e))
print("PASS average-before-square and variance decomposition")

h=1e-5
num=(losses([1+h,2,4])[0]-losses([1-h,2,4])[0])/(2*h)
assert isclose(num,2*sum(e)/len(e)**2,rel_tol=1e-8)
print("PASS IDM gradient")

def share(pairs):
    active=[(a,b) for a,b in pairs if max(a,b)>=.01]
    return sum(max(a,b)<2*min(a,b) for a,b in active)/len(active) if active else 0.

close(share([(.12,.1),(.2,.1),(.001,.002),(.1,0)]),1/3)
close(share([(0,0)]),0)
assert 1-.99**10 < 1-.9**10 < 1-.5**10
print("PASS sharing threshold and regularization order")

# Reference anchored, not weight decay to zero.
def reg(w,ref,s,lam=.005,k=10):
    return lam*(1-s**k)*(w-ref)**2
close(reg(4,4,.5),0)
close(reg(5,4,1),0)
close((reg(5+h,4,.9)-reg(5-h,4,.9))/(2*h),2*.005*(1-.9**10))
print("PASS reference penalty gradient")

# Fixed open gripper must not supervise the actual task gripper.
residual=[[1,100],[-1,-100]]
active=[row[0] for row in residual]
close(losses(active)[0],0)
print("PASS non-gripper masking")
print("PASS ALL: ProBE independent synthetic contracts")
