"""Independent CPU numerical examples; no model weights or GPU evaluation."""
import math

def euler(beta,kappa,n,delta=0.0):
    x,y=0.0,delta
    for k in range(n):
        x+=(1+beta*k/n)/n
        y*=1-kappa/n
    return x,y

def persistent(errors,tol):
    ok=True
    ans=None
    for n in sorted(errors,reverse=True):
        ok=ok and errors[n]<=tol
        if ok:
            ans=n
    return ans

def rk4_reverse(v,x,n):
    h=-1/n
    for k in range(n):
        t=1+k*h
        a=v(t,x)
        b=v(t+h/2,x+h*a/2)
        c=v(t+h/2,x+h*b/2)
        d=v(t+h,x+h*c)
        x+=h*(a+2*b+2*c+d)/6
    return x

def main():
    for n in (1,10,20,40):
        x,y=euler(0.2,40,n,1e-6)
        assert math.isclose(1.1-x,0.1/n,abs_tol=1e-12)
        assert math.isclose(y,(1-40/n)**n*1e-6,abs_tol=1e-15)
    assert abs(euler(0.2,40,10,1e-6)[1])>1e-6
    assert abs(euler(0.2,40,20,1e-6)[1])<=1e-6
    print("PASS exact independent accuracy and stability")
    mu=2+10j
    assert abs(1-mu/25)>1 and abs(1-mu/26)<=1+1e-12
    print("PASS complex eigenvalue condition")
    for n in (1,2,10,128):
        ts=[(n-k)/n for k in range(n)]
        assert ts[-1]==1/n and min(ts)>0
        assert max((0.9/t)/n for t in ts)<=1+1e-12
    print("PASS sampler grid excludes endpoint")
    assert persistent({1:.2,2:.04,3:.08,4:.03,5:.02},.05)==4
    assert persistent({1:.01,2:.08},.05) is None
    print("PASS persistent threshold")
    assert abs(0.8)<1 and math.hypot(-4,0.8)>4
    print("PASS nonnormal counterexample")
    assert abs(rk4_reverse(lambda t,x:2*x,1,64)-math.exp(-2))<1e-7
    assert math.isclose(rk4_reverse(lambda t,x:3,5,10),2)
    print("PASS reverse RK4 sign and exact oracle")
    print("PASS ALL: Pi05 Euler independent synthetic contracts")

if __name__=="__main__":
    main()
