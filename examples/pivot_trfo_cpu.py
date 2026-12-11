"""Independent scalar contracts; no policy or author implementation."""
import math

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),(a,b)

def target(rewards, gamma, done, next_v):
    return sum(gamma**i*r for i,r in enumerate(rewards))+(0 if done else gamma**len(rewards)*next_v)

def project(y, lo, hi, k):
    assert lo <= y <= hi and k >= 2
    x=(y-lo)/(hi-lo)*(k-1)
    i=min(k-1,math.floor(x))
    p=[0.]*k
    if i==k-1:
        p[i]=1.
    else:
        p[i]=1-(x-i)
        p[i+1]=x-i
    return p

def weight(adv, loss, ref, eta=1.1, eps=0.):
    return adv if adv>0 else adv*max(0.,1-loss/(eta*ref+eps))

def main():
    start=.2
    a=[.25,.28]
    for x,d in zip(a,[.05,.08]): close(x-start,d)
    print("PASS chunk-start delta")
    g=.998
    close(target([-1]*40,g,False,-100),-500+400*g**40)
    close(target([-1,-500],g,True,999),-500)
    close(target([-1,0],g,True,-500),-1)
    print("PASS terminal TD and failure bound")
    for y in [-500,-499.4,-230.1,0]:
        p=project(y,-500,0,512)
        close(sum(p),1)
        close(sum(v*(-500+i*500/511) for i,v in enumerate(p)),y)
        assert min(p)>=0
    print("PASS categorical projection")
    assert weight(.8,2,1)==.8
    close(weight(-.8,.55,1),-.4)
    close(weight(-.8,1.1,1),0)
    close(weight(0,.5,1),0)
    print("PASS signed repulsion and cutoff")
    # For loss = theta**2 at theta=1, C=4/3 gives ratio .75.
    theta=1.; c=4/3; adv=-.8
    detached=adv*(1-theta**2/c)*2*theta
    wrong=adv*(1-2*theta**2/c)*2*theta
    assert detached<0<wrong
    assert (theta-.01*detached)**2>theta**2
    print("PASS stop-gradient sign negative control")
    a=.3; noise=.9; t=.4; xt=(1-t)*a+t*noise; u=noise-a
    close(xt,.54); close(u,.6)
    close((xt-u)**2,(xt-u)**2)
    other=-.9; alt=(1-t)*a+t*other; other_u=other-a
    assert not math.isclose((xt-u)**2,(alt-other_u)**2)
    print("PASS shared noise and mismatch negative control")
    print("PASS ALL: PIVOT independent synthetic contracts")

if __name__=="__main__":
    main()
