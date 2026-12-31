"""Independent synthetic pinhole geometry checks; not a paper reproduction."""
import itertools
import numpy as np

F = 600.0
P = np.array([0.03, 0.02, 0.65])
C = np.array([[-.09,0,0],[.09,0,0],[0,.08,0],[0,-.08,0]])

def project(p,c):
    q=p-c
    return F*q[:2]/q[2]

def jac(p,c):
    x,y,z=p-c
    return F*np.array([[1/z,0,-x/z**2],[0,1/z,-y/z**2]])

def linear(c,u):
    d=np.c_[u/F,np.ones(len(u))]; d/=np.linalg.norm(d,axis=1)[:,None]
    m=np.eye(3)-d[:,:,None]*d[:,None,:]
    return np.linalg.solve(m.sum(0),np.einsum('nij,nj->i',m,c))

def angle(p,c):
    d=p-c; d/=np.linalg.norm(d,axis=1)[:,None]
    return max(np.degrees(np.arccos(np.clip(abs(a@b),0,1))) for a,b in itertools.combinations(d,2))

def fit(c,u,s,gate=3.,min_views=3):
    candidates=[]
    for i,j in itertools.combinations(range(len(c)),2):
        try: p=linear(c[[i,j]],u[[i,j]])
        except np.linalg.LinAlgError: continue
        if np.any(p[2]-c[:,2]<=0) or angle(p,c[[i,j]])<1: continue
        r=np.array([np.linalg.norm(project(p,ci)-ui)/si for ci,ui,si in zip(c,u,s)])
        mask=r<=gate
        candidates.append((int(mask.sum()),-float(np.sum(np.minimum(r,gate)**2)),p,mask))
    if not candidates: raise ValueError('geometry')
    n,_,p,mask=max(candidates,key=lambda a:a[:2])
    if n<min_views: raise ValueError('support')
    for _ in range(8):
        if np.any(p[2]-c[:,2]<=0): raise ValueError('depth')
        J=np.vstack([jac(p,ci)/si for ci,si in zip(c[mask],s[mask])])
        r=np.concatenate([(ui-project(p,ci))/si for ci,ui,si in zip(c[mask],u[mask],s[mask])])
        dp=np.linalg.lstsq(J,r,rcond=None)[0]; p=p+dp
        if np.linalg.norm(dp)<1e-10: break
    res=np.array([np.linalg.norm(project(p,ci)-ui)/si for ci,ui,si in zip(c,u,s)])
    if np.any(p[2]-c[:,2]<=0) or not np.array_equal(mask,res<=gate): raise ValueError('unstable consensus')
    J=np.vstack([jac(p,ci)/si for ci,si in zip(c[mask],s[mask])]); H=J.T@J
    if angle(p,c[mask])<1 or np.linalg.cond(H)>1e6: raise ValueError('geometry')
    return p,np.linalg.inv(H),mask

def covariance(c,p,s):
    J=np.vstack([jac(p,ci)/si for ci,si in zip(c,s)])
    return np.linalg.inv(J.T@J)

def skew(v):
    x,y,z=v; return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

if __name__=='__main__':
    u=np.array([project(P,c) for c in C]); s=np.ones(4)
    p,S,m=fit(C,u,s); assert np.linalg.norm(p-P)<1e-10 and m.all()
    print('PASS clean triangulation')
    bad=u.copy(); bad[3]+=[70,-45]
    p,S,m=fit(C,bad,s); err=np.linalg.norm(linear(C,bad)-P)*1000
    assert m.sum()==3 and not m[3] and np.linalg.norm(p-P)<1e-10
    print(f'PASS high-confidence outlier: all-view linear error {err:.2f} mm; consensus rejects camera 3')
    wide=C[:2]; narrow=wide/10
    a=covariance(wide,P,np.ones(2)); b=covariance(narrow,P,np.ones(2))
    assert np.sqrt(b[2,2]/a[2,2])>9.9
    print(f'PASS depth std wide/narrow {np.sqrt(a[2,2])*1000:.2f}/{np.sqrt(b[2,2])*1000:.2f} mm')
    rng=np.random.default_rng(42); draws=[]
    for _ in range(2000):
        noisy=u+rng.normal(0,1,u.shape); p=linear(C,noisy)
        for _ in range(4):
            J=np.vstack([jac(p,c) for c in C]); r=(noisy-np.array([project(p,c) for c in C])).ravel()
            p+=np.linalg.lstsq(J,r,rcond=None)[0]
        draws.append(p)
    S=covariance(C,P,s); d=np.asarray(draws)-P
    hit=np.mean(np.einsum('ni,ij,nj->n',d,np.linalg.inv(S),d)<=7.8147279)
    assert .92<hit<.98
    print(f'PASS Gaussian 95% ellipsoid coverage {hit:.3f}')
    q=np.array([.4,0,0]); G=np.c_[np.eye(3),-skew(q)]
    Sh=np.diag([.002**2]*3+[.01**2]*3); Sw=G@Sh@G.T
    assert abs(np.sqrt(Sw[1,1])*1000-np.sqrt(20))<1e-9
    print(f'PASS shared head pose std {np.sqrt(Sw[1,1])*1000:.2f} mm; not divided by view count')
    try: fit(C[:2],u[:2],s[:2]); raise AssertionError('two views accepted')
    except ValueError: pass
    print('PASS insufficient independent support rejected')
    print('PASS ALL: EGO hand uncertainty synthetic contracts')
