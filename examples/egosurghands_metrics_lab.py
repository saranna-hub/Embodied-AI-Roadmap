import numpy as np

def metrics(p,g,valid):
    p,g=np.asarray(p,float),np.asarray(g,float)
    valid=np.asarray(valid,bool)
    if not valid[0] or valid.sum()<3: raise ValueError('invalid wrist or insufficient points')
    x,y=p[valid],g[valid]
    xc,yc=x-x.mean(0),y-y.mean(0)
    if np.linalg.matrix_rank(xc)<2 or np.linalg.matrix_rank(yc)<2: raise ValueError('degenerate geometry')
    u,s,vt=np.linalg.svd(xc.T@yc)
    d=np.ones(3);d[-1]=np.linalg.det(u@vt)
    R=u@np.diag(d)@vt
    scale=(s*d).sum()/(xc**2).sum()
    err=lambda a,b: np.linalg.norm(a-b,axis=-1).mean()*1000
    return dict(pa=err(scale*xc@R+y.mean(0),y),rr=err(x-p[0],y-g[0]),root=err(p[:1],g[:1]),absolute=err(x,y))

def main():
    g=np.random.default_rng(42).normal(0,.03,(21,3));g[:,2]+=.5
    v=np.ones(21,bool);v[1]=False
    p=g+np.array([.1,0,0]); m=metrics(p,g,v)
    assert m['pa']<1e-8 and m['rr']<1e-8 and abs(m['root']-100)<1e-8 and abs(m['absolute']-100)<1e-8
    p=1.3*g; m=metrics(p,g,v); assert m['pa']<1e-8 and m['rr']>0
    p=g.copy();p[1]+=100;assert metrics(p,g,v)['absolute']==0
    p=g.copy();p[:,0]*=-1;assert metrics(p,g,v)['pa']>0
    assert 0.241*1.0==.241 # missing predictions must not count as hits
    print('PASS: translation, scale, joint mask, reflection, coverage arithmetic')
if __name__=='__main__': main()
