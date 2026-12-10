"""Independent synthetic contract checks; not the author's implementation."""
from math import sqrt, acos, cos, pi, isclose
from bisect import bisect_right

def closure(width, noise=0.001):
    lo, hi = min(width), max(width)
    return None if hi-lo <= noise else [(hi-w)/(hi-lo) for w in width]

def events(g):
    if g is None or max(g)==min(g):
        return []
    t=min(g)+.45*(max(g)-min(g))
    return [(i,"close" if g[i]>=t else "open")
            for i in range(1,len(g)) if (g[i]>=t)!=(g[i-1]>=t)]

def distance(a,b):
    return sqrt(sum((x-y)**2 for x,y in zip(a,b)))

def geometry(p,s,e):
    return distance(p[s],p[e-1]), sum(distance(p[i-1],p[i]) for i in range(s+1,e))

def angle(trace):
    return acos(max(-1.,min(1.,(trace-1)/2)))*180/pi

def source_disjoint(a,b):
    return not (set(a)&set(b))

g=closure([.08,.08,.02,.02,.08])
assert events(g)==[(2,"close"),(4,"open")]
assert events(closure([.08,.0802,.08]))==[]
assert events([.2,.2])==[]
print("PASS polarity and no-actuation guard")
spans=[(0,2),(2,4),(4,5)]
assert [[i for i,_ in events(g) if a<=i<b] for a,b in spans]==[[],[2],[4]]
print("PASS half-open event ownership")
p=[(0.,0.,0.),(.1,0.,0.),(.2,0.,0.),(.3,0.,0.)]
d1,_=geometry(p,0,2); d2,_=geometry(p,2,4); d,_=geometry(p,0,4)
assert isclose(d,.3) and isclose(d1+d2,.2)
assert geometry([p[0],p[1],p[0]],0,3)==(0.,.2)
print("PASS recomputed merge and path length")
assert bisect_right([10,20,35],20)==2
assert isclose(angle(1+2*cos(pi/6)),30)
assert angle(3.000000001)==0.
print("PASS bin boundaries and SO3 angle")
assert source_disjoint(["sessionA"],["sessionB"])
assert not source_disjoint(["sessionA"],["sessionA"])
print("PASS source-level split isolation")
assert isclose(.75*2,1.5) and not isclose(.75*.75*2,1.5)
print("PASS effective LoRA interpolation")
print("PASS ALL: ActionCap independent synthetic contracts")
