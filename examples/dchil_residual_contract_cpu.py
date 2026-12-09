"""Independent synthetic contracts for DC-HIL + VRA; no trained model."""
import math
from statistics import mean

def clip(x, lo, hi):
    return max(lo, min(hi, x))

def project(human, base, mask, beta):
    assert len(human) == len(base) == len(mask)
    return [m * clip(h-b, -beta, beta) for h,b,m in zip(human,base,mask)]

def substitute(human, own, mask):
    return [h if m else a for h,a,m in zip(human,own,mask)]

def td_target(reward, terminal, q, steps, gamma=.99):
    return reward + (not terminal)*gamma**steps*q

def corrected_td(td, rejected_q, human_q, weight, coeff=1., cap=.25):
    return td-clip(coeff*weight*max(0., rejected_q-human_q),0.,cap)

def authority_grad(demand, beta, q):
    assert demand and beta>0 and 0<q<1
    return beta*(q-mean(x>beta for x in demand))

def target_entropy(beta, dim=32):
    return -dim/2+dim*math.log(beta)

def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-10), (a,b)

base = [.3-.1, .1, -.2]
human = [.7,-.9,.2]
mask = [1,0,1]
out = project(human,base,mask,.2)
assert out == [.2,0.,.2]
assert project(human,[.8,.1,-.2],mask,.2)[0] < 0
print("PASS historical base and feasible masked residual")
assert substitute(human,[.3,.6,-.1],mask) == [.7,.6,.2]
print("PASS counterfactual preserves non-authored coordinates")
close(td_target(0,False,1,8),.99**8)
close(td_target(1,True,1,8),1)
print("PASS physical-step discount and terminal")
close(corrected_td(.8,.9,.5,.8),.55)
close(corrected_td(.8,.5,.9,.8),.8)
print("PASS one-sided capped critic correction")
demand = [i/1000 for i in range(1,1001)]
assert authority_grad(demand,.2,.1)<0
assert authority_grad(demand,.95,.1)>0
close(authority_grad(demand,.9,.1),0)
log_beta=math.log(.2)
for _ in range(2000):
    b=math.exp(log_beta)
    log_beta-=.2*authority_grad(demand,b,.1)
assert abs(math.exp(log_beta)-.9)<.002
print("PASS live-demand quantile and log-space direction")
close(target_entropy(.6)-target_entropy(.2),32*math.log(3))
print("PASS active-dimension entropy scale")
close(mean([mean([1.]*100),mean([3.])]),2)
assert mean([1.]*100+[3.])<1.1
print("PASS group averaging resists source imbalance")
print("PASS ALL: DC-HIL independent synthetic contracts")
