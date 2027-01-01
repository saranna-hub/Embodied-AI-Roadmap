"""Synthetic palm frame and covariance checks; no MANO assets required."""
import numpy as np


def unit(v):
    return v / np.linalg.norm(v)


def palm(q, side):
    # q: wrist, index MCP, little MCP in meters; same semantic order both sides.
    w, a, b = np.asarray(q).reshape(3, 3)
    u = a - b
    v = (a + b) / 2 - w
    if not np.isfinite(q).all() or min(np.linalg.norm(u), np.linalg.norm(v)) < .015:
        raise ValueError('invalid length')
    x = (1 if side == 'right' else -1) * unit(u)
    y0 = v - x * (x @ v)
    if np.linalg.norm(y0) / np.linalg.norm(v) < .25:
        raise ValueError('degenerate palm')
    y = unit(y0)
    return w, np.column_stack((x, y, np.cross(x, y)))


def residual(q, ref, side):
    t, R = palm(q, side)
    t0, R0 = ref
    D = R @ R0.T
    a = np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]]) / 2
    n = np.linalg.norm(a)
    ang = np.arctan2(n, (np.trace(D)-1)/2)
    if ang > .5:
        raise ValueError('outside local chart')
    return np.r_[t-t0, a * (ang/n if n > 1e-12 else 1)]


def jacobian(q, side):
    q = np.asarray(q).ravel()
    ref = palm(q, side)
    h = 1e-6
    return np.column_stack([(residual(q+d, ref, side)-residual(q-d, ref, side))/(2*h)
                            for d in h*np.eye(9)])


def main():
    q = np.array([[0., 0., .5], [.035, .07, .5], [-.035, .07, .5]])
    t, R = palm(q, 'right')
    assert np.allclose(R, np.eye(3))
    ql = q * [-1, 1, 1]
    assert np.allclose(palm(ql, 'left')[1], R)
    print('PASS semantic side and proper frame')
    A = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    tq, Rq = palm(q @ A.T + [.2, .1, .3], 'right')
    assert np.allclose(Rq, A @ R) and np.allclose(tq, A @ t + [.2,.1,.3])
    print('PASS world transform equivariance')
    try:
        palm([[0,0,0],[.04,0,0],[.02,0,0]], 'right')
    except ValueError:
        pass
    else:
        raise AssertionError('degenerate frame accepted')
    print('PASS collinear reject')
    J = jacobian(q, 'right')
    S = np.eye(9)*.001**2
    common = np.tile(np.eye(3), (3,1))
    Scommon = common @ common.T * .003**2
    P = J @ S @ J.T
    Pc = J @ Scommon @ J.T
    assert np.allclose(Pc[:3,:3], np.eye(3)*.003**2)
    assert np.max(np.abs(Pc[3:,:])) < 1e-12
    print('PASS common translation cancels only in rotation')
    rng = np.random.default_rng(42)
    noise = rng.multivariate_normal(np.zeros(9), S+Scommon, size=4000)
    E = np.array([residual(q.ravel()+d, (t,R), 'right') for d in noise])
    P += Pc
    d2 = np.einsum('ni,ij,nj->n', E, np.linalg.inv(P), E)
    cover = np.mean(d2 <= 12.591587)
    assert .92 < cover < .98
    print(f'PASS six-dimensional covariance coverage={cover:.4f}')
    qn = q.copy(); qn[1:,0] *= .3
    Pn = jacobian(qn, 'right') @ S @ jacobian(qn, 'right').T
    Pwide = J @ S @ J.T
    ratio = np.sqrt(Pn[4,4]/Pwide[4,4])
    assert ratio > 3
    print(f'PASS narrow palm rotation std ratio={ratio:.3f}')
    print('PASS ALL: EGO palm frame independent synthetic contracts')


if __name__ == '__main__':
    main()
