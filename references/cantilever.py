"""Cantilever bending with the exact left-end displacement trace, in SI units.

Pei et al. (2025), Section 3.1, Eqs. (12)-(13), doi:10.1007/s10338-024-00577-2.
"""
import numpy as np

PARAMETERS = dict(L_m=1.2, D_m=0.3, thickness_m=1.0,
                  E_Pa=3.0e7, nu=0.3, P_N=1000.0)


def exact_numpy(xy, p=PARAMETERS):
    xy = np.asarray(xy, dtype=np.float64)
    x, y = xy[..., 0], xy[..., 1]
    L, D, t, E, nu, P = [p[k] for k in
        ['L_m', 'D_m', 'thickness_m', 'E_Pa', 'nu', 'P_N']]
    I = t * D**3 / 12
    ux = P*y/(6*E*I)*((6*L-3*x)*x + (2+nu)*(y*y-D*D/4))
    uy = -P/(6*E*I)*(3*nu*y*y*(L-x) + (4+5*nu)*D*D*x/4 + (3*L-x)*x*x)
    sxx = P*(L-x)*y/I
    syy = np.zeros_like(x)
    sxy = -P/(2*I)*(D*D/4-y*y)
    return np.stack([ux, uy], axis=-1), np.stack([sxx, syy, sxy], axis=-1)


def quadrature(nx=96, ny=32, p=PARAMETERS):
    a, wa = np.polynomial.legendre.leggauss(nx)
    b, wb = np.polynomial.legendre.leggauss(ny)
    x = (a+1)*p['L_m']/2
    y = b*p['D_m']/2
    xx, yy = np.meshgrid(x, y, indexing='ij')
    xy = np.stack([xx, yy], axis=-1).reshape(-1, 2)
    weights = (wa[:, None]*wb[None, :]*p['L_m']*p['D_m']/4).ravel()
    u, stress = exact_numpy(xy, p)
    return dict(x_m=xy, u_m=u, stress_Pa=stress, area_weight_m2=weights,
                grid_shape=np.array([nx, ny]))
