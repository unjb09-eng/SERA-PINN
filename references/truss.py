"""Direct stiffness solution of the 72-bar truss in inches, lbf and psi.

Nastran CoFE, Version 5, 72-Bar Truss Analysis.
https://github.com/vtpasquale/NASTRAN_CoFE/blob/version5/examples/0001_72_bar_truss_analysis/seventyTwoBarTruss.bdf
"""

import json

import numpy as np
import scipy.linalg as sla


def geom(m):
    d = m["X"][m["conn"][:, 1]] - m["X"][m["conn"][:, 0]]
    L = np.linalg.norm(d, axis=1)
    return d / L[:, None], L


def solve_stiffness(m, F):
    e, L = geom(m)
    ng = len(m["gids"])
    K = np.zeros((3 * ng, 3 * ng))
    for k, (i, j) in enumerate(m["conn"]):
        kk = m["E"][k] * m["A"][k] / L[k] * np.outer(e[k], e[k])
        di = slice(3 * i, 3 * i + 3)
        dj = slice(3 * j, 3 * j + 3)
        K[di, di] += kk
        K[dj, dj] += kk
        K[di, dj] -= kk
        K[dj, di] -= kk
    fixed = m["fixed"].ravel()
    free = ~fixed
    f = F.ravel()
    u = np.zeros(3 * ng)
    c = sla.cho_factor(K[np.ix_(free, free)], lower=True)
    u[free] = sla.cho_solve(c, f[free])
    R = K @ u - f
    elong = np.einsum("ka,ka->k", e, u.reshape(-1, 3)[m["conn"][:, 1]] - u.reshape(-1, 3)[m["conn"][:, 0]])
    N = m["E"] * m["A"] / L * elong
    R[free] = 0.0
    return u.reshape(-1, 3), N, R.reshape(-1, 3)


def solve_cases(model_path):
    model = json.loads(model_path.read_text(encoding="utf-8"))
    m = dict(
        X=np.array(model["X_in"], dtype=float),
        conn=np.array(model["conn_zero_based"], dtype=int),
        gids=np.array(model["gids"]),
        eids=np.array(model["eids"]),
        A=np.array(model["A_in2"], dtype=float),
        E=np.array(model["E_psi"], dtype=float),
    )
    result = dict(m)
    m["fixed"] = np.zeros(m["X"].shape, dtype=bool)
    m["fixed"].ravel()[model["fixed_translation_dofs_zero_based"]] = True
    for sid in ("1", "2"):
        F = np.array(model["loads_lbf"][sid], dtype=float)
        u, N, R = solve_stiffness(m, F)
        result[f"u_{sid}"] = u
        result[f"N_{sid}"] = N
        result[f"R_{sid}"] = R
    return result
