"""NAFEMS LE1. Degree-eight isoparametric plane-stress elements in mm and MPa."""

import numpy as np
from numpy.polynomial import legendre as npleg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

AI, BI, AO, BO = 2000.0, 1000.0, 3250.0, 2750.0
E, NU, PT = 210000.0, 0.3, 10.0


def ellmap(theta, t):
    th = np.asarray(theta, float)
    tt = np.asarray(t, float)
    A = AI + (AO - AI) * tt
    B = BI + (BO - BI) * tt
    c = np.cos(th)
    s = np.sin(th)

    c = np.where(np.isclose(th, np.pi / 2, rtol=0, atol=1e-15), 0.0, c)
    s = np.where(th == 0.0, 0.0, s)
    return A * c, B * s


def gll_points(p):
    if p == 1:
        return np.array([-1.0, 1.0])
    c = np.zeros(p + 1)
    c[p] = 1.0
    xi = np.sort(npleg.legroots(npleg.legder(c)))

    dc = npleg.legder(c)
    ddc = npleg.legder(dc)
    for _ in range(5):
        xi = xi - npleg.legval(xi, dc) / npleg.legval(xi, ddc)
    return np.concatenate(([-1.0], xi, [1.0]))


def lagrange_1d(nodes, x):
    """V[i,k]=l_i(x_k), dV[i,k]=l_i'(x_k)"""
    nodes = np.asarray(nodes, float)
    x = np.atleast_1d(np.asarray(x, float))
    n = len(nodes)
    V = np.ones((n, x.size))
    dV = np.zeros((n, x.size))
    for i in range(n):
        for j in range(n):
            if j != i:
                V[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
        for m in range(n):
            if m == i:
                continue
            term = np.full(x.size, 1.0 / (nodes[i] - nodes[m]))
            for j in range(n):
                if j != i and j != m:
                    term *= (x - nodes[j]) / (nodes[i] - nodes[j])
            dV[i] += term
    return V, dV


def gauss(n):
    x, w = npleg.leggauss(n)
    return x, w


def refine_breaks(b, nref):
    b = np.asarray(b, float)
    for _ in range(nref):
        mid = 0.5 * (b[:-1] + b[1:])
        nb = np.empty(2 * len(b) - 1)
        nb[0::2] = b
        nb[1::2] = mid
        b = nb
    return b


def D_plane_stress(E, nu):
    c = E / (1 - nu ** 2)
    return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


class Grid2D:
    """structured mapped Q_p grid over (theta,t) breaks"""

    def __init__(self, bth, bt, p, mapfun=ellmap):
        self.bth, self.bt, self.p = np.asarray(bth, float), np.asarray(bt, float), p
        self.ne_th, self.ne_t = len(bth) - 1, len(bt) - 1
        g = gll_points(p)
        self.g = g
        n_i = self.ne_th * p + 1
        n_j = self.ne_t * p + 1
        self.n_i, self.n_j = n_i, n_j
        th_n = np.empty(n_i)
        for e in range(self.ne_th):
            th_n[e * p:(e + 1) * p + 1] = bth[e] + (bth[e + 1] - bth[e]) * (g + 1) / 2
        t_n = np.empty(n_j)
        for e in range(self.ne_t):
            t_n[e * p:(e + 1) * p + 1] = bt[e] + (bt[e + 1] - bt[e]) * (g + 1) / 2
        th_n[0] = bth[0]
        th_n[-1] = bth[-1]
        self.th_n, self.t_n = th_n, t_n
        TH, TT = np.meshgrid(th_n, t_n, indexing="ij")
        x, y = mapfun(TH, TT)
        self.xy = np.stack([x.ravel(order="F"), y.ravel(order="F")], 1)
        self.nn = n_i * n_j
        a = np.arange(p + 1)
        A_, B_ = np.meshgrid(a, a, indexing="ij")
        la, lb = A_.ravel(order="F"), B_.ravel(order="F")
        self.la, self.lb = la, lb
        conn = []
        eij = []
        for ej in range(self.ne_t):
            for ei in range(self.ne_th):
                I = ei * p + la
                J = ej * p + lb
                conn.append(I + n_i * J)
                eij.append((ei, ej))
        self.conn = np.array(conn, dtype=np.int64)
        self.eij = np.array(eij)
        self.ne = len(conn)

    def node_ids_where(self, i=None, j=None):
        I = np.arange(self.n_i) if i is None else np.atleast_1d(i)
        J = np.arange(self.n_j) if j is None else np.atleast_1d(j)
        II, JJ = np.meshgrid(I, J, indexing="ij")
        return (II + self.n_i * JJ).ravel()


def shape2d(p, xi, eta):
    g = gll_points(p)
    V1, dV1 = lagrange_1d(g, xi)
    V2, dV2 = lagrange_1d(g, eta)
    a = np.arange(p + 1)
    A_, B_ = np.meshgrid(a, a, indexing="ij")
    la, lb = A_.ravel(order="F"), B_.ravel(order="F")
    N = V1[la] * V2[lb]
    dNx = dV1[la] * V2[lb]
    dNe = V1[la] * dV2[lb]
    return N, dNx, dNe


def assemble_2d(grid, D, nq=None, chunk=512):
    p = grid.p
    nq = p + 2 if nq is None else nq
    xg, wg = gauss(nq)
    XI, ET = np.meshgrid(xg, xg, indexing="ij")
    W = np.outer(wg, wg).ravel()
    N, dNx, dNe = shape2d(p, XI.ravel(), ET.ravel())
    nn = N.shape[0]
    ndof = 2 * grid.nn
    K = sp.csr_matrix((ndof, ndof))
    area = 0.0
    for s in range(0, grid.ne, chunk):
        conn = grid.conn[s:s + chunk]
        xe = grid.xy[conn, 0]
        ye = grid.xy[conn, 1]
        x_xi = xe @ dNx
        x_et = xe @ dNe
        y_xi = ye @ dNx
        y_et = ye @ dNe
        det = x_xi * y_et - x_et * y_xi
        if not (np.all(det < 0) or np.all(det > 0)):
            raise RuntimeError("Jacobian changes sign (inverted element)")

        Bx = (y_et[:, :, None] * dNx.T[None] - y_xi[:, :, None] * dNe.T[None]) / det[:, :, None]
        By = (-x_et[:, :, None] * dNx.T[None] + x_xi[:, :, None] * dNe.T[None]) / det[:, :, None]
        wd = np.abs(det) * W[None]
        area += wd.sum()
        BxT = np.transpose(Bx * wd[:, :, None], (0, 2, 1))
        ByT = np.transpose(By * wd[:, :, None], (0, 2, 1))
        XX = BxT @ Bx
        YY = ByT @ By
        XY = BxT @ By
        YX = ByT @ Bx
        Kxx = D[0, 0] * XX + D[2, 2] * YY
        Kyy = D[1, 1] * YY + D[2, 2] * XX
        Kxy = D[0, 1] * XY + D[2, 2] * YX
        ne = conn.shape[0]
        Ke = np.zeros((ne, 2 * nn, 2 * nn))
        Ke[:, 0::2, 0::2] = Kxx
        Ke[:, 1::2, 1::2] = Kyy
        Ke[:, 0::2, 1::2] = Kxy
        Ke[:, 1::2, 0::2] = np.transpose(Kxy, (0, 2, 1))
        dofs = np.empty((ne, 2 * nn), dtype=np.int64)
        dofs[:, 0::2] = 2 * conn
        dofs[:, 1::2] = 2 * conn + 1
        rows = np.repeat(dofs, 2 * nn, axis=1).ravel()
        cols = np.tile(dofs, (1, 2 * nn)).ravel()
        K = K + sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof))
    K.sum_duplicates()
    return K.tocsr(), area


def edge_traction_2d(grid, which, traction_fun, nq=None):
    """which: 'outer' (t=1 edge, eta=+1) or 'inner' (t=0, eta=-1).
    traction_fun(x, y, nx, ny) -> (tx, ty).  Outward normal computed from the
    isoparametric edge geometry."""
    p = grid.p
    nq = p + 2 if nq is None else nq
    xg, wg = gauss(nq)
    g = gll_points(p)
    V, dV = lagrange_1d(g, xg)
    f = np.zeros(2 * grid.nn)
    j = grid.n_j - 1 if which == "outer" else 0
    sgn = 1.0 if which == "outer" else -1.0
    for e in range(grid.ne_th):
        I = e * p + np.arange(p + 1)
        ids = I + grid.n_i * j
        xe, ye = grid.xy[ids, 0], grid.xy[ids, 1]
        x = xe @ V
        y = ye @ V
        dx = xe @ dV
        dy = ye @ dV

        nxds = sgn * dy
        nyds = -sgn * dx
        ds = np.sqrt(dx ** 2 + dy ** 2)
        tx, ty = traction_fun(x, y, nxds / ds, nyds / ds)
        f[2 * ids] += V @ (wg * tx * ds)
        f[2 * ids + 1] += V @ (wg * ty * ds)
    return f


def locate_2d(grid, th, t):
    ei = np.clip(np.searchsorted(grid.bth, th, side="right") - 1, 0, grid.ne_th - 1)
    ej = np.clip(np.searchsorted(grid.bt, t, side="right") - 1, 0, grid.ne_t - 1)
    xi0 = 2 * (th - grid.bth[ei]) / (grid.bth[ei + 1] - grid.bth[ei]) - 1
    et0 = 2 * (t - grid.bt[ej]) / (grid.bt[ej + 1] - grid.bt[ej]) - 1
    e = ei + grid.ne_th * ej
    return e, xi0, et0


def eval_2d(grid, u, D, th, t, mapfun=ellmap, newton=True):
    """evaluate u and stresses at exact physical points X(th,t)"""
    th = np.asarray(th, float).ravel()
    t = np.asarray(t, float).ravel()
    xt, yt = mapfun(th, t)
    e, xi, et = locate_2d(grid, th, t)
    p = grid.p
    g = gll_points(p)
    conn = grid.conn[e]
    xe = grid.xy[conn, 0]
    ye = grid.xy[conn, 1]
    a = grid.la
    b = grid.lb

    def shp(xi, et):
        V1, dV1 = lagrange_1d(g, xi)
        V2, dV2 = lagrange_1d(g, et)
        return (V1[a] * V2[b]).T, (dV1[a] * V2[b]).T, (V1[a] * dV2[b]).T

    if newton:
        for it in range(30):
            N, dNx, dNe = shp(xi, et)
            x = np.sum(N * xe, 1)
            y = np.sum(N * ye, 1)
            x_xi = np.sum(dNx * xe, 1)
            x_et = np.sum(dNe * xe, 1)
            y_xi = np.sum(dNx * ye, 1)
            y_et = np.sum(dNe * ye, 1)
            det = x_xi * y_et - x_et * y_xi
            rx, ry = xt - x, yt - y
            dxi = (y_et * rx - x_et * ry) / det
            det_ = (-y_xi * rx + x_xi * ry) / det
            xi = xi + dxi
            et = et + det_
            if np.max(np.abs(dxi) + np.abs(det_)) < 1e-14:
                break
    N, dNx, dNe = shp(xi, et)
    x_xi = np.sum(dNx * xe, 1)
    x_et = np.sum(dNe * xe, 1)
    y_xi = np.sum(dNx * ye, 1)
    y_et = np.sum(dNe * ye, 1)
    det = x_xi * y_et - x_et * y_xi
    Bx = (y_et[:, None] * dNx - y_xi[:, None] * dNe) / det[:, None]
    By = (-x_et[:, None] * dNx + x_xi[:, None] * dNe) / det[:, None]
    ux_e = u[2 * conn]
    uy_e = u[2 * conn + 1]
    ux = np.sum(N * ux_e, 1)
    uy = np.sum(N * uy_e, 1)
    exx = np.sum(Bx * ux_e, 1)
    eyy = np.sum(By * uy_e, 1)
    gxy = np.sum(By * ux_e, 1) + np.sum(Bx * uy_e, 1)
    eps = np.stack([exx, eyy, gxy], 1)
    sig = eps @ D.T
    return np.stack([ux, uy], 1), sig, np.stack([xi, et], 1), np.stack([xt, yt], 1)


def solve_le1():
    bth = refine_breaks(np.linspace(0, np.pi / 2, 7), 3)
    bt = refine_breaks(np.linspace(0, 1, 3), 3)
    g = Grid2D(bth, bt, 8)
    D = D_plane_stress(E, NU)
    K, _ = assemble_2d(g, D)
    f = edge_traction_2d(g, "outer", lambda x, y, nx, ny: (PT * nx, PT * ny))

    AB = g.node_ids_where(i=g.n_i - 1)
    CD = g.node_ids_where(i=0)
    fixed = np.unique(np.concatenate([2 * AB, 2 * CD + 1]))
    ndof = 2 * g.nn
    free = np.setdiff1d(np.arange(ndof), fixed)
    u = np.zeros(ndof)
    Kff = K[free][:, free].tocsc()
    lu = spla.splu(Kff, permc_spec="MMD_AT_PLUS_A")
    u[free] = lu.solve(f[free])
    return g, u, D


def samples():
    g, u, D = solve_le1()
    th, t = np.meshgrid(np.linspace(0, np.pi / 2, 201), np.linspace(0, 1, 81), indexing="ij")
    disp, stress, _, xy = eval_2d(g, u, D, th.ravel(), t.ravel())
    return np.c_[th.ravel(), t.ravel(), xy, disp, stress]
