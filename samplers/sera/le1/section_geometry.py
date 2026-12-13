"""Ellipse intersections, initial quadrature and free-body resultants."""

import copy
import hashlib
import math
import numpy as np
import torch
from mechanics_sampler import uniform_points

SEED_TAG = 52817


def enabled(problem):
    return bool(problem.cfg.get("section", {}).get("enabled", False))


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def inside(problem, x):
    """Open-domain test, the same acceptance rule as mechanics_sampler.uniform_points."""
    x = np.asarray(x, np.float64)
    p = problem.cfg["le1"]
    L = p["length_scale_mm"]
    ai, bi = p["inner_axes_mm"]
    ao, bo = p["outer_axes_mm"]
    X, Y = (x[..., 0] * L, x[..., 1] * L)
    return (
        (X > 0)
        & (Y > 0)
        & ((X / ao) ** 2 + (Y / bo) ** 2 < 1)
        & ((X / ai) ** 2 + (Y / bi) ** 2 > 1)
    )


def _ellipse_arc(axes, length, m, outward):
    a, b = axes
    edges = np.linspace(0, math.pi / 2, m + 1)
    th = (edges[:-1] + edges[1:]) / 2
    speed = np.sqrt((a * np.sin(th)) ** 2 + (b * np.cos(th)) ** 2)
    xy = np.c_[a * np.cos(th), b * np.sin(th)] / length
    normal = np.c_[np.cos(th) / a, np.sin(th) / b]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.c_[-a * np.sin(th), b * np.cos(th)] / speed[:, None]
    return (xy, speed * np.diff(edges) / length, normal * outward, tangent)


def _segment(a, b, m, endpoints=False):
    a, b = (np.asarray(a, float), np.asarray(b, float))
    s = (np.arange(m) + 0.5) / m
    if endpoints:
        s = np.r_[0.0, s, 1.0]
    tangent = np.repeat(((b - a) / np.linalg.norm(b - a))[None], len(s), 0)
    return (a + s[:, None] * (b - a), np.full(len(s), np.linalg.norm(b - a) / m), tangent)


def continuum_geometry(problem):
    """Boundary pieces from the BVP definition with dense midpoint quadrature."""
    m = problem.cfg["section"]["boundary_quadrature"]
    md = problem.cfg["section"]["dirichlet_side_points"]
    pieces = []
    p = problem.cfg["le1"]
    Ls = p["length_scale_mm"]
    ai, bi = p["inner_axes_mm"]
    ao, bo = p["outer_axes_mm"]
    x, w, n, tg = _ellipse_arc((ao, bo), Ls, m, 1)
    pieces.append(dict(name="outer", x=x, w=w, tangent=tg, traction=n.copy(), dirichlet=False))
    x, w, n, tg = _ellipse_arc((ai, bi), Ls, m, -1)
    pieces.append(
        dict(name="inner", x=x, w=w, tangent=tg, traction=np.zeros((m, 2)), dirichlet=False)
    )
    x, _, _ = _segment([0, bi / Ls], [0, bo / Ls], md, endpoints=True)
    pieces.append(dict(name="symmetry_x0", x=x, w=None, traction=None, dirichlet=True))
    x, _, _ = _segment([ai / Ls, 0], [ao / Ls, 0], md, endpoints=True)
    pieces.append(dict(name="symmetry_y0", x=x, w=None, traction=None, dirichlet=True))
    allx = np.concatenate([q["x"] for q in pieces])
    lo, hi = (allx.min(0), allx.max(0))
    loaded = [q for q in pieces if not q["dirichlet"] and np.abs(q["traction"]).max() > 0]
    load_w = np.concatenate([q["w"] for q in loaded])
    load_t = np.concatenate([q["traction"] for q in loaded])
    return dict(
        names=[q["name"] for q in pieces],
        lo=lo,
        hi=hi,
        diag=float(np.linalg.norm(hi - lo)),
        p_tot=float(np.sum(load_w * np.linalg.norm(load_t, axis=1))),
        load_x=np.concatenate([q["x"] for q in loaded]),
        load_w=load_w,
        load_t=load_t,
        load_tan=np.concatenate([q["tangent"] for q in loaded]),
        dirichlet_x=np.concatenate([q["x"] for q in pieces if q["dirichlet"]]),
    )


def chords(problem, geo, P, T, scan, iterations):
    """Inside intervals of the lines P_i + s T_i: a scan of the inside test, then bisection."""
    s = np.linspace(-geo["diag"], geo["diag"], scan)
    ins = inside(problem, P[:, None, :] + s[None, :, None] * T[:, None, :])
    if ins[:, 0].any() or ins[:, -1].any():
        raise RuntimeError("Scan range does not enclose the domain")
    rows, cols = np.nonzero(ins[:, 1:] != ins[:, :-1])
    a, b = (s[cols].copy(), s[cols + 1].copy())
    fa = ins[rows, cols]
    for _ in range(iterations):
        mid = (a + b) / 2
        same = inside(problem, P[rows] + mid[:, None] * T[rows]) == fa
        a = np.where(same, mid, a)
        b = np.where(same, b, mid)
    ends = (a + b) / 2
    out = [[] for _ in range(len(P))]
    for r, e in zip(rows, ends):
        out[r].append(e)
    return [list(zip(v[0::2], v[1::2])) for v in out]


def draw_continuum_cuts(problem, geo, rng, cfg):
    k, g, smax = (cfg["cuts_per_update"], cfg["gauss_per_segment"], cfg["max_segments"])
    gx, gw = np.polynomial.legendre.leggauss(g)
    cuts, candidates = ([], 0)
    while len(cuts) < k:
        b = 16 * k
        candidates += b
        P = uniform_points(problem, rng, b).astype(np.float64)
        th = rng.random(b) * math.pi
        N = np.c_[np.cos(th), np.sin(th)]
        T = np.c_[-N[:, 1], N[:, 0]]
        sd = geo["dirichlet_x"] @ N.T - np.sum(P * N, axis=1)[None, :]
        pos, neg = ((sd > 0).any(0), (sd < 0).any(0))
        sign = np.where(~pos, 1.0, np.where(~neg, -1.0, 0.0))
        valid = np.flatnonzero(sign != 0)
        start, pairs = (0, [])
        while start < len(valid) and len(cuts) + len(pairs) < k:
            chunk = valid[start : start + 2 * (k - len(cuts) - len(pairs)) + 2]
            start += len(chunk)
            for i, sg in zip(
                chunk, chords(problem, geo, P[chunk], T[chunk], cfg["chord_scan"], cfg["bisection"])
            ):
                sg = [(lo, hi) for lo, hi in sg if hi - lo > 1e-09]
                if sg and len(sg) <= smax:
                    pairs.append((i, sg))
        for i, sg in pairs[: k - len(cuts)]:
            p, t = (P[i], T[i])
            xq = np.repeat(p[None], smax * g, 0)
            wq = np.zeros(smax * g)
            for j, (lo, hi) in enumerate(sg):
                s = (lo + hi) / 2 + (hi - lo) / 2 * gx
                xq[j * g : (j + 1) * g] = p + s[:, None] * t
                wq[j * g : (j + 1) * g] = (hi - lo) / 2 * gw
            cuts.append(
                dict(
                    p=p,
                    n=sign[i] * N[i],
                    xq=xq,
                    wq=wq,
                    segments=len(sg),
                    length=float(sum((hi - lo for lo, hi in sg))),
                )
            )
    P = np.stack([c["p"] for c in cuts])
    N = np.stack([c["n"] for c in cuts])
    dist = geo["load_x"] @ N.T - np.sum(P * N, axis=1)[None, :]
    span = geo["load_w"][:, None] * np.abs(geo["load_tan"] @ N.T)
    frac = np.where(
        span > 1e-300, np.clip(0.5 + dist / np.maximum(span, 1e-300), 0, 1), (dist > 0) * 1.0
    )
    lw = geo["load_w"][:, None, None] * geo["load_t"][:, None, :] * frac[:, :, None]
    fext = lw.sum(0)
    lever = geo["load_x"][:, None, :] - P[None]
    mext = np.sum(lever[..., 0] * lw[..., 1] - lever[..., 1] * lw[..., 0], axis=0)
    for c, f, m in zip(cuts, fext, mext):
        c["fext"], c["mext"] = (f, float(m))
    return (cuts, k / candidates)


def initialize(problem, seed):
    cfg = problem.cfg["section"]
    assert cfg["enabled"] and cfg["cuts_per_update"] >= 1
    problem.section_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([int(seed), SEED_TAG]))
    )
    problem.section_step = 0
    problem.section_chain = "0" * 64
    k = cfg["cuts_per_update"]
    dev = problem.device
    problem.section_geo = continuum_geometry(problem)
    q = k * cfg["max_segments"] * cfg["gauss_per_segment"]
    problem.section_x = torch.zeros((q, 2), dtype=torch.float32, device=dev, requires_grad=True)
    problem.section_w = torch.zeros((q,), dtype=torch.float32, device=dev)
    problem.section_n = torch.zeros((q, 2), dtype=torch.float32, device=dev)
    problem.section_lever = torch.zeros((q, 2), dtype=torch.float32, device=dev)
    problem.section_fext = torch.zeros((k, 2), dtype=torch.float32, device=dev)
    problem.section_mext = torch.zeros((k,), dtype=torch.float32, device=dev)
    problem.section_scale = (problem.section_geo["p_tot"], problem.section_geo["diag"])
    problem.leaves.append(problem.section_x)
    # The initial quadrature draw precedes the first candidate pool.
    _draw(problem)


def _draw(problem):
    cfg = problem.cfg["section"]
    rng = problem.section_rng
    geo = problem.section_geo
    cuts, rate = draw_continuum_cuts(problem, geo, rng, cfg)
    per = cfg["max_segments"] * cfg["gauss_per_segment"]
    arrays = dict(
        x=np.concatenate([c["xq"] for c in cuts]).astype(np.float32),
        w=np.concatenate([c["wq"] for c in cuts]).astype(np.float32),
        n=np.concatenate([np.repeat(c["n"][None], per, 0) for c in cuts]).astype(np.float32),
        lever=np.concatenate([c["xq"] - c["p"] for c in cuts]).astype(np.float32),
        fext=np.stack([c["fext"] for c in cuts]).astype(np.float32),
        mext=np.array([c["mext"] for c in cuts], np.float32),
    )
    info = dict(
        segments_max=int(max((c["segments"] for c in cuts))),
        chord_length_mean=float(np.mean([c["length"] for c in cuts])),
    )
    with torch.no_grad():
        for key, value in arrays.items():
            getattr(problem, "section_" + key).copy_(torch.from_numpy(value).to(problem.device))
    problem.section_arrays = arrays
    problem.section_cuts = cuts
    info.update(
        acceptance=float(rate),
        load_fraction_mean=float(np.mean([np.linalg.norm(c["fext"]) for c in cuts]) / geo["p_tot"]),
    )
    return (arrays, info)


def assemble_continuum(problem, stress):
    """Free-body force/moment residual (K,3) from stresses at the cut quadrature points."""
    from physics import traction

    k = problem.cfg["section"]["cuts_per_update"]
    wt = problem.section_w[:, None] * -traction(stress, problem.section_n)
    force = wt.reshape(k, -1, 2).sum(1)
    lv = problem.section_lever
    moment = (lv[:, 0] * wt[:, 1] - lv[:, 1] * wt[:, 0]).reshape(k, -1).sum(1)
    p_tot, diag = problem.section_scale
    return torch.cat(
        [
            (force + problem.section_fext) / p_tot,
            ((moment + problem.section_mext) / (p_tot * diag))[:, None],
        ],
        dim=1,
    )


def state(problem):
    return dict(
        seed_tag=SEED_TAG,
        rng_state=copy.deepcopy(problem.section_rng.bit_generator.state),
        step=problem.section_step,
        chain=problem.section_chain,
        arrays={k: v.copy() for k, v in problem.section_arrays.items()},
    )


def restore(problem, saved):
    assert saved["seed_tag"] == SEED_TAG
    problem.section_rng.bit_generator.state = copy.deepcopy(saved["rng_state"])
    problem.section_step = saved["step"]
    problem.section_chain = saved["chain"]
    problem.section_arrays = {k: v.copy() for k, v in saved["arrays"].items()}
    with torch.no_grad():
        for key, value in problem.section_arrays.items():
            getattr(problem, "section_" + key).copy_(torch.from_numpy(value).to(problem.device))
