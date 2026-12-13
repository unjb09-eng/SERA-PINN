"""Admissible sections and normalized force and moment balance."""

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
    p = problem.cfg["beam"]
    h = p["D_m"] / p["L_m"]
    return (x[..., 0] > 0) & (x[..., 0] < 1) & (np.abs(x[..., 1]) < h / 2)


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
    p = problem.cfg["beam"]
    L, D, t, P = [p[k] for k in ["L_m", "D_m", "thickness_m", "P_N"]]
    h = D / L
    I = t * D**3 / 12
    x, w, tg = _segment([1, -h / 2], [1, h / 2], m)
    ty = -P / (2 * I) * (D * D / 4 - (x[:, 1] * L) ** 2) / p["stress_scale_Pa"]
    pieces.append(
        dict(name="right", x=x, w=w, tangent=tg, traction=np.c_[np.zeros(m), ty], dirichlet=False)
    )
    for name, y in [("top", h / 2), ("bottom", -h / 2)]:
        x, w, tg = _segment([0, y], [1, y], m)
        pieces.append(
            dict(name=name, x=x, w=w, tangent=tg, traction=np.zeros((m, 2)), dirichlet=False)
        )
    x, _, _ = _segment([0, -h / 2], [0, h / 2], md, endpoints=True)
    pieces.append(dict(name="left", x=x, w=None, traction=None, dirichlet=True))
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


def beam_load(geo, points, normals):
    """Integrate shear traction over the part of the loaded edge on the free body."""
    y = geo["load_x"][:, 1]
    w = geo["load_w"][0]
    if "beam_load_prefix" not in geo:
        fy_cells = geo["load_w"] * geo["load_t"][:, 1]
        geo["beam_load_prefix"] = (fy_cells, np.r_[0.0, np.cumsum(fy_cells)])
    fy_cells, prefix = geo["beam_load_prefix"]
    rhs = np.sum(points * normals, axis=1)
    nx, ny = normals.T
    horizontal = np.abs(ny) * w <= 1e-300
    ordinate = np.zeros(len(points))
    np.divide(rhs - nx, ny, out=ordinate, where=~horizontal)
    cell = np.floor(np.clip((ordinate - y[0]) / w + 0.5, -1, len(y))).astype(int)
    index = np.clip(cell, 0, len(y) - 1)
    numerator = nx + y[index] * ny - rhs
    denom = np.maximum(w * np.abs(ny), 1e-300)
    frac = np.clip(0.5 + numerator / denom, 0.0, 1.0)
    partial = fy_cells[index] * frac
    fy = np.where(ny > 0, prefix[-1] - prefix[index + 1] + partial, prefix[index] + partial)
    below, above = (cell < 0, cell >= len(y))
    fy = np.where(below, np.where(ny > 0, prefix[-1], 0.0), fy)
    fy = np.where(above, np.where(ny > 0, 0.0, prefix[-1]), fy)
    fy = np.where(horizontal, np.where(nx - rhs > 0, prefix[-1], 0.0), fy)
    return (np.column_stack((np.zeros(len(fy)), fy)), (1 - points[:, 0]) * fy)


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
    fext, mext = beam_load(geo, P, N)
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
    import cut_selection

    cut_selection.initialize(problem, seed)
    cut_selection.draw(problem)


def pack(problem, cuts, rate):
    cfg = problem.cfg["section"]
    geo = problem.section_geo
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


def prepare(problem, step, model=None):
    assert step == problem.section_step + 1
    import cut_selection

    arrays, info = cut_selection.draw(problem, model)
    digest = _h(np.concatenate([np.ravel(v).astype(np.float64) for v in arrays.values()]))
    problem.section_step = step
    problem.section_chain = hashlib.sha256(
        (problem.section_chain + ":" + str(step) + ":" + digest).encode()
    ).hexdigest()
    return dict(
        section_sha256=digest,
        section_chain=problem.section_chain,
        **{"section_" + k: v for k, v in info.items()},
    )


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


def residual(problem, model):
    from physics import stress_le1

    nu = problem.cfg["beam"]["nu"]
    _, stress = stress_le1(model, problem.section_x, nu)
    return assemble_continuum(problem, stress)


def state(problem):
    saved = dict(
        seed_tag=SEED_TAG,
        rng_state=copy.deepcopy(problem.section_rng.bit_generator.state),
        step=problem.section_step,
        chain=problem.section_chain,
        arrays={k: v.copy() for k, v in problem.section_arrays.items()},
    )
    saved["selection_rng"] = copy.deepcopy(problem.selection_rng.bit_generator.state)
    return saved


def restore(problem, saved):
    assert saved["seed_tag"] == SEED_TAG
    problem.section_rng.bit_generator.state = copy.deepcopy(saved["rng_state"])
    problem.section_step = saved["step"]
    problem.section_chain = saved["chain"]
    problem.selection_rng.bit_generator.state = copy.deepcopy(saved["selection_rng"])
    problem.section_arrays = {k: v.copy() for k, v in saved["arrays"].items()}
    with torch.no_grad():
        for key, value in problem.section_arrays.items():
            getattr(problem, "section_" + key).copy_(torch.from_numpy(value).to(problem.device))
