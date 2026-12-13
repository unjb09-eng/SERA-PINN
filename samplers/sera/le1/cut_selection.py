"""Admissible balance components and displacement probes for the elliptical plate."""

import copy
import hashlib
import math
import numpy as np
import torch
import section_geometry


def exponents():
    return [
        (c, i + (c == 0), d - i + (c == 1))
        for d in range(4)
        for i in range(d + 1)
        for c in range(2)
    ]


def features(x, dx=0, dy=0, norms=None):
    out = np.zeros((len(x), 2, 20), np.float64)
    for j, (c, a, b) in enumerate(exponents()):
        if a >= dx and b >= dy:
            coef = (
                math.factorial(a)
                / math.factorial(a - dx)
                * math.factorial(b)
                / math.factorial(b - dy)
            )
            out[:, c, j] = coef * x[:, 0] ** (a - dx) * x[:, 1] ** (b - dy)
    return out if norms is None else out / norms


def probe_stress(x, nu, norms):
    a, b = (features(x, 1, 0, norms), features(x, 0, 1, norms))
    return np.stack(
        [
            (a[:, 0] + nu * b[:, 1]) / (1 - nu**2),
            (b[:, 1] + nu * a[:, 0]) / (1 - nu**2),
            (b[:, 0] + a[:, 1]) / (2 * (1 + nu)),
        ],
        axis=1,
    )


def reference_metric(p):
    x, b = (p.arrays["interior"], p.arrays["boundary"])
    v = features(x)
    norms = np.sqrt(np.mean(np.sum(v * v, axis=1), axis=0))
    nu = p.cfg["le1"]["nu"]
    n = p.n
    xx, xy, yy = [features(x, *d, norms) for d in [(2, 0), (1, 1), (0, 2)]]
    eq = np.stack(
        [
            (xx[:, 0] + nu * xy[:, 1]) / (1 - nu**2) + (yy[:, 0] + xy[:, 1]) / (2 * (1 + nu)),
            (xy[:, 0] + xx[:, 1]) / (2 * (1 + nu)) + (yy[:, 1] + nu * xy[:, 0]) / (1 - nu**2),
        ],
        axis=1,
    )
    sb = probe_stress(b, nu, norms)
    normal = p.arrays["normals"]
    tr = np.stack(
        [
            sb[: 2 * n, 0] * normal[:, 0, None] + sb[: 2 * n, 2] * normal[:, 1, None],
            sb[: 2 * n, 2] * normal[:, 0, None] + sb[: 2 * n, 1] * normal[:, 1, None],
        ],
        axis=1,
    )
    traction = np.concatenate([tr.reshape(-1, 20), sb[2 * n :, 2]])
    ub = features(b, norms=norms)
    rd = np.concatenate([ub[2 * n : 3 * n, 0], ub[3 * n :, 1]])
    h0 = np.concatenate(
        [
            eq.reshape(-1, 20) * np.sqrt(p.weights["equilibrium"] / eq[..., 0].size),
            traction * np.sqrt(p.weights["traction"] / len(traction)),
            rd * np.sqrt(p.weights["dirichlet"] / len(rd)),
        ]
    )
    return (norms, h0.T @ h0)


def allowed_channels(p, point, normal):
    """Return admissible (side, component) pairs for horizontal force, vertical force and moment."""
    q = p.cfg["le1"]
    scale = q["length_scale_mm"]
    ai, bi = np.array(q["inner_axes_mm"]) / scale
    ao, bo = np.array(q["outer_axes_mm"]) / scale
    ends = [np.array([[0.0, bi], [0.0, bo]]), np.array([[ai, 0.0], [ao, 0.0]])]
    dist = [(e - point) @ normal for e in ends]
    flags = [[bool((d > 0).any()) for d in dist], [bool((d < 0).any()) for d in dist]]
    sides = []
    for side, (has_x, has_y) in zip((1, -1), flags):
        channels = [] if has_x and has_y else [1] if has_x else [0] if has_y else [0, 1, 2]
        sides.append([(side, c) for c in channels])
    if len(sides[0]) == 3:
        return sides[0]
    if len(sides[1]) == 3:
        return sides[1]
    return sides[0] + sides[1]


def candidates(p):
    cfg, geo, rng = (p.cfg["section"], p.section_geo, p.section_rng)
    count = p.cfg["cut_selection"]["candidate_pool"]
    g, smax = (cfg["gauss_per_segment"], cfg["max_segments"])
    gx, gw = np.polynomial.legendre.leggauss(g)
    cuts, attempted = ([], 0)
    while len(cuts) < count:
        if attempted >= 100000:
            raise RuntimeError("No admissible cut dictionary within 100000 proposals")
        batch = max(2 * (count - len(cuts)), 32)
        attempted += batch
        P = section_geometry.uniform_points(p, rng, batch).astype(np.float64)
        theta = rng.random(batch) * math.pi
        N = np.c_[np.cos(theta), np.sin(theta)]
        T = np.c_[-N[:, 1], N[:, 0]]
        admissible = [(i, allowed_channels(p, P[i], N[i])) for i in range(batch)]
        admissible = [(i, ch) for i, ch in admissible if ch]
        if not admissible:
            continue
        ids = [i for i, ch in admissible]
        chords = section_geometry.chords(
            p, geo, P[ids], T[ids], cfg["chord_scan"], cfg["bisection"]
        )
        for (i, ch), segments in zip(admissible, chords):
            segments = [(lo, hi) for lo, hi in segments if hi - lo > 1e-09]
            if not segments or len(segments) > smax:
                continue
            xq = np.repeat(P[i][None], smax * g, axis=0)
            wq = np.zeros(smax * g)
            for j, (lo, hi) in enumerate(segments):
                t = (lo + hi) / 2 + (hi - lo) / 2 * gx
                xq[j * g : (j + 1) * g] = P[i] + t[:, None] * T[i]
                wq[j * g : (j + 1) * g] = (hi - lo) / 2 * gw
            cuts.append(
                dict(
                    p=P[i],
                    n=N[i],
                    xq=xq,
                    wq=wq,
                    channels=ch,
                    segments=len(segments),
                    length=sum((hi - lo for lo, hi in segments)),
                )
            )
            if len(cuts) == count:
                break
    P = np.stack([c["p"] for c in cuts])
    N = np.stack([c["n"] for c in cuts])
    dist = geo["load_x"] @ N.T - np.sum(P * N, axis=1)[None]
    span = geo["load_w"][:, None] * np.abs(geo["load_tan"] @ N.T)
    frac = np.where(
        span > 1e-300, np.clip(0.5 + dist / np.maximum(span, 1e-300), 0, 1), (dist > 0) * 1.0
    )
    full = geo["load_w"][:, None] * geo["load_t"]
    lw = full[:, None, :] * frac[:, :, None]
    fext = lw.sum(0)
    lever = geo["load_x"][:, None, :] - P[None]
    mext = np.sum(lever[..., 0] * lw[..., 1] - lever[..., 1] * lw[..., 0], axis=0)
    mtotal = np.sum(lever[..., 0] * full[:, None, 1] - lever[..., 1] * full[:, None, 0], axis=0)
    Q = np.zeros((count, 3, 3))
    offset = np.zeros((count, 3))
    for i, c in enumerate(cuts):
        c["fext"], c["mext"] = (fext[i], mext[i])
        total = np.r_[full.sum(0) / geo["p_tot"], mtotal[i] / (geo["p_tot"] * geo["diag"])]
        for row, (side, comp) in enumerate(c["channels"]):
            Q[i, row, comp] = side
            if side == -1:
                offset[i, row] = total[comp]
        c["Q"], c["offset"] = (Q[i], offset[i])
    return (cuts, count / attempted)


def from_stress(p, cuts, stress, affine=True):
    k, per = (len(cuts), len(cuts[0]["wq"]))
    a = np.asarray(stress).reshape(k, per, 3, -1)
    n = np.stack([c["n"] for c in cuts])
    w = np.stack([c["wq"] for c in cuts])
    tx = -(a[:, :, 0] * n[:, None, 0, None] + a[:, :, 2] * n[:, None, 1, None]) * w[:, :, None]
    ty = -(a[:, :, 2] * n[:, None, 0, None] + a[:, :, 1] * n[:, None, 1, None]) * w[:, :, None]
    lv = np.stack([c["xq"] - c["p"] for c in cuts])
    raw = (
        np.stack(
            [
                tx.sum(1),
                ty.sum(1),
                (lv[:, :, 0, None] * ty - lv[:, :, 1, None] * tx).sum(1) / p.section_geo["diag"],
            ],
            axis=1,
        )
        / p.section_geo["p_tot"]
    )
    if affine:
        ext = (
            np.stack([np.r_[c["fext"], c["mext"] / p.section_geo["diag"]] for c in cuts])
            / p.section_geo["p_tot"]
        )
        raw += ext[:, :, None]
    result = np.einsum("kab,kbm->kam", np.stack([c["Q"] for c in cuts]), raw)
    if affine:
        result += np.stack([c["offset"] for c in cuts])[:, :, None]
    return result


def info_indices(p, cuts):
    h = from_stress(
        p,
        cuts,
        probe_stress(
            np.concatenate([c["xq"] for c in cuts]), p.cfg["le1"]["nu"], p.selection_norms
        ),
        affine=False,
    )
    blocks = np.einsum("kam,kan->kmn", h, h) / (3 * p.cfg["section"]["cuts_per_update"])
    metric = p.selection_metric.copy()
    selected = []
    before = float(np.linalg.eigvalsh(metric)[0])
    for _ in range(p.cfg["section"]["cuts_per_update"]):
        scores = np.linalg.eigvalsh(metric[None] + blocks)[:, 0]
        scores[selected] = -np.inf
        best = int(np.argmax(scores))
        selected.append(best)
        metric += blocks[best]
    return (
        selected,
        dict(
            probe_min_eigenvalue_before=before,
            probe_min_eigenvalue_after=float(np.linalg.eigvalsh(metric)[0]),
        ),
    )


def draw(p, model=None):
    cuts, rate = candidates(p)
    k = p.cfg["section"]["cuts_per_update"]
    mode = p.cfg["cut_selection"]["mode"]
    # Advance the checkpointed selector stream without affecting the eigenvalue ranking.
    p.selection_rng.choice(len(cuts), k, replace=False)
    info = dict(selection_mode=mode, candidate_count=len(cuts), acceptance=rate)
    indices, extra = info_indices(p, cuts)
    info.update(extra)
    selected = [cuts[i] for i in indices]
    per = p.cfg["section"]["max_segments"] * p.cfg["section"]["gauss_per_segment"]
    arrays = dict(
        x=np.concatenate([c["xq"] for c in selected]),
        w=np.concatenate([c["wq"] for c in selected]),
        n=np.concatenate([np.repeat(c["n"][None], per, 0) for c in selected]),
        lever=np.concatenate([c["xq"] - c["p"] for c in selected]),
        fext=np.stack([c["fext"] for c in selected]),
        mext=np.array([c["mext"] for c in selected]),
        Q=np.stack([c["Q"] for c in selected]),
        offset=np.stack([c["offset"] for c in selected]),
    )
    arrays = {key: value.astype(np.float32) for key, value in arrays.items()}
    with torch.no_grad():
        for key, value in arrays.items():
            getattr(p, "section_" + key).copy_(torch.from_numpy(value).to(p.device))
    p.section_arrays, p.section_cuts = (arrays, selected)
    info.update(selected_indices=indices, active_channels=[len(c["channels"]) for c in selected])
    return (arrays, info)


def initialize(p, seed):
    section_geometry.initialize(p, seed)
    assert p.name == "le1" and p.cfg["section"]["cuts_per_update"] == 16
    k = p.cfg["section"]["cuts_per_update"]
    selected = p.cfg["cut_selection"]
    assert selected["mode"] == "bc_info"
    assert selected["candidate_pool"] == 64 and selected["selected"] == k
    assert selected["probe_degree"] == 3 and selected["probe_count"] == 20
    p.section_Q = torch.zeros((k, 3, 3), dtype=torch.float32, device=p.device)
    p.section_offset = torch.zeros((k, 3), dtype=torch.float32, device=p.device)
    p.selection_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([int(seed), selected["selector_seed_tag"]]))
    )
    p.selection_norms, p.selection_metric = reference_metric(p)
    draw(p)


def prepare(p, step, model=None):
    assert step == p.section_step + 1
    arrays, info = draw(p, model)
    digest = section_geometry._h(
        np.concatenate([v.ravel().astype(np.float64) for v in arrays.values()])
    )
    p.section_step = step
    p.section_chain = hashlib.sha256(
        (p.section_chain + ":" + str(step) + ":" + digest).encode()
    ).hexdigest()
    return dict(
        section_sha256=digest,
        section_chain=p.section_chain,
        **{"section_" + k: v for k, v in info.items()},
    )


def assemble_continuum(p, stress):
    r = section_geometry.assemble_continuum(p, stress)
    return torch.einsum("kab,kb->ka", p.section_Q, r) + p.section_offset


def residual(p, model):
    from physics import stress_le1

    _, stress = stress_le1(model, p.section_x, p.cfg["le1"]["nu"])
    return assemble_continuum(p, stress)


def state(p):
    s = section_geometry.state(p)
    s["selection_rng"] = copy.deepcopy(p.selection_rng.bit_generator.state)
    return s


def restore(p, saved):
    section_geometry.restore(p, saved)
    p.selection_rng.bit_generator.state = copy.deepcopy(saved["selection_rng"])
