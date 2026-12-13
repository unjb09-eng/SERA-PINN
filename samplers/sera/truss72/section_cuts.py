"""Admissible sections and normalized force and moment balance."""

import copy
import hashlib
import numpy as np
import torch

SEED_TAG = 52817


def enabled(problem):
    return bool(problem.cfg.get("section", {}).get("enabled", False))


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def truss_geometry(problem):
    lscale = problem.cfg["truss72"]["length_scale_in"]
    supports = np.unique(problem.fixed_dofs // 3)
    fbar = problem.force / problem.cfg["truss72"]["force_scale_lbf"]
    lo, hi = (problem.X.min(0), problem.X.max(0))
    member_start = problem.X[problem.conn[:, 0]]
    member_delta = problem.X[problem.conn[:, 1]] - member_start
    return dict(
        supports=supports,
        fbar=fbar,
        lscale=lscale,
        member_start=member_start,
        member_delta=member_delta,
        p_tot=float(np.linalg.norm(fbar, axis=1).sum()),
        diag=float(np.linalg.norm(hi - lo) / lscale),
    )


def draw_truss_cuts(problem, geo, rng, cfg):
    """Draw planes with all supports on one side and locate the intersected members."""
    X, conn = (problem.X, problem.conn)
    i, j = conn.T
    xi, dx = (geo["member_start"], geo["member_delta"])
    supports = geo["supports"]
    count = cfg["cuts_per_update"]
    points, normals, plus = (
        np.empty((count, 3)),
        np.empty((count, 3)),
        np.empty((count, len(X)), dtype=bool),
    )
    accepted, proposals = (0, 0)
    while accepted < count:
        proposals += 1
        e = int(rng.integers(72))
        fraction = float(rng.random())
        p = xi[e] + fraction * dx[e]
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        side = (X - p) @ n > 0
        supported = side[supports]
        if not supported.any():
            free = side
        elif supported.all():
            free = ~side
        else:
            continue
        points[accepted], normals[accepted], plus[accepted] = (p, n, free)
        accepted += 1
    cross = plus[:, i] != plus[:, j]
    tstar = np.full(cross.shape, 0.5)
    numerator = ((points[:, None, :] - xi) @ normals[:, :, None])[:, :, 0]
    denominator = (dx @ normals[:, :, None])[:, :, 0]
    np.divide(numerator, denominator, out=tstar, where=cross)
    if not ((tstar[cross] > 0) & (tstar[cross] < 1)).all():
        raise RuntimeError("Crossing parameter outside member")
    s = np.where(cross, np.where(plus[:, i], 1.0, -1.0), 0.0)
    xc = xi + tstar[:, :, None] * dx
    lever = np.zeros_like(xc)
    directions = np.broadcast_to(problem.direction, xc.shape)
    offsets = (xc - points[:, None, :]) / geo["lscale"]
    lever[cross] = np.cross(offsets[cross], directions[cross])
    cuts = []
    for k, free in enumerate(plus):
        p = points[k]
        fn = geo["fbar"][free]
        cuts.append(
            dict(
                p=p,
                n=normals[k],
                tstar=tstar[k],
                s=s[k],
                lever=lever[k],
                fext=fn.sum(0),
                mext=np.cross((X[free] - p) / geo["lscale"], fn).sum(0),
                members=int(cross[k].sum()),
            )
        )
    return (cuts, count / proposals)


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
    problem.section_geo = truss_geometry(problem)
    problem.section_t = torch.full(
        (72, k, 1), 0.5, dtype=torch.float32, device=dev, requires_grad=True
    )
    problem.section_s = torch.zeros((72, k), dtype=torch.float32, device=dev)
    problem.section_lever = torch.zeros((72, k, 3), dtype=torch.float32, device=dev)
    problem.section_fext = torch.zeros((k, 3), dtype=torch.float32, device=dev)
    problem.section_mext = torch.zeros((k, 3), dtype=torch.float32, device=dev)
    problem.section_dir = torch.tensor(problem.direction, dtype=torch.float32, device=dev)
    problem.section_scale = (problem.section_geo["p_tot"], problem.section_geo["diag"])
    problem.leaves.append(problem.section_t)
    import cut_selection

    cut_selection.initialize(problem, seed)
    cut_selection.draw(problem)


def pack(problem, cuts, rate):
    geo = problem.section_geo
    arrays = dict(
        t=np.stack([c["tstar"] for c in cuts], 1)[:, :, None].astype(np.float32),
        s=np.stack([c["s"] for c in cuts], 1).astype(np.float32),
        lever=np.stack([c["lever"] for c in cuts], 1).astype(np.float32),
        fext=np.stack([c["fext"] for c in cuts]).astype(np.float32),
        mext=np.stack([c["mext"] for c in cuts]).astype(np.float32),
    )
    info = dict(members_mean=float(np.mean([c["members"] for c in cuts])))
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


def assemble_truss(problem, n_axial):
    """Free-body force/moment residual (K,6) from member axial forces (72,K) at the cuts."""
    p_tot, diag = problem.section_scale
    sn = problem.section_s * n_axial
    force = torch.einsum("ek,ed->kd", sn, problem.section_dir)
    moment = torch.einsum("ek,ekd->kd", sn, problem.section_lever)
    return torch.cat(
        [(force + problem.section_fext) / p_tot, (moment + problem.section_mext) / (p_tot * diag)],
        dim=1,
    )


def residual(problem, model):
    from common import diff

    w = model(problem.section_t)
    return assemble_truss(problem, diff(w, problem.section_t).squeeze(-1) * problem.force_factor)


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
