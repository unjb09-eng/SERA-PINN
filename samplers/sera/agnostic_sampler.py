"""Sample interior points by stress variation and equilibrium residual.

Each draw has probability q_i = 0.3/J + 0.4 D(d)_i + 0.3 D(r)_i, where D
normalizes a score vector or falls back to the uniform distribution. Each
draw contributes a weight 1/(J q_i) to the interior loss. For a continuum,
a candidate inherits the scores of its nearest probe. For a truss, the
candidates are members and each selected member receives uniform samples.
"""

import hashlib

import numpy as np
import torch
from scipy.spatial import cKDTree

from mechanics_sampler import array_hash, fixed_hash, uniform_points


def distribution(v, n):
    v = np.asarray(v, np.float64)
    if not np.isfinite(v).all() or (v < 0).any():
        raise FloatingPointError("Invalid density score")
    total = v.sum()
    return v / total if total > 1e-12 else np.full(n, 1.0 / n)


def probability(d, r, mixture):
    n = len(d)
    q = mixture[0] / n + mixture[1] * distribution(d, n) + mixture[2] * distribution(r, n)
    q /= q.sum()
    if not np.isfinite(q).all() or (q <= 0).any():
        raise FloatingPointError("Invalid probability")
    return q


def initialize(problem, seed):
    cfg = problem.cfg["sampler"]
    assert cfg.get("enabled", True) and cfg["condition"] == "section"
    is_truss = problem.name.startswith("truss")
    problem.sampling_rng = np.random.Generator(np.random.PCG64(seed))
    problem.sampling_seed = int(seed)
    problem.sampling_step = 0
    problem.sampling_draw_count = 0
    problem.sampling_chain = "0" * 64
    problem.sampling_fixed_hash = fixed_hash(problem)
    problem.sampling_refreshes = 0
    problem.sampling_probe_rng = np.random.default_rng(np.random.SeedSequence([seed, 91739]))
    leaf = problem.t if is_truss else problem.x
    shape = (len(leaf), 1, 1) if is_truss else (len(leaf), 1)
    problem.importance = torch.ones(shape, dtype=torch.float32, device=problem.device)
    problem.member_indices = (
        torch.arange(72, dtype=torch.long, device=problem.device) if is_truss else None
    )
    if is_truss:
        z = np.zeros(72)
        problem.sampling_cache = dict(d=z.copy(), r=z.copy(), q=probability(z, z, cfg["mixture"]))
    else:
        probes = uniform_points(problem, problem.sampling_probe_rng, cfg["probe_points"])
        problem.sampling_cache = dict(
            probes=probes, d=np.zeros(len(probes)), r=np.zeros(len(probes))
        )
        problem.sampling_tree = cKDTree(probes)
    problem.sampling_point_hash = array_hash(leaf.detach().cpu().numpy())


def _continuum_scores(problem, model):
    from common import diff
    from physics import stress_le1

    nu = problem.cfg["beam" if problem.name == "beam2d" else "le1"]["nu"]
    x = torch.tensor(problem.sampling_cache["probes"], device=problem.device, requires_grad=True)
    _, sigma = stress_le1(model, x, nu)
    gxx = diff(sigma[:, 0:1], x, create_graph=False)
    gyy = diff(sigma[:, 1:2], x, create_graph=False)
    gxy = diff(sigma[:, 2:3], x, create_graph=False)
    residual = torch.cat([gxx[:, 0:1] + gxy[:, 1:2], gxy[:, 0:1] + gyy[:, 1:2]], dim=1)
    gradient = torch.sqrt((gxx**2 + gyy**2 + 2 * gxy**2).sum(dim=1))
    r = np.mean(residual.detach().cpu().numpy().astype(np.float64) ** 2, axis=1)
    d = gradient.detach().cpu().numpy().astype(np.float64)
    return d, r


def _truss_scores(problem, model):
    from common import diff

    count = problem.cfg["sampler"]["truss_probe_points"]
    t = np.broadcast_to(
        np.linspace(0.05, 0.95, count, dtype=np.float32)[None, :, None], (72, count, 1)
    ).copy()
    x = torch.tensor(t, device=problem.device, requires_grad=True)
    w = model(x)
    dw = diff(w, x)
    residual = diff(dw, x) * problem.inv_length2
    p = problem.cfg["truss72"]
    axial = (dw.squeeze(-1) * problem.force_factor).detach().cpu().numpy()
    stress = axial * (p["area_scale_in2"] / problem.A[:, None])
    length_bar = problem.length / p["length_scale_in"]
    d = np.mean(
        np.abs(np.diff(stress, axis=1)) / np.diff(t[0, :, 0])[None, :] / length_bar[:, None], axis=1
    ).astype(np.float64)
    r = np.mean(residual.detach().cpu().numpy().astype(np.float64).reshape(72, -1) ** 2, axis=1)
    return d, r


def refresh(problem, model):
    c = problem.sampling_cache
    if problem.name.startswith("truss"):
        c["d"], c["r"] = _truss_scores(problem, model)
        c["q"] = probability(c["d"], c["r"], problem.cfg["sampler"]["mixture"])
    else:
        c["d"], c["r"] = _continuum_scores(problem, model)
    if not all(np.isfinite(c[k]).all() for k in ["d", "r"]):
        raise FloatingPointError("Diagnostic nonfinite")
    problem.sampling_refreshes += 1


def prepare(problem, step, model=None):
    cfg = problem.cfg["sampler"]
    assert step == problem.sampling_step + 1
    is_truss = problem.name.startswith("truss")
    leaf = problem.t if is_truss else problem.x
    if step > cfg["warmup_steps"] and (step - cfg["warmup_steps"] - 1) % cfg["refresh_every"] == 0:
        if model is None:
            raise ValueError("Refresh needs the pre-update model")
        refresh(problem, model)
    rng = problem.sampling_rng
    if is_truss:
        q = problem.sampling_cache["q"]
        selected = rng.choice(72, size=72, replace=True, p=q)
        points = rng.random(tuple(leaf.shape), dtype=np.float32)
        weight = (1 / (72 * q[selected])).astype(np.float32)[:, None, None]
        with torch.no_grad():
            problem.member_indices.copy_(torch.from_numpy(selected).to(problem.device))
        problem.arrays["interior_t"] = points
    else:
        n = len(leaf)
        cache = problem.sampling_cache
        candidates = uniform_points(problem, rng, n * cfg["candidate_multiplier"])
        _, nearest = problem.sampling_tree.query(candidates, k=1, workers=1)
        q = probability(cache["d"][nearest], cache["r"][nearest], cfg["mixture"])
        selected = rng.choice(len(candidates), size=n, replace=True, p=q)
        points = candidates[selected]
        weight = (1 / (len(candidates) * q[selected])).astype(np.float32)[:, None]
        problem.arrays["interior_xy" if problem.name == "beam2d" else "interior"] = points
    with torch.no_grad():
        leaf.copy_(torch.from_numpy(points).to(problem.device))
        problem.importance.copy_(torch.from_numpy(weight).to(problem.device))
    problem.sampling_step = step
    problem.sampling_draw_count += 1
    problem.sampling_point_hash = array_hash(points)
    problem.sampling_chain = hashlib.sha256(
        (
            problem.sampling_chain
            + ":"
            + str(step)
            + ":"
            + problem.sampling_point_hash
            + ":"
            + array_hash(weight)
        ).encode()
    ).hexdigest()
    return dict(
        step=step,
        draw_count=problem.sampling_draw_count,
        points_sha256=problem.sampling_point_hash,
        fixed_points_sha256=problem.sampling_fixed_hash,
        hash_chain=problem.sampling_chain,
        importance_sha256=array_hash(weight),
        probability_min=float(q.min()),
        probability_max=float(q.max()),
        importance_min=float(weight.min()),
        importance_max=float(weight.max()),
        refreshes=problem.sampling_refreshes,
        distinct_members=int(len(np.unique(selected))) if is_truss else None,
        candidate_population=len(q),
        points=int(np.prod(points.shape[:-1])),
    )
