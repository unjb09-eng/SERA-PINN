"""Uniform domain draws and checkpoint state for SERA-PINN."""

import copy
import hashlib

import numpy as np
import torch
from scipy.spatial import cKDTree


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def uniform_points(problem, rng, n):
    if problem.name == "beam2d":
        p = problem.cfg["beam"]
        h = p["D_m"] / p["L_m"]
        return (rng.random((n, 2)) * [1, h] + [0, -h / 2]).astype(np.float32)
    p = problem.cfg["le1"]
    ai, bi = p["inner_axes_mm"]
    ao, bo = p["outer_axes_mm"]
    chunks = []
    size = 0
    while size < n:
        x = rng.random((max(2 * (n - size), 256), 2)) * [ao, bo]
        valid = ((x[:, 0] / ao) ** 2 + (x[:, 1] / bo) ** 2 < 1) & (
            (x[:, 0] / ai) ** 2 + (x[:, 1] / bi) ** 2 > 1
        )
        keep = x[valid]
        chunks.append(keep)
        size += len(keep)
    return (np.concatenate(chunks)[:n] / p["length_scale_mm"]).astype(np.float32)


def fixed_hash(problem):
    tensor = problem.ends if problem.name.startswith("truss") else problem.b
    return array_hash(tensor.detach().cpu().numpy())


def state(problem):
    if not hasattr(problem, "sampling_rng"):
        return None
    leaf = problem.t if problem.name.startswith("truss") else problem.x
    return dict(
        schema=2,
        condition=problem.cfg["sampler"]["condition"],
        seed=problem.sampling_seed,
        rng_state=copy.deepcopy(problem.sampling_rng.bit_generator.state),
        probe_rng_state=copy.deepcopy(problem.sampling_probe_rng.bit_generator.state),
        step=problem.sampling_step,
        draw_count=problem.sampling_draw_count,
        hash_chain=problem.sampling_chain,
        points=leaf.detach().cpu().clone(),
        points_sha256=problem.sampling_point_hash,
        importance=problem.importance.detach().cpu().clone(),
        member_indices=None
        if problem.member_indices is None
        else problem.member_indices.detach().cpu().clone(),
        fixed_points_sha256=problem.sampling_fixed_hash,
        cache=copy.deepcopy(problem.sampling_cache),
        refreshes=problem.sampling_refreshes,
    )


def restore(problem, saved):
    if saved is None:
        assert not hasattr(problem, "sampling_rng")
        return
    assert saved["schema"] == 2 and saved["seed"] == problem.sampling_seed
    assert (
        saved["condition"] == problem.cfg["sampler"]["condition"]
        and saved["step"] == saved["draw_count"]
    )
    assert saved["fixed_points_sha256"] == fixed_hash(problem)
    assert saved["points_sha256"] == array_hash(saved["points"].detach().cpu().numpy())
    leaf = problem.t if problem.name.startswith("truss") else problem.x
    with torch.no_grad():
        leaf.copy_(saved["points"].to(problem.device))
        problem.importance.copy_(saved["importance"].to(problem.device))
        if problem.member_indices is not None:
            problem.member_indices.copy_(saved["member_indices"].to(problem.device))
    points = saved["points"].detach().cpu().numpy().copy()
    problem.arrays[
        "interior_t"
        if problem.name.startswith("truss")
        else ("interior_xy" if problem.name == "beam2d" else "interior")
    ] = points
    problem.sampling_rng.bit_generator.state = copy.deepcopy(saved["rng_state"])
    problem.sampling_probe_rng.bit_generator.state = copy.deepcopy(saved["probe_rng_state"])
    problem.sampling_step = saved["step"]
    problem.sampling_draw_count = saved["draw_count"]
    problem.sampling_chain = saved["hash_chain"]
    problem.sampling_point_hash = saved["points_sha256"]
    problem.sampling_cache = copy.deepcopy(saved["cache"])
    problem.sampling_refreshes = saved["refreshes"]
    if "probes" in problem.sampling_cache:
        problem.sampling_tree = cKDTree(problem.sampling_cache["probes"])
