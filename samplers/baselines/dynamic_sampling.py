"""Fixed Latin hypercube sampling, RAR-G, RAD and R3 for solids."""

from copy import deepcopy

import numpy as np
import torch
from scipy.stats import qmc


def map_unit(problem, unit):
    if problem.name == "beam2d":
        depth = problem.cfg["beam"]["D_m"] / problem.scale_x
        return unit * [1, depth] + [0, -depth / 2]
    cfg = problem.cfg["le1"]
    inner = np.asarray(cfg["inner_axes_mm"]) / cfg["length_scale_mm"]
    outer = np.asarray(cfg["outer_axes_mm"]) / cfg["length_scale_mm"]

    # The annular area swept up to theta is the difference of ellipse sectors.
    def sector(theta, axes):
        a, b = axes
        return a * b * np.arctan2(a * np.sin(theta), b * np.cos(theta))

    lo = np.zeros(len(unit))
    hi = np.full(len(unit), np.pi / 2)
    target = unit[:, 0] * (outer.prod() - inner.prod()) * np.pi / 2
    for _ in range(32):
        theta = (lo + hi) / 2
        before = sector(theta, outer) - sector(theta, inner) < target
        lo = np.where(before, theta, lo)
        hi = np.where(before, hi, theta)
    theta = (lo + hi) / 2
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    r2i = 1 / np.sum((direction / inner) ** 2, axis=1)
    r2o = 1 / np.sum((direction / outer) ** 2, axis=1)
    return direction * np.sqrt(r2i + unit[:, 1] * (r2o - r2i))[:, None]


def proposal(problem, count):
    rng = problem.sample_rng
    if problem.is_truss:
        member = rng.integers(len(problem.conn), size=count)
        return rng.random((count, 1, 1), dtype=np.float32), member
    if problem.name == "le1":
        from physics import le1_interior

        return le1_interior(rng, count, problem.cfg["le1"]).astype(np.float32), None
    return map_unit(problem, rng.random((count, 2))).astype(np.float32), None


def fixed_points(problem, count, seed):
    if problem.is_truss:
        members, per, _ = problem.t.shape
        design = qmc.LatinHypercube(
            d=1, seed=np.random.SeedSequence([seed, 426865]).generate_state(members)[0]
        )
        # Restart the stratified design for each member while advancing its private stream.
        return np.stack([design.random(per) for _ in range(members)])
    unit = qmc.LatinHypercube(d=2, seed=seed).random(count)
    return map_unit(problem, unit)


def initialize_sampler(problem, seed):
    if not problem.cfg["sampler"]["enabled"]:
        return
    problem.is_truss = problem.name.startswith("truss")
    problem.sample_rng = np.random.default_rng(np.random.SeedSequence([seed, 426865]))
    problem.sample_generator = torch.Generator(device=problem.device).manual_seed(
        0x53414D500000 + seed
    )
    problem.sample_step = 0
    problem.candidate_evals = 0
    problem.score = None
    problem.pool = None
    problem.rar_points = None
    problem.rar_members = None
    problem.point_total = 0
    key = {"le1": "interior", "beam2d": "interior_xy"}.get(problem.name, "interior_t")
    base = problem.t if problem.is_truss else problem.x
    problem.base_count = base.numel() if problem.is_truss else len(base)
    problem.base_cost = problem.points_per_update
    method = problem.cfg["condition"]
    if method not in {"lhs", "rar_g", "rad", "r3"}:
        raise ValueError(f"Unsupported sampling method: {method}")
    if method == "lhs":
        points = fixed_points(problem, problem.base_count, seed)
        problem.arrays[key] = points.astype(np.float32)
        with torch.no_grad():
            base.copy_(torch.as_tensor(points, dtype=base.dtype, device=base.device))
    if problem.is_truss and method in ("r3", "rad"):
        members = torch.arange(len(problem.conn), device=base.device)
        problem.sample_members = members.repeat_interleave(base.shape[1])
        problem.t = base.detach().reshape(-1, 1, 1).requires_grad_(True)
        problem.leaves[0] = problem.t


def scaler(residual):
    if residual.ndim == 2 and residual.shape[1] == 2:
        return torch.linalg.vector_norm(residual.detach(), dim=1)
    return residual.detach().abs().reshape(-1)


def remember_scores(problem, pack):
    if problem.cfg["condition"] == "r3":
        key = "member_equilibrium" if problem.is_truss else "equilibrium"
        # Stable buffer populated after eager execution or graph replay.
        problem.score = scaler(pack["residuals"][key])


def member_residual(problem, model, points, members=None, create_graph=True):
    from common import diff

    scale = (
        problem.inv_length2 if members is None else problem.inv_length2.index_select(0, members)
    )
    first = diff(model(points, members), points)
    return diff(first, points, create_graph=create_graph) * scale


def candidate_scores(problem, model, points, members):
    from physics import stress_le1, equilibrium_le1

    result = []
    for begin in range(0, len(points), 2048):
        block = slice(begin, begin + 2048)
        x = torch.tensor(points[block], device=problem.device, requires_grad=True)
        with torch.enable_grad():
            if problem.is_truss:
                ids = torch.as_tensor(members[block], device=problem.device)
                residual = member_residual(problem, model, x, ids, create_graph=False)
            else:
                cfg = problem.cfg["beam" if problem.name == "beam2d" else "le1"]
                _, stress = stress_le1(model, x, cfg["nu"])
                residual = equilibrium_le1(stress, x, create_graph=False)
        result.append(scaler(residual))
    return torch.cat(result)


def apply_points(problem, points, members):
    base = problem.t if problem.is_truss else problem.x
    with torch.no_grad():
        base.copy_(torch.as_tensor(points, device=base.device))
        if members is not None:
            problem.sample_members.copy_(torch.as_tensor(members, device=base.device))


def prepare_step(problem, step, model):
    assert step == problem.sample_step + 1
    problem.sample_step = step
    method = problem.cfg["condition"]
    settings = problem.cfg["sampler"]
    retained = added = 0
    if method == "r3" and step > 1:
        keep = (problem.score > problem.score.mean()).cpu().numpy()
        retained = int(keep.sum())
        base = problem.t if problem.is_truss else problem.x
        points, members = proposal(problem, problem.base_count - retained)
        points = np.concatenate((base.detach().cpu().numpy()[keep], points))
        if problem.is_truss:
            members = np.concatenate((problem.sample_members.cpu().numpy()[keep], members))
        apply_points(problem, points, members)
    elif method == "rad":
        points, members = proposal(problem, problem.base_count)
        scores = candidate_scores(problem, model, points, members)
        weights = scores / scores.mean() + 1
        indices = (
            torch.multinomial(
                weights, problem.base_count, replacement=True, generator=problem.sample_generator
            )
            .cpu()
            .numpy()
        )
        apply_points(problem, points[indices], None if members is None else members[indices])
        problem.candidate_evals += len(points)
    elif method == "rar_g":
        prev = step - 1
        if prev and prev % settings["interval"] == 0:
            if problem.pool is None:
                problem.pool = proposal(problem, settings["candidate_count"])
            points, members = problem.pool
            scores = candidate_scores(problem, model, points, members)
            index = int(torch.topk(scores, 1).indices.item())
            new_point = points[index : index + 1].copy()
            problem.candidate_evals += len(points)
            problem.rar_points = (
                new_point
                if problem.rar_points is None
                else np.concatenate((problem.rar_points, new_point))
            )
            if members is not None:
                membership = members[index : index + 1].copy()
                problem.rar_members = (
                    membership
                    if problem.rar_members is None
                    else np.concatenate((problem.rar_members, membership))
                )
            restore_rar_tensors(problem)
            added = 1
    active = 0 if problem.rar_points is None else len(problem.rar_points)
    problem.point_total += problem.base_cost + active
    return dict(
        step=step,
        method=method,
        pde_points=problem.base_count + active,
        retained=retained,
        added=added,
        candidate_evaluations=problem.candidate_evals,
    )


def restore_rar_tensors(problem):
    if problem.rar_points is not None:
        if hasattr(problem, "rar_tensor"):
            problem.leaves.pop()
        problem.rar_tensor = torch.tensor(
            problem.rar_points, device=problem.device, requires_grad=True
        )
        problem.leaves.append(problem.rar_tensor)
        problem.rar_ids = (
            None
            if problem.rar_members is None
            else torch.as_tensor(problem.rar_members, device=problem.device)
        )


def sampling_state(problem):
    base = problem.t if problem.is_truss else problem.x
    return dict(
        step=problem.sample_step,
        rng=deepcopy(problem.sample_rng.bit_generator.state),
        generator=problem.sample_generator.get_state().cpu(),
        points=base.detach().cpu().clone(),
        members=problem.sample_members.cpu().clone()
        if hasattr(problem, "sample_members")
        else None,
        score=None if problem.score is None else problem.score.cpu().clone(),
        pool=problem.pool,
        rar_points=problem.rar_points,
        rar_members=problem.rar_members,
        candidate_evaluations=problem.candidate_evals,
        point_total=problem.point_total,
    )


def restore_sampling(problem, saved):
    problem.sample_step = saved["step"]
    problem.sample_rng.bit_generator.state = saved["rng"]
    problem.sample_generator.set_state(saved["generator"].cpu())
    apply_points(problem, saved["points"], saved["members"])
    problem.score = None if saved["score"] is None else saved["score"].to(problem.device)
    problem.pool = saved["pool"]
    problem.rar_points, problem.rar_members = saved["rar_points"], saved["rar_members"]
    problem.candidate_evals = saved["candidate_evaluations"]
    problem.point_total = saved["point_total"]
    restore_rar_tensors(problem)
