"""Cantilever displacement probes and greedy section selection."""

import math
import numpy as np
import section_cuts

BEAM_POWERS = tuple(
    (
        (component, i + 1, degree - i)
        for degree in range(4)
        for i in range(degree + 1)
        for component in range(2)
    )
)


def beam_features(x, dx=0, dy=0, norm=1.0):
    result = np.zeros((len(x), 2, len(BEAM_POWERS)))
    for column, (component, a, b) in enumerate(BEAM_POWERS):
        if a >= dx and b >= dy:
            scale = math.perm(a, dx) * math.perm(b, dy)
            result[:, component, column] = scale * x[:, 0] ** (a - dx) * x[:, 1] ** (b - dy)
    return result / norm


def beam_probe_stress(x, nu, norm):
    dx = beam_features(x, 1, 0, norm)
    dy = beam_features(x, 0, 1, norm)
    return np.stack(
        (
            (dx[:, 0] + nu * dy[:, 1]) / (1 - nu**2),
            (dy[:, 1] + nu * dx[:, 0]) / (1 - nu**2),
            (dy[:, 0] + dx[:, 1]) / (2 * (1 + nu)),
        ),
        axis=1,
    )


def beam_probes(problem):
    x = problem.arrays["interior_xy"]
    boundary = problem.arrays["boundary_xy"]
    normal = problem.arrays["boundary_normals"][: 3 * problem.n]
    nu = problem.cfg["beam"]["nu"]
    fn = beam_features(x)
    norm = np.sqrt(np.mean(np.sum(fn**2, axis=1), axis=0))
    xx = beam_features(x, 2, 0, norm)
    xy = beam_features(x, 1, 1, norm)
    yy = beam_features(x, 0, 2, norm)
    equilibrium = np.stack(
        (
            (xx[:, 0] + nu * xy[:, 1]) / (1 - nu**2) + (yy[:, 0] + xy[:, 1]) / (2 * (1 + nu)),
            (yy[:, 1] + nu * xy[:, 0]) / (1 - nu**2) + (xx[:, 1] + xy[:, 0]) / (2 * (1 + nu)),
        ),
        axis=1,
    ).reshape(-1, len(norm))
    stress = beam_probe_stress(boundary[: len(normal)], nu, norm)
    nx, ny = (normal[:, 0, None], normal[:, 1, None])
    traction = np.stack(
        (stress[:, 0] * nx + stress[:, 2] * ny, stress[:, 2] * nx + stress[:, 1] * ny), axis=1
    ).reshape(-1, len(norm))
    bc = beam_features(boundary[len(normal) :], norm=norm).reshape(-1, len(norm))
    gram = sum(
        (
            rows.T @ rows * (problem.weights[name] / len(rows))
            for name, rows in (
                ("equilibrium", equilibrium),
                ("traction", traction),
                ("dirichlet", bc),
            )
        )
    )
    return (norm, gram)


def initialize(problem, seed):
    cfg = problem.cfg["cut_selection"]
    channels = 3
    if (
        cfg["selected"] != problem.cfg["section"]["cuts_per_update"]
        or cfg["loss_denominator"] != channels * cfg["selected"]
        or cfg["candidate_pool"] < cfg["selected"]
    ):
        raise ValueError("The configured selector must match the section loss shape")
    problem.selection_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([int(seed), cfg["selector_seed_tag"]]))
    )
    assert cfg["mode"] == "bc_info"
    builder = beam_probes
    problem.selection_probes, problem.selection_metric = builder(problem)


def dictionary(problem):
    cfg = dict(
        problem.cfg["section"], cuts_per_update=problem.cfg["cut_selection"]["candidate_pool"]
    )
    draw = section_cuts.draw_continuum_cuts
    return draw(problem, problem.section_geo, problem.section_rng, cfg)


def beam_rows(problem, cuts, stress, affine):
    """Force and moment rows using the training loss sign and normalization."""
    stress = np.asarray(stress).reshape(len(cuts), len(cuts[0]["wq"]), 3, -1)
    n = np.stack([c["n"] for c in cuts])
    w = np.stack([c["wq"] for c in cuts])[:, :, None]
    nx, ny = (n[:, 0, None, None], n[:, 1, None, None])
    fx = -w * (nx * stress[:, :, 0] + ny * stress[:, :, 2])
    fy = -w * (nx * stress[:, :, 2] + ny * stress[:, :, 1])
    lever = np.stack([c["xq"] - c["p"] for c in cuts])
    m = (lever[:, :, 0, None] * fy - lever[:, :, 1, None] * fx).sum(axis=1)
    force = np.stack((fx.sum(axis=1), fy.sum(axis=1)), axis=1)
    if affine:
        force += np.stack([c["fext"] for c in cuts])[:, :, None]
        m += np.array([c["mext"] for c in cuts])[:, None]
    p_tot, diag = problem.section_scale
    return np.concatenate((force, m[:, None] / diag), axis=1) / p_tot


def probe_rows(problem, cuts):
    x = np.concatenate([c["xq"] for c in cuts])
    stress = beam_probe_stress(x, problem.cfg["beam"]["nu"], problem.selection_probes)
    return beam_rows(problem, cuts, stress, affine=False)


def information_indices(problem, cuts):
    rows = probe_rows(problem, cuts)
    cfg = problem.cfg["cut_selection"]
    blocks = np.einsum("kcm,kcn->kmn", rows, rows) / cfg["loss_denominator"]
    gram = problem.selection_metric.copy()
    indices = []
    before = float(np.linalg.eigvalsh(gram)[0])
    for _ in range(cfg["selected"]):
        scores = np.linalg.eigvalsh(gram[None] + blocks)[:, 0]
        scores[indices] = -np.inf
        i = int(np.argmax(scores))
        indices.append(i)
        gram += blocks[i]
    return (
        indices,
        dict(
            probe_min_eigenvalue_before=before,
            probe_min_eigenvalue_after=float(np.linalg.eigvalsh(gram)[0]),
        ),
    )


def draw(problem, model=None):
    cuts, rate = dictionary(problem)
    cfg = problem.cfg["cut_selection"]
    # Advance the checkpointed selector stream without affecting the eigenvalue ranking.
    problem.selection_rng.choice(len(cuts), cfg["selected"], replace=False)
    mode = cfg["mode"]
    indices, extra = information_indices(problem, cuts)
    arrays, info = section_cuts.pack(problem, [cuts[i] for i in indices], rate)
    info.update(selection_mode=mode, candidate_count=len(cuts), selected_indices=indices, **extra)
    return (arrays, info)
