"""Stiffness eigenmodes and budget-constrained section selection for the truss."""

import math
import numpy as np
import section_cuts
from point_budget import constrained_information_indices


def truss_probes(problem):
    """Weak free-node displacement modes, with exact compatible axial interpolation."""
    i, j = problem.conn.T
    members, nodes = (len(i), len(problem.X))
    incidence = np.zeros((members, nodes, 3))
    incidence[np.arange(members), i] = -problem.direction
    incidence[np.arange(members), j] = problem.direction
    b = incidence.reshape(members, -1)[:, problem.free_dofs]
    scale = problem.cfg["truss72"]["force_scale_lbf"]
    k = problem.E * problem.A / problem.length * problem.scale_u / scale
    stiffness = b.T @ (k[:, None] * b)
    values, vectors = np.linalg.eigh(stiffness)
    count = problem.cfg["cut_selection"]["probe_count"]
    if values[0] <= 0 or not 0 < count <= len(values):
        raise ValueError("The supported truss stiffness must be positive definite")
    if count < len(values) and np.isclose(values[count - 1], values[count], rtol=1e-10, atol=0):
        raise ValueError("Probe cutoff splits a repeated eigenvalue")
    probes = math.sqrt(nodes) * vectors[:, :count]
    axial = k[:, None] * (b @ probes)
    equilibrium = b.T @ axial
    gram = equilibrium.T @ equilibrium * (problem.weights["joint_equilibrium"] / len(b.T))
    return (axial, gram)


def initialize(problem, seed):
    cfg = problem.cfg["cut_selection"]
    channels = 6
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
    builder = truss_probes
    problem.selection_probes, problem.selection_metric = builder(problem)


def dictionary(problem):
    cfg = dict(
        problem.cfg["section"], cuts_per_update=problem.cfg["cut_selection"]["candidate_pool"]
    )
    draw = section_cuts.draw_truss_cuts
    return draw(problem, problem.section_geo, problem.section_rng, cfg)


def truss_rows(problem, cuts, axial, affine):
    """Axial force inputs have shape (cuts, members, probe columns)."""
    signed = np.stack([c["s"] for c in cuts])[:, :, None] * axial
    force = np.einsum("kem,ed->kdm", signed, problem.direction)
    moment = np.einsum("kem,ked->kdm", signed, np.stack([c["lever"] for c in cuts]))
    if affine:
        force += np.stack([c["fext"] for c in cuts])[:, :, None]
        moment += np.stack([c["mext"] for c in cuts])[:, :, None]
    p_tot, diag = problem.section_scale
    return np.concatenate((force, moment / diag), axis=1) / p_tot


def probe_rows(problem, cuts):
    return truss_rows(problem, cuts, problem.selection_probes[None], affine=False)


def information_indices(problem, cuts):
    """Run the same greedy objective only on indices still eligible to win."""
    rows = probe_rows(problem, cuts)
    cfg = problem.cfg["cut_selection"]
    blocks = np.einsum("kcm,kcn->kmn", rows, rows) / cfg["loss_denominator"]
    gram = problem.selection_metric.copy()
    before = float(np.linalg.eigvalsh(gram)[0])
    available = np.arange(len(cuts))
    indices = []
    for _ in range(cfg["selected"]):
        scores = np.linalg.eigvalsh(gram[None] + blocks[available])[:, 0]
        position = int(np.argmax(scores))
        i = int(available[position])
        indices.append(i)
        gram += blocks[i]
        available = np.delete(available, position)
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
    budget = getattr(problem, "point_budget", None)
    if budget is not None and sum((cuts[i]["members"] for i in indices)) > budget.section_limit:
        for attempt in range(64):
            selection = constrained_information_indices(
                problem, cuts, probe_rows, budget.section_limit
            )
            if selection is not None:
                indices, extra = selection
                extra["budget_pool_regenerations"] = attempt
                break
            cuts, rate = dictionary(problem)
        else:
            raise RuntimeError("No legal 16-section set fits the current point budget")
    arrays, info = section_cuts.pack(problem, [cuts[i] for i in indices], rate)
    info.update(selection_mode=mode, candidate_count=len(cuts), selected_indices=indices, **extra)
    return (arrays, info)
