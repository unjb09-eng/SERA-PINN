"""Allocate a fixed number of model inputs across the terms of each update."""

import numpy as np
import torch


class PointBudget:
    def __init__(self, problem, model, restored=None):
        self.problem = problem
        self.truss = problem.name.startswith("truss")
        self.capacity = problem.t.shape[0] * problem.t.shape[1] if self.truss else len(problem.x)
        self.boundary = problem.ends.numel() if self.truss else len(problem.b)
        self.total = self.capacity + self.boundary
        expected = problem.cfg["point_budget"]["model_inputs_per_update"]
        if self.total != expected:
            raise ValueError(f"Configured point budget {expected} differs from {self.total}")
        self.committed = dict(
            updates=0,
            pde=0,
            boundary=0,
            section=0,
            probe=0,
            model_inputs=0,
            probe_updates=0,
            constrained_updates=0,
        )
        if restored is not None:
            self.committed.update(restored)
        self.active = False
        self.model_inputs = 0
        self.handle = model.register_forward_pre_hook(self.count_inputs)
        problem.point_budget = self

    def count_inputs(self, _model, args):
        if self.active:
            coordinates = args[0]
            self.model_inputs += coordinates.numel() // coordinates.shape[-1]

    def begin(self, step):
        if self.active or step != self.committed["updates"] + 1:
            raise RuntimeError("Incorrect point-budget update sequence")
        self.active = True
        self.model_inputs = 0
        self.step = step
        sampler = self.problem.cfg["sampler"]
        due = (
            step > sampler["warmup_steps"]
            and (step - sampler["warmup_steps"] - 1) % sampler["refresh_every"] == 0
        )
        self.probe = (
            (
                self.problem.t.shape[0] * sampler["truss_probe_points"]
                if self.truss
                else sampler["probe_points"]
            )
            if due
            else 0
        )
        self.minimum_pde = self.problem.t.shape[0] if self.truss else 1
        self.section_limit = self.capacity - self.probe - self.minimum_pde
        if self.section_limit < 1:
            raise ValueError("Probe budget leaves no section evaluations")

    def allocate(self, sample_record):
        if self.model_inputs != self.probe:
            raise RuntimeError(
                f"Step {self.step}: expected {self.probe} probe model inputs, "
                f"observed {self.model_inputs}"
            )
        mask = self.problem.section_arrays["s" if self.truss else "w"]
        active = np.flatnonzero(mask.reshape(-1))
        self.section = len(active)
        self.pde = self.capacity - self.probe - self.section
        if not 0 < self.section <= self.section_limit or self.pde < self.minimum_pde:
            raise RuntimeError(f"Step {self.step}: infeasible section/PDE allocation")
        self.section_indices = torch.as_tensor(active, device=self.problem.device)
        self.constrained = bool(sample_record.get("section_budget_constrained", False))
        return {
            "pde": self.pde,
            "boundary": self.boundary,
            "section": self.section,
            "probe": self.probe,
            "target_model_inputs": self.total,
        }

    def finish(self):
        if self.model_inputs != self.total:
            raise RuntimeError(
                f"Step {self.step}: evaluated {self.model_inputs} model inputs, "
                f"expected {self.total}"
            )
        self.active = False
        self.committed["updates"] += 1
        for name in ("pde", "boundary", "section", "probe", "model_inputs"):
            self.committed[name] += getattr(self, name)
        self.committed["probe_updates"] += int(self.probe > 0)
        self.committed["constrained_updates"] += int(self.constrained)
        return self.model_inputs


def continuum_batch(problem):
    count = problem.point_budget.pde
    return problem.x[:count], problem.importance[:count]


def truss_equilibrium(problem, model):
    """Preserve the 72 independent member draws and equal weight per draw."""
    from common import diff

    slots = problem.t.shape[0]
    count = problem.point_budget.pde
    width, remainder = divmod(count, slots)
    residuals, weights = [], []
    for draw_slice, width_i in (
        (slice(0, remainder), width + 1),
        (slice(remainder, slots), width),
    ):
        ids = problem.member_indices[draw_slice]
        if not ids.numel():
            continue
        t = problem.t[draw_slice, :width_i]
        w = model(t, ids)
        scale = problem.inv_length2.index_select(0, ids)
        residuals.append((diff(diff(w, t), t) * scale).reshape(-1, 1))
        weight = problem.importance[draw_slice].expand(-1, width_i, -1)
        weights.append((weight * (count / (slots * width_i))).reshape(-1, 1))
    return torch.cat(residuals), torch.cat(weights)


def section_residual(problem, model):
    """Evaluate only the active quadrature nodes before assembling section residuals."""
    from common import diff
    from physics import stress_le1

    indices = problem.point_budget.section_indices
    if problem.name.startswith("truss"):
        from section_cuts import assemble_truss

        slots = problem.section_t.shape[1]
        member_ids = indices // slots
        t = problem.section_t.reshape(-1, 1, 1).index_select(0, indices)
        axial = diff(model(t, member_ids), t).reshape(-1)
        axial = axial * problem.force_factor.index_select(0, member_ids).reshape(-1)
        full = axial.new_zeros(problem.section_s.numel()).index_copy(0, indices, axial)
        return assemble_truss(problem, full.reshape_as(problem.section_s))

    if problem.name == "le1":
        from cut_selection import assemble_continuum
    else:
        from section_cuts import assemble_continuum
    material = problem.cfg["le1" if problem.name == "le1" else "beam"]
    x = problem.section_x.index_select(0, indices)
    _, stress = stress_le1(model, x, material["nu"])
    full = stress.new_zeros((len(problem.section_x), stress.shape[-1]))
    return assemble_continuum(problem, full.index_copy(0, indices, stress))


def constrained_information_indices(problem, cuts, rows_for_cuts, limit):
    """Select each cut while reserving enough inputs for the remaining cuts."""
    n = problem.cfg["cut_selection"]["selected"]
    costs = np.array([cut["members"] for cut in cuts], dtype=int)
    if np.sort(costs)[:n].sum() > limit:
        return None
    rows = rows_for_cuts(problem, cuts)
    denominator = problem.cfg["cut_selection"]["loss_denominator"]
    increments = np.einsum("kcm,kcn->kmn", rows, rows) / denominator
    gram = problem.selection_metric.copy()
    before = float(np.linalg.eigvalsh(gram)[0])
    selected = []
    remaining = np.arange(len(cuts))
    available_budget = limit
    for k in range(n - 1, -1, -1):
        ordered_costs = np.sort(costs[remaining])
        tail_cost = ordered_costs[:k].sum()
        if k:
            tail_cost = tail_cost + np.maximum(0, ordered_costs[k] - costs[remaining])
        eligible = remaining[costs[remaining] + tail_cost <= available_budget]
        scores = np.linalg.eigvalsh(gram[None] + increments[eligible])[:, 0]
        winner = int(eligible[np.argmax(scores)])
        selected.append(winner)
        available_budget -= costs[winner]
        gram += increments[winner]
        remaining = remaining[remaining != winner]
    return selected, {
        "probe_min_eigenvalue_before": before,
        "probe_min_eigenvalue_after": float(np.linalg.eigvalsh(gram)[0]),
        "budget_constrained": True,
    }


def check_dense_section(problem, model, pack):
    """Check active-node assembly against dense evaluation."""
    if problem.name == "le1":
        from cut_selection import residual as dense_residual
    else:
        from section_cuts import residual as dense_residual
    actual = pack["residuals"]["section"].detach()
    reference = dense_residual(problem, model).detach()
    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=3e-5)
    return float(torch.max(torch.abs(actual - reference)).cpu())
