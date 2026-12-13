"""Coordinate interior sampling, section selection, and checkpoint state."""

import agnostic_sampler
import mechanics_sampler
import section_cuts
from mechanics_sampler import array_hash as array_hash


def initialize_sampler(problem, seed):
    # Held-out evaluation uses fixed interior points.
    if problem.cfg["sampler"].get("enabled", True):
        agnostic_sampler.initialize(problem, seed)
    if section_cuts.enabled(problem):
        section_cuts.initialize(problem, seed)


def prepare_step(problem, step, model=None):
    record = None
    if problem.cfg["sampler"].get("enabled", True):
        record = agnostic_sampler.prepare(problem, step, model)
    if section_cuts.enabled(problem):
        record = dict(record or {}, **section_cuts.prepare(problem, step, model))
    return record


def sampling_state(problem):
    saved = mechanics_sampler.state(problem)
    if section_cuts.enabled(problem):
        saved = dict(saved or {}, section=section_cuts.state(problem))
    if hasattr(problem, "point_budget"):
        saved["point_budget"] = dict(problem.point_budget.committed)
    return saved


def restore_sampling(problem, saved):
    if section_cuts.enabled(problem):
        section_cuts.restore(problem, saved["section"])
        saved = {k: v for k, v in saved.items() if k not in ("section", "point_budget")}
    mechanics_sampler.restore(problem, saved)
