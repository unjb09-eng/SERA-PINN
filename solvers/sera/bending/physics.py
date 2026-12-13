import numpy as np
from common import tensor
from dynamic_sampling import initialize_sampler
import section_cuts
import point_budget
from base_physics import MLP, stress_le1, equilibrium_le1, traction


def make_model(name, cfg):
    assert name == "beam2d"
    return MLP(2, 2, cfg["beam"])


class Problem:
    def __init__(self, name, cfg, device, seed):
        assert name == "beam2d"
        self.name, self.cfg, self.device = name, cfg, device
        p = cfg["beam"]
        self.weights = dict(p["loss_weights"])
        L, D, t, E, nu, P = [
            p[k] for k in ["L_m", "D_m", "thickness_m", "E_Pa", "nu", "P_N"]
        ]
        self.scale_x = L
        self.scale_s = p["stress_scale_Pa"]
        self.scale_u = self.scale_s * L / E
        I = t * D**3 / 12
        self.n = p["points_per_boundary"]
        rng = np.random.default_rng(seed)
        n = self.n
        interior = rng.random((p["interior_points"], 2)) * [L, D] + [0, -D / 2]
        right = np.c_[np.full(n, L), rng.uniform(-D / 2, D / 2, n)]
        top = np.c_[rng.uniform(0, L, n), np.full(n, D / 2)]
        bottom = np.c_[rng.uniform(0, L, n), np.full(n, -D / 2)]
        left = np.c_[np.zeros(n), rng.uniform(-D / 2, D / 2, n)]
        b = np.concatenate([right, top, bottom, left])
        normals = np.repeat(
            [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0]], n, axis=0
        )
        targets = np.zeros((3 * n, 2))
        targets[:n, 1] = -P / (2 * I) * (D * D / 4 - right[:, 1] ** 2) / self.scale_s

        y = left[:, 1]
        trace = (
            np.c_[
                P * y * (2 + nu) * (y * y - D * D / 4) / (6 * E * I),
                -P * nu * L * y * y / (2 * E * I),
            ]
            / self.scale_u
        )
        self.arrays = dict(
            interior_xy=interior / L,
            boundary_xy=b / L,
            boundary_normals=normals,
            prescribed_traction=targets,
            prescribed_left_displacement=trace,
        )
        self.x = tensor(interior / L, device, True)
        self.b = tensor(b / L, device, True)
        self.normals = tensor(normals, device)
        self.target_t = tensor(targets, device)
        self.target_u = tensor(trace, device)
        self.leaves = [self.x, self.b]
        self.points_per_update = len(interior) + len(b)
        initialize_sampler(self, seed)

    def clear_input_grads(self):
        for x in self.leaves:
            x.grad = None

    def residuals(self, model, budgeted=False):
        nu = self.cfg["beam"]["nu"]
        n = self.n
        interior = point_budget.continuum_batch(self)[0] if budgeted else self.x
        _, si = stress_le1(model, interior, nu)
        ub, sb = stress_le1(model, self.b, nu)
        out = dict(
            equilibrium=equilibrium_le1(si, interior),
            traction=(
                traction(sb[: 3 * n], self.normals[: 3 * n]) - self.target_t
            ).reshape(-1),
            dirichlet=(ub[3 * n :] - self.target_u).reshape(-1),
        )
        if section_cuts.enabled(self):
            section = (
                point_budget.section_residual if budgeted else section_cuts.residual
            )
            out["section"] = section(self, model)
        return out

    def loss(self, model):
        residuals = self.residuals(model, budgeted=True)
        importance = {}

        if hasattr(self, "importance") and self.cfg["sampler"]["condition"] in (
            "section",
        ):
            importance["equilibrium"] = self.importance[: self.point_budget.pde]
        terms = {
            name: (value.square() * importance[name]).mean()
            if name in importance
            else value.square().mean()
            for name, value in residuals.items()
        }
        total = sum(self.weights[k] * v for k, v in terms.items())
        return total, dict(residuals=residuals, terms=terms, importance=importance)
