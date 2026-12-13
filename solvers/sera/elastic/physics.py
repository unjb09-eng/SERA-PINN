import math
import numpy as np
import torch
from torch import nn
from common import ROOT, read, diff, tensor
from dynamic_sampling import initialize_sampler
import section_cuts
import point_budget

ADAPTIVE = ("section",)


class MLP(nn.Module):
    def __init__(self, inputs, outputs, cfg):
        super().__init__()
        dims = [inputs] + [cfg["width"]] * cfg["hidden_layers"] + [outputs]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layer = nn.Linear(a, b, dtype=torch.float32)
            nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.uniform_(layer.bias, -1.0 / math.sqrt(a), 1.0 / math.sqrt(a))
            layers.extend([layer, nn.Tanh()])
        self.net = nn.Sequential(*layers[:-1])

    def forward(self, x):
        return self.net(x)


class MemberMLP(nn.Module):
    """72 independent ordinary tanh MLPs, batched without changing their algebra."""

    def __init__(self, cfg, members=72, nodes=20):
        super().__init__()
        dims = [1] + [cfg["width"]] * cfg["hidden_layers"] + [1]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            w = torch.empty(members, a, b, dtype=torch.float32)
            for e in range(members):
                nn.init.xavier_normal_(w[e].T, gain=1.0)
            self.weights.append(nn.Parameter(w))
            bias = torch.empty(members, 1, b, dtype=torch.float32)
            nn.init.uniform_(bias, -1.0 / math.sqrt(a), 1.0 / math.sqrt(a))
            self.biases.append(nn.Parameter(bias))
        self.joint_u = nn.Parameter(
            torch.full((nodes, 3), cfg["trace_initial_value"], dtype=torch.float32)
        )

    def forward(self, t, member_indices=None):
        h = t
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.bmm(
                h, w if member_indices is None else w.index_select(0, member_indices)
            ) + (b if member_indices is None else b.index_select(0, member_indices))
            if k < len(self.weights) - 1:
                h = torch.tanh(h)
        return h


def make_model(name, cfg):
    return MLP(2, 2, cfg["le1"]) if name == "le1" else MemberMLP(cfg["truss72"])


def le1_interior(rng, n, cfg):
    ai, bi = cfg["inner_axes_mm"]
    ao, bo = cfg["outer_axes_mm"]
    accepted = []
    count = 0
    while count < n:
        xy = rng.random((max(2 * (n - count), 256), 2)) * [ao, bo]
        mask = (xy[:, 0] / ao) ** 2 + (xy[:, 1] / bo) ** 2 < 1
        mask &= (xy[:, 0] / ai) ** 2 + (xy[:, 1] / bi) ** 2 > 1
        keep = xy[mask]
        accepted.append(keep)
        count += len(keep)
    return np.concatenate(accepted)[:n] / cfg["length_scale_mm"]


def ellipse_boundary(rng, axes, n, length, outward):
    a, b = axes
    grid = np.linspace(0, math.pi / 2, 16385)
    speed = np.sqrt((a * np.sin(grid)) ** 2 + (b * np.cos(grid)) ** 2)
    arc = np.r_[0, np.cumsum((speed[:-1] + speed[1:]) / 2 * np.diff(grid))]
    theta = np.interp(rng.random(n) * arc[-1], arc, grid)
    xy = np.c_[a * np.cos(theta), b * np.sin(theta)]
    normal = np.c_[xy[:, 0] / a**2, xy[:, 1] / b**2]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return xy / length, normal * outward


def stress_le1(model, x, nu, second=True):
    u = model(x)
    du = diff(u[:, 0:1], x, create_graph=second)
    dv = diff(u[:, 1:2], x, create_graph=second)
    sxx = (du[:, 0:1] + nu * dv[:, 1:2]) / (1 - nu**2)
    syy = (dv[:, 1:2] + nu * du[:, 0:1]) / (1 - nu**2)
    sxy = (du[:, 1:2] + dv[:, 0:1]) / (2 * (1 + nu))
    return u, torch.cat([sxx, syy, sxy], dim=1)


def equilibrium_le1(stress, x):
    dxx = diff(stress[:, 0:1], x)
    dyy = diff(stress[:, 1:2], x)
    dxy = diff(stress[:, 2:3], x)
    return torch.cat([dxx[:, 0:1] + dxy[:, 1:2], dxy[:, 0:1] + dyy[:, 1:2]], dim=1)


def traction(stress, normal):
    return torch.stack(
        [
            stress[:, 0] * normal[:, 0] + stress[:, 2] * normal[:, 1],
            stress[:, 2] * normal[:, 0] + stress[:, 1] * normal[:, 1],
        ],
        dim=1,
    )


class Problem:
    def __init__(self, name, cfg, device, seed):
        self.name, self.cfg, self.device = name, cfg, device
        self.case = 0 if name == "le1" else int(name[-1])
        self.arrays = {}
        rng = np.random.default_rng(seed)
        if name == "le1":
            p = cfg["le1"]
            n = p["points_per_boundary"]
            L = p["length_scale_mm"]
            self.scale_u = p["stress_scale_MPa"] * L / p["E_MPa"]
            self.weights = p["loss_weights"]
            self.arrays["interior"] = le1_interior(rng, p["interior_points"], p)
            inner, ni = ellipse_boundary(rng, p["inner_axes_mm"], n, L, -1)
            outer, no = ellipse_boundary(rng, p["outer_axes_mm"], n, L, 1)
            ai, bi = p["inner_axes_mm"]
            ao, bo = p["outer_axes_mm"]
            x0 = np.c_[np.zeros(n), rng.uniform(bi, bo, n)] / L
            y0 = np.c_[rng.uniform(ai, ao, n), np.zeros(n)] / L
            self.arrays.update(
                boundary=np.concatenate([inner, outer, x0, y0]),
                normals=np.concatenate([ni, no]),
            )
            self.x = tensor(self.arrays["interior"], device, True)
            self.b = tensor(self.arrays["boundary"], device, True)
            self.normals = tensor(self.arrays["normals"], device)
            self.n = n
            self.leaves = [self.x, self.b]
            self.points_per_update = p["interior_points"] + 4 * n
        else:
            p = cfg["truss72"]
            data = read(ROOT / "data/truss_model.json")
            self.X = np.array(data["X_in"])
            self.conn = np.array(data["conn_zero_based"], int)
            self.E, self.A = np.array(data["E_psi"]), np.array(data["A_in2"])
            delta = self.X[self.conn[:, 1]] - self.X[self.conn[:, 0]]
            self.length = np.linalg.norm(delta, axis=1)
            self.direction = delta / self.length[:, None]
            self.scale_u = (
                p["force_scale_lbf"]
                * p["length_scale_in"]
                / (p["E_scale_psi"] * p["area_scale_in2"])
            )
            self.weights = p["loss_weights"]
            self.arrays["interior_t"] = rng.random((72, p["points_per_member"], 1))
            self.arrays["endpoint_t"] = np.broadcast_to(
                np.array([0.0, 1.0])[None, :, None], (72, 2, 1)
            ).copy()
            self.t = tensor(self.arrays["interior_t"], device, True)
            self.ends = tensor(self.arrays["endpoint_t"], device, True)
            self.inv_length2 = tensor(
                (p["length_scale_in"] / self.length) ** 2, device
            )[:, None, None]
            self.force_factor = tensor(
                self.E * self.A / self.length * self.scale_u / p["force_scale_lbf"],
                device,
            )[:, None]
            self.normal = tensor(self.direction, device)
            self.end_i = torch.tensor(self.conn[:, 0], device=device)
            self.end_j = torch.tensor(self.conn[:, 1], device=device)
            assembly = np.zeros((20, 3, 72, 2))
            for e, (i, j) in enumerate(self.conn):
                assembly[i, :, e, 0] = -self.direction[e]
                assembly[j, :, e, 1] = self.direction[e]
            self.assembly = tensor(assembly.reshape(60, 144), device)
            self.force = np.array(data["loads_lbf"][str(self.case)], float)
            self.force_bar = tensor(
                self.force.reshape(-1) / p["force_scale_lbf"], device
            )
            self.fixed_dofs = np.array(data["fixed_translation_dofs_zero_based"], int)
            self.free_dofs = np.setdiff1d(np.arange(60), self.fixed_dofs)
            self.fixed = torch.tensor(self.fixed_dofs, device=device)
            self.free = torch.tensor(self.free_dofs, device=device)
            self.leaves = [self.t, self.ends]
            self.points_per_update = 72 * (p["points_per_member"] + 2) + 20
        initialize_sampler(self, seed)

    def clear_input_grads(self):
        for x in self.leaves:
            x.grad = None

    def residuals(self, model, budgeted=False):
        section = point_budget.section_residual if budgeted else section_cuts.residual
        if self.name == "le1":
            interior = point_budget.continuum_batch(self)[0] if budgeted else self.x
            _, si = stress_le1(model, interior, self.cfg["le1"]["nu"])
            eq = equilibrium_le1(si, interior)
            ub, sb = stress_le1(model, self.b, self.cfg["le1"]["nu"])
            n = self.n
            tr = traction(sb[: 2 * n], self.normals)
            target = torch.cat(
                [torch.zeros_like(self.normals[:n]), self.normals[n:]], dim=0
            )
            # Remaining symmetry conditions: normal displacement and shear traction.
            rtr = torch.cat([(tr - target).reshape(-1), sb[2 * n :, 2]])
            rd = torch.cat([ub[2 * n : 3 * n, 0], ub[3 * n :, 1]])
            out = dict(equilibrium=eq, traction=rtr, dirichlet=rd)
            if section_cuts.enabled(self):
                out["section"] = section(self, model)
            return out
        if budgeted:
            rmember, self.active_importance = point_budget.truss_equilibrium(
                self, model
            )
        else:
            selected = (
                self.member_indices
                if hasattr(self, "member_indices")
                and self.cfg["sampler"]["condition"] in ADAPTIVE
                else None
            )
            wi = model(self.t, selected)
            dw = diff(wi, self.t)
            scale = (
                self.inv_length2
                if selected is None
                else self.inv_length2.index_select(0, selected)
            )
            rmember = diff(dw, self.t) * scale
        we_raw = model(self.ends)
        we = we_raw.squeeze(-1)
        d_end = diff(we_raw, self.ends).squeeze(-1)
        N = d_end * self.force_factor
        fint = self.assembly @ N.reshape(-1)
        joint = model.joint_u
        projection = torch.stack(
            [
                (joint[self.end_i] * self.normal).sum(1),
                (joint[self.end_j] * self.normal).sum(1),
            ],
            dim=1,
        )
        out = dict(
            member_equilibrium=rmember,
            joint_equilibrium=(fint - self.force_bar)[self.free],
            compatibility=we - projection,
            dirichlet=joint.reshape(-1)[self.fixed],
        )
        if section_cuts.enabled(self):
            out["section"] = section(self, model)
        return out

    def loss(self, model):
        residuals = self.residuals(model, budgeted=True)
        importance = {}
        key = "equilibrium" if self.name == "le1" else "member_equilibrium"
        if hasattr(self, "importance") and self.cfg["sampler"]["condition"] in ADAPTIVE:
            importance[key] = (
                self.importance[: self.point_budget.pde]
                if self.name == "le1"
                else self.active_importance
            )
        terms = {
            name: (value.square() * importance[name]).mean()
            if name in importance
            else value.square().mean()
            for name, value in residuals.items()
        }
        total = sum(self.weights[name] * value for name, value in terms.items())
        return total, dict(residuals=residuals, terms=terms, importance=importance)
