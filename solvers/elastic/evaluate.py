import copy
import numpy as np
import torch
from common import ROOT, tensor, diff
from physics import Problem, stress_le1


def trapezoidal_weights(x):
    w = np.empty_like(x)
    w[0] = (x[1] - x[0]) / 2
    w[-1] = (x[-1] - x[-2]) / 2
    w[1:-1] = (x[2:] - x[:-2]) / 2
    return w


def le1_weights(data, p):
    th, s = data[:, 0], data[:, 1]
    theta, radial = np.unique(th), np.unique(s)
    it, ir = np.searchsorted(theta, th), np.searchsorted(radial, s)
    ai, bi = p["inner_axes_mm"]
    ao, bo = p["outer_axes_mm"]
    a = ai + (ao - ai) * s
    b = bi + (bo - bi) * s
    jac = a * (bo - bi) * np.sin(th) ** 2 + b * (ao - ai) * np.cos(th) ** 2
    return trapezoidal_weights(theta)[it] * trapezoidal_weights(radial)[ir] * jac


def relative_squared(num, den):
    return float(np.sqrt(np.sum(num) / np.sum(den)))


class Evaluator:
    def __init__(self, problem):
        self.problem = problem
        cfg = copy.deepcopy(problem.cfg)
        cfg["sampler"]["enabled"] = False
        cfg["le1"]["interior_points"] = 512
        cfg["le1"]["points_per_boundary"] = 128
        cfg["truss72"]["points_per_member"] = 63
        cfg["truss72"].pop(
            "sampling", None
        )  # Preserve the original fixed held-out pool.
        self.independent = Problem(problem.name, cfg, problem.device, 918273)
        if problem.name == "le1":
            self.gt = np.loadtxt(
                ROOT / "data/LE1_GT_samples_201x81.csv", delimiter=",", comments="#"
            )
            self.w = le1_weights(self.gt, cfg["le1"])
            self.coords = self.gt[:, 2:4] / cfg["le1"]["length_scale_mm"]
        else:
            ref = np.load(ROOT / "data/truss_reference.npz")
            self.ugt = ref[f"u_{problem.case}"].copy()
            self.ngt = ref[f"N_{problem.case}"].copy()
            self.rgt = ref[f"R_{problem.case}"].copy()
            self.teval = np.broadcast_to(
                np.linspace(0, 1, 65)[None, :, None], (72, 65, 1)
            ).copy()
            self.tw = trapezoidal_weights(np.linspace(0, 1, 65))

    def __call__(self, model):
        old_mode = model.training
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = (
            torch.cuda.get_rng_state_all() if self.problem.device == "cuda" else []
        )
        model.eval()
        try:
            metrics, arrays = (
                self._le1(model) if self.problem.name == "le1" else self._truss(model)
            )
            # Separate held-out coordinates, never the training point pool.
            residuals = self.independent.residuals(model)
            for name, value in residuals.items():
                r = value.detach().cpu().numpy()
                metrics["independent_" + name + "_rms"] = float(np.sqrt(np.mean(r * r)))
            return metrics, arrays
        finally:
            model.train(old_mode)
            assert torch.equal(cpu_rng, torch.get_rng_state()), (
                "evaluation changed CPU RNG"
            )
            if cuda_rng:
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all())
                ), "evaluation changed CUDA RNG"

    def _le1(self, model):
        p = self.problem
        ulist, slist = [], []
        for start in range(0, len(self.coords), 2048):
            x = tensor(self.coords[start : start + 2048], p.device, True)
            u, s = stress_le1(model, x, p.cfg["le1"]["nu"], second=False)
            ulist.append(u.detach().cpu().numpy() * p.scale_u)
            slist.append(s.detach().cpu().numpy() * p.cfg["le1"]["stress_scale_MPa"])
        u = np.concatenate(ulist)
        s = np.concatenate(slist)
        ug, sg = self.gt[:, 4:6], self.gt[:, 6:9]
        du, ds = u - ug, s - sg
        w = self.w
        eu = relative_squared(w * np.sum(du * du, axis=1), w * np.sum(ug * ug, axis=1))
        factors = np.array([1.0, 1.0, 2.0])
        es = relative_squared(
            w * np.sum(ds * ds * factors, axis=1), w * np.sum(sg * sg * factors, axis=1)
        )
        nu = p.cfg["le1"]["nu"]

        def complementary_density(a):
            return (
                a[:, 0] ** 2
                + a[:, 1] ** 2
                - 2 * nu * a[:, 0] * a[:, 1]
                + 2 * (1 + nu) * a[:, 2] ** 2
            )

        ee = relative_squared(
            w * complementary_density(ds), w * complementary_density(sg)
        )
        metrics = dict(
            primary=max(eu, es),
            u_rel_l2=eu,
            stress_rel_l2=es,
            energy_rel=ee,
            max_u_abs_mm=float(np.max(np.abs(du))),
            max_stress_abs_MPa=float(np.max(np.abs(ds))),
        )
        arrays = dict(
            x_mm=self.gt[:, 2:4],
            u_mm=u,
            stress_MPa=s,
            gt_u_mm=ug,
            gt_stress_MPa=sg,
            area_weight_mm2=w,
        )
        return metrics, arrays

    def _truss(self, model):
        p = self.problem
        t = tensor(self.teval, p.device, True)
        q = model(t)
        dq = diff(q, t, create_graph=False).squeeze(-1).detach().cpu().numpy()
        field = q.squeeze(-1).detach().cpu().numpy() * p.scale_u
        force = dq * (p.E * p.A / p.length * p.scale_u)[:, None]
        u = model.joint_u.detach().cpu().numpy() * p.scale_u
        end_N = force[:, [0, -1]]
        internal = np.zeros((20, 3))
        for e, (i, j) in enumerate(p.conn):
            internal[i] -= end_N[e, 0] * p.direction[e]
            internal[j] += end_N[e, 1] * p.direction[e]
        reaction = internal - p.force
        eu = relative_squared((u - self.ugt) ** 2, self.ugt**2)
        weights = p.length[:, None] * self.tw[None, :]
        en = relative_squared(
            weights * (force - self.ngt[:, None]) ** 2,
            weights * np.broadcast_to(self.ngt[:, None] ** 2, force.shape),
        )
        du = u - self.ugt
        d_extension = np.sum(
            (du[p.conn[:, 1]] - du[p.conn[:, 0]]) * p.direction, axis=1
        )
        extension_gt = np.sum(
            (self.ugt[p.conn[:, 1]] - self.ugt[p.conn[:, 0]]) * p.direction, axis=1
        )
        ee = relative_squared(
            p.E * p.A / p.length * d_extension**2,
            p.E * p.A / p.length * extension_gt**2,
        )
        energy = float(
            np.sum(p.length / (2 * p.E * p.A) * np.sum(force**2 * self.tw, axis=1))
        )
        energy_gt = float(np.sum(p.length / (2 * p.E * p.A) * self.ngt**2))
        work = float(np.sum(p.force * u))
        max_reaction = float(
            np.max(
                np.abs(
                    reaction.reshape(-1)[p.fixed_dofs]
                    - self.rgt.reshape(-1)[p.fixed_dofs]
                )
            )
        )
        metrics = dict(
            primary=max(eu, en),
            u_rel_l2=eu,
            force_rel_l2=en,
            energy_rel=ee,
            energy_ratio=energy / energy_gt,
            work_over_2U=work / (2 * energy),
            max_support_reaction_error_lbf=max_reaction,
        )
        arrays = dict(
            X_in=p.X,
            conn=p.conn,
            u_in=u,
            member_t=self.teval[:, :, 0],
            axial_u_in=field,
            member_force_lbf=force,
            stress_psi=force / p.A[:, None],
            nodal_residual_lbf=reaction,
            gt_u_in=self.ugt,
            gt_force_lbf=self.ngt,
            gt_reaction_lbf=self.rgt,
        )
        return metrics, arrays
