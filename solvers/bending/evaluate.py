import copy
import numpy as np
import torch
from common import ROOT, tensor
from physics import Problem, stress_le1


class Evaluator:
    def __init__(self, problem):
        self.problem = problem
        cfg = copy.deepcopy(problem.cfg)
        cfg["sampler"]["enabled"] = False
        cfg["beam"]["interior_points"] = 512
        cfg["beam"]["points_per_boundary"] = 128
        self.independent = Problem(problem.name, cfg, problem.device, 918273)
        ref = np.load(ROOT / "data/BENDING_GT_gauss96x32.npz")
        self.xy = ref["x_m"].copy()
        self.u = ref["u_m"].copy()
        self.s = ref["stress_Pa"].copy()
        self.w = ref["area_weight_m2"].copy()

    def __call__(self, model):
        mode = model.training
        cpu = torch.get_rng_state().clone()
        cuda = torch.cuda.get_rng_state_all() if self.problem.device == "cuda" else []
        model.eval()
        try:
            p = self.problem
            us = []
            ss = []
            for start in range(0, len(self.xy), 2048):
                x = tensor(self.xy[start : start + 2048] / p.scale_x, p.device, True)
                u, s = stress_le1(model, x, p.cfg["beam"]["nu"], second=False)
                us.append(u.detach().cpu().numpy() * p.scale_u)
                ss.append(s.detach().cpu().numpy() * p.scale_s)
            u = np.concatenate(us)
            s = np.concatenate(ss)
            du = u - self.u
            ds = s - self.s
            w = self.w
            fac = np.array([1.0, 1.0, 2.0])
            eu = float(
                np.sqrt(
                    np.sum(w * np.sum(du * du, axis=1))
                    / np.sum(w * np.sum(self.u**2, axis=1))
                )
            )
            es = float(
                np.sqrt(
                    np.sum(w * np.sum(ds * ds * fac, axis=1))
                    / np.sum(w * np.sum(self.s**2 * fac, axis=1))
                )
            )
            nu = p.cfg["beam"]["nu"]

            def energy(a):
                return (
                    a[:, 0] ** 2
                    + a[:, 1] ** 2
                    - 2 * nu * a[:, 0] * a[:, 1]
                    + 2 * (1 + nu) * a[:, 2] ** 2
                )

            ee = float(np.sqrt(np.sum(w * energy(ds)) / np.sum(w * energy(self.s))))
            metrics = dict(
                primary=max(eu, es),
                u_rel_l2=eu,
                stress_rel_l2=es,
                energy_rel=ee,
                max_u_abs_m=float(np.max(np.abs(du))),
                max_stress_abs_Pa=float(np.max(np.abs(ds))),
            )
            for name, value in self.independent.residuals(model).items():
                a = value.detach().cpu().numpy()
                metrics["independent_" + name + "_rms"] = float(np.sqrt(np.mean(a * a)))
            arrays = dict(
                x_m=self.xy,
                u_m=u,
                stress_Pa=s,
                gt_u_m=self.u,
                gt_stress_Pa=self.s,
                area_weight_m2=w,
            )
            return metrics, arrays
        finally:
            model.train(mode)
            assert torch.equal(cpu, torch.get_rng_state()), "evaluation changed CPU RNG"
            if cuda:
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(cuda, torch.cuda.get_rng_state_all())
                )
