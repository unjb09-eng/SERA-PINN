"""Compute the normalized RMS section imbalances in Table 2 for one training run.

Both outputs are percentages. Average the per-run percentages over the ten
seeds to reproduce the table. The plate also requires the adjacent final.pt
checkpoint because the integration points lie off the saved prediction mesh.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

PROBLEMS = ("beam2d", "le1", "truss72_lc1", "truss72_lc2")
TRUSS_MODEL = Path(__file__).resolve().parent / "data" / "truss_model.json"
BEAM = {"L_m": 1.2, "D_m": 0.3, "thickness_m": 1.0, "P_N": 1000.0}
PLATE = {
    "inner_axes_mm": [2000.0, 1000.0],
    "outer_axes_mm": [3250.0, 2750.0],
    "stress_scale_MPa": 10.0,
    "length_scale_mm": 3250.0,
    "E_MPa": 210000.0,
    "nu": 0.3,
    "hidden_layers": 4,
    "width": 64,
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def gauss_unit(count):
    points, weights = np.polynomial.legendre.leggauss(count)
    return (1.0 + points) / 2.0, weights / 2.0


def cross_2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def normalized_rms(values, weights):
    return 100.0 * np.sqrt(weights @ (values**2))


def beam_balance(reference):
    """Use the 96 beam stations with 32 Gauss points through the depth."""
    spec = BEAM
    length, depth, thickness, load = (spec[key] for key in ("L_m", "D_m", "thickness_m", "P_N"))
    u, wx = gauss_unit(96)
    v, wy = gauss_unit(32)
    x, y, wy = u * length, (v - 0.5) * depth, wy * depth
    coordinates = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x))))
    np.testing.assert_allclose(coordinates, reference["x_m"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        np.outer(wx * length, wy).ravel(), reference["area_weight_m2"], rtol=0, atol=1e-14
    )
    normalizer = np.array([load, load * length])
    target = np.column_stack((np.full(len(x), -load), load * (length - x)))

    def balance(stress):
        field = stress.astype(np.float64).reshape(len(x), len(y), 3)
        resultants = thickness * np.column_stack((field[:, :, 2] @ wy, field[:, :, 0] @ (y * wy)))
        return (resultants - target) / normalizer

    ground_truth_gap = float(np.max(np.abs(balance(reference["gt_stress_Pa"]))))
    assert ground_truth_gap < 2e-13
    return normalized_rms(balance(reference["stress_Pa"]), wx)


def truss_balance(problem, reference):
    """Balance the structure above each of 63 horizontal cuts per story."""
    spec = read_json(TRUSS_MODEL)
    nodes = np.array(spec["X_in"], dtype=np.float64)
    connectivity = np.array(spec["conn_zero_based"], dtype=int)
    loads = np.array(spec["loads_lbf"][problem[-1]], dtype=np.float64)
    supports = np.unique(np.array(spec["fixed_translation_dofs_zero_based"]) // 3)
    starts, ends = connectivity.T
    a, b = nodes[starts], nodes[ends]
    edges = b - a
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    levels = np.unique(nodes[:, 2])
    t = np.linspace(0.0, 1.0, 65)
    assert len(levels) == 5 and np.all(nodes[supports, 2] == levels[0])
    assert np.array_equal(reference["X_in"], nodes) and np.array_equal(
        reference["conn"], connectivity
    )
    assert np.array_equal(reference["member_t"], np.broadcast_to(t, (len(connectivity), len(t))))
    force_scale = np.linalg.norm(loads, axis=1).sum()
    moment_scale = force_scale * np.linalg.norm(np.ptp(nodes, axis=0))

    member_ids, point_ids, tangents, levers, external_forces, external_moments = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for lower, upper in zip(levels[:-1], levels[1:]):
        for ratio in t[1:-1]:
            height = lower + (upper - lower) * ratio
            above = nodes[:, 2] > height
            assert not above[supports].any()
            crossed = np.flatnonzero(above[starts] != above[ends])
            local = (height - a[crossed, 2]) / edges[crossed, 2]
            indices = np.rint(64.0 * local).astype(int)
            assert len(crossed) == 12 and np.all((indices > 0) & (indices < 64))
            np.testing.assert_array_equal(t[indices], local)
            center = np.r_[nodes[:, :2].mean(axis=0), height]
            intersection = a[crossed] + local[:, None] * edges[crossed]
            direction = unit[crossed] * np.where(above[starts[crossed]], 1.0, -1.0)[:, None]
            member_ids.append(crossed)
            point_ids.append(indices)
            tangents.append(direction)
            levers.append(np.cross(intersection - center, direction))
            external_forces.append(loads[above].sum(axis=0))
            external_moments.append(np.cross(nodes[above] - center, loads[above]).sum(axis=0))

    member_ids, point_ids = np.array(member_ids), np.array(point_ids)
    tangents, levers = np.array(tangents), np.array(levers)
    external_forces, external_moments = np.array(external_forces), np.array(external_moments)
    weights = np.full(len(member_ids), 1.0 / len(member_ids))

    def balance(field):
        magnitudes = field[member_ids, point_ids]
        force = np.einsum("se,sei->si", magnitudes, tangents) + external_forces
        moment = np.einsum("se,sei->si", magnitudes, levers) + external_moments
        return force / force_scale, moment / moment_scale

    fem = np.broadcast_to(reference["gt_force_lbf"][:, None], reference["member_t"].shape)
    ground_truth_gap = max(float(np.max(np.abs(r))) for r in balance(fem))
    assert ground_truth_gap < 1e-12
    field = reference["member_force_lbf"]
    force, moment = balance(field)
    # The cutting plane is horizontal: z force is normal and z moment is torsion.
    two_metrics = np.stack(
        (np.linalg.norm(force[:, :2], axis=1), np.linalg.norm(moment[:, :2], axis=1)), axis=1
    )
    return normalized_rms(two_metrics, weights)


def plate_balance(reference, path):
    """Reconstruct the trained displacement field and its stresses on 96 chords."""
    import torch
    from torch import nn

    checkpoint = path / "final.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LE1 requires {checkpoint} to evaluate stress along the chords.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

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

    def diff(y, x, create_graph=True):
        return torch.autograd.grad(
            y, x, torch.ones_like(y), create_graph=create_graph, retain_graph=True
        )[0]

    def stress_le1(model, x, nu, second=True):
        u = model(x)
        du = diff(u[:, 0:1], x, create_graph=second)
        dv = diff(u[:, 1:2], x, create_graph=second)
        sxx = (du[:, 0:1] + nu * dv[:, 1:2]) / (1 - nu**2)
        syy = (dv[:, 1:2] + nu * du[:, 0:1]) / (1 - nu**2)
        sxy = (du[:, 1:2] + dv[:, 0:1]) / (2 * (1 + nu))
        return u, torch.cat([sxx, syy, sxy], dim=1)

    spec = PLATE
    outer = np.array(spec["outer_axes_mm"])
    inner = np.array(spec["inner_axes_mm"])
    traction_scale = spec["stress_scale_MPa"]
    length = spec["length_scale_mm"]
    angles = (30, 45, 60)
    offset_fraction, offset_weights = gauss_unit(32)
    arc_q, arc_w = gauss_unit(64)
    theta_quarter = np.pi * arc_q / 2.0
    perimeter_speed = np.linalg.norm(
        np.column_stack((-outer[0] * np.sin(theta_quarter), outer[1] * np.cos(theta_quarter))),
        axis=1,
    )
    force_scale = traction_scale * np.pi / 2.0 * (arc_w @ perimeter_speed)
    moment_scale = force_scale * length

    normals = np.repeat(
        np.column_stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles)))),
        len(offset_fraction),
        axis=0,
    )
    tangents = np.column_stack((-normals[:, 1], normals[:, 0]))
    outer_support = np.linalg.norm(outer * normals, axis=1)
    inner_support = np.linalg.norm(inner * normals, axis=1)
    axis_support = np.max(outer * normals, axis=1)
    minimum_offset = np.maximum(axis_support, inner_support)
    offset = minimum_offset + np.tile(offset_fraction, len(angles)) * (
        outer_support - minimum_offset
    )
    assert np.all(offset > np.maximum(axis_support, inner_support))
    center = (offset / outer_support**2)[:, None] * outer**2 * normals
    half_width = np.sqrt(
        (1.0 - (offset / outer_support) ** 2) / np.sum((tangents / outer) ** 2, axis=1)
    )

    theta_center = np.arctan2(outer[1] * normals[:, 1], outer[0] * normals[:, 0])
    theta_radius = np.arccos(offset / outer_support)
    assert np.all(theta_center - theta_radius > 0)
    assert np.all(theta_center + theta_radius < np.pi / 2)
    theta = theta_center[:, None] + theta_radius[:, None] * (2.0 * arc_q - 1.0)
    arc_points = np.stack((outer[0] * np.cos(theta), outer[1] * np.sin(theta)), axis=2)
    # The outward normal's line-length element on the ellipse.
    arc_density = traction_scale * np.stack(
        (outer[1] * np.cos(theta), outer[0] * np.sin(theta)), axis=2
    )
    arc_weights = 2.0 * theta_radius[:, None] * arc_w[None, :]
    outer_force = np.sum(arc_weights[:, :, None] * arc_density, axis=1)
    outer_moment = np.sum(
        arc_weights * cross_2d(arc_points - center[:, None, :], arc_density), axis=1
    )
    section_weights = np.tile(offset_weights / len(angles), len(angles))

    def chord(order):
        q, w = gauss_unit(order)
        lever = ((2.0 * q - 1.0)[None, :] * half_width[:, None])[:, :, None] * tangents[
            :, None, :
        ]
        points = center[:, None, :] + lever
        assert np.all(points > 0)
        assert np.all(np.sum((points / inner) ** 2, axis=2) > 1)
        assert np.all(np.sum((points / outer) ** 2, axis=2) < 1)
        return points, lever, 2.0 * half_width[:, None] * w[None, :]

    grid = chord(64)
    coarser = chord(32)
    normal_x, normal_y = normals[:, 0, None], normals[:, 1, None]

    def net_resultants(stress, quadrature):
        _points, lever, w = quadrature
        xx, yy, xy = stress.reshape((*w.shape, 3)).transpose(2, 0, 1)
        # The free cap lies toward +n, so the chord's outward normal is -n.
        traction = -np.stack(
            (xx * normal_x + xy * normal_y, xy * normal_x + yy * normal_y), axis=2
        )
        force = np.sum(w[:, :, None] * traction, axis=1) + outer_force
        moment = np.sum(w * cross_2d(lever, traction), axis=1) + outer_moment
        return force, moment

    def balance(stress, quadrature):
        force, moment = net_resultants(stress, quadrature)
        return np.column_stack(
            (np.sum(force * tangents, axis=1) / force_scale, moment / moment_scale)
        )

    # A constant isotropic field exactly balances uniform normal loading of each cap.
    isotropic = np.broadcast_to([traction_scale, traction_scale, 0.0], (*grid[2].shape, 3))
    exact_force, exact_moment = net_resultants(isotropic, grid)
    exact_gap = max(
        np.max(np.abs(exact_force / force_scale)), np.max(np.abs(exact_moment / moment_scale))
    )
    assert exact_gap < 2e-13

    verified_points = np.arange(0, len(reference["x_mm"]), 32)
    local_coords = np.concatenate(
        (reference["x_mm"][verified_points], grid[0].reshape(-1, 2), coarser[0].reshape(-1, 2))
    )
    count_verified = len(verified_points)
    count_main = grid[0].size // 2
    safe_numpy = [
        np.ndarray,
        np.dtype,
        (np._core.multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        *(type(np.dtype(dtype)) for dtype in ("float32", "float64", "int32", "int64", "bool")),
    ]

    with torch.serialization.safe_globals(safe_numpy):
        snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if snapshot["problem"] != "le1" or snapshot["step"] != 300_000:
        raise ValueError("Expected the LE1 checkpoint at step 300000.")
    cfg = snapshot["config"]["le1"]
    if any(cfg[key] != value for key, value in spec.items()):
        raise ValueError("Plate geometry, material or network differs from the benchmark.")
    assert all(
        v.device.type == "cpu" and v.dtype == torch.float32 for v in snapshot["model"].values()
    )
    model = MLP(2, 2, cfg)
    model.load_state_dict(snapshot["model"], strict=True)
    model.double().eval().requires_grad_(False)
    blocks = []
    for start in range(0, len(local_coords), 2048):
        coords = torch.tensor(
            local_coords[start : start + 2048] / length,
            dtype=torch.float64,
            device="cpu",
            requires_grad=True,
        )
        _, stress = stress_le1(model, coords, spec["nu"], second=False)
        blocks.append(stress.detach().numpy() * traction_scale)
    verified, main, coarse = np.split(
        np.concatenate(blocks), [count_verified, count_verified + count_main]
    )
    replay_gap = float(np.max(np.abs(verified - reference["stress_MPa"][verified_points])))
    assert replay_gap < 0.015, (path, replay_gap)
    main_rms = normalized_rms(balance(main, grid), section_weights)
    coarse_rms = normalized_rms(balance(coarse, coarser), section_weights)
    np.testing.assert_allclose(main_rms, coarse_rms, rtol=1e-4, atol=2e-6, err_msg=str(path))
    return main_rms


def section_balance(problem, predictions):
    """Return normalized shear-force and bending-moment imbalances in percent."""
    if problem not in PROBLEMS:
        raise ValueError(f"Unknown problem {problem!r}")
    predictions = Path(predictions)
    with np.load(predictions, allow_pickle=False) as data:
        if problem == "beam2d":
            values = beam_balance(data)
        elif problem == "le1":
            values = plate_balance(data, predictions.parent)
        else:
            values = truss_balance(problem, data)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite normalized section imbalance.")
    return {
        "problem": problem,
        "shear_force_percent": float(values[0]),
        "bending_moment_percent": float(values[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=PROBLEMS)
    parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Path to predictions.npz from one run. For le1 keep final.pt alongside it.",
    )
    args = parser.parse_args()
    if args.problem == "le1":
        import torch

        torch.set_num_interop_threads(1)
    print(json.dumps(section_balance(args.problem, args.predictions), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
