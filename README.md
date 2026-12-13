# SERA-PINN

Implementation of *Stress-gradient and Equilibrium-Residual Adaptive Sampling for PINNs* for static linear elasticity. The fixed-budget method combines stress gradients and equilibrium residuals for interior sampling with force and moment balance on 16 of 64 candidate sections.

## Benchmarks

| Problem | `--problem` | Reference solution |
|---|---|---|
| Cantilever Bending | `beam2d` | Analytical plane-stress displacement and stress fields |
| Elliptical Plate in Tension | `le1` | NAFEMS LE1, degree-eight finite elements on a 48 × 16 mesh |
| 72-Bar Truss Load 1 | `truss72_lc1` | Direct stiffness solution for a corner load of (22,241, 22,241, −22,241) N |
| 72-Bar Truss Load 2 | `truss72_lc2` | Direct stiffness solution for a downward force of 22,241 N at each of the four top joints |

The two truss cases share the geometry, member properties and supports from the [Nastran CoFE 72-bar example](https://github.com/vtpasquale/NASTRAN_CoFE/blob/version5/examples/0001_72_bar_truss_analysis/seventyTwoBarTruss.bdf). The [example documentation](https://vtpasquale.github.io/NASTRAN_CoFE/2._Examples/a._Analysis/3._72-Bar_Truss_Analysis/) describes the benchmark from [Fox and Schmit (1966)](https://doi.org/10.2514/3.28550). The original input uses 5,000 lbf per nonzero component. The values above are rounded to the nearest newton.

## Setup

Use a clean Python environment. The training environment used PyTorch 2.11.0 with CUDA 12.8, NumPy 2.5.2 and SciPy 1.18.0. For a CUDA 12.8 installation, run the following commands from the repository root.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python train.py --method sera --problem beam2d --check
```

The `--check` flag loads the configuration and reference data on the CPU without starting training. A CUDA run expects one visible GPU. Training uses FP32 with TF32 disabled.

## Run the experiments

Each command runs one seed in a separate process. The paper uses seeds 1234 through 1243 and 300,000 Adam updates per run.

```bash
python train.py --method sera --problem beam2d      --seed 1234
python train.py --method sera --problem le1         --seed 1234
python train.py --method sera --problem truss72_lc1 --seed 1234
python train.py --method sera --problem truss72_lc2 --seed 1234
```

All seven methods support all four problems. Replace `--method sera` in any command to run a baseline.

| Method | `--method` |
|---|---|
| Uniform (Every Step) | `uniform` |
| Uniform (Fixed) | `fixed` |
| Fixed LHS | `lhs` |
| RAR-G | `rar_g` |
| RAD | `rad` |
| R3 | `r3` |
| SERA-PINN | `sera` |

SERA-PINN uses 3,072 network inputs per update for the two continuum problems and 1,296 for each truss case. These totals include boundary, section and interior inputs and any diagnostic evaluations in that update. See [point_budget.py](samplers/sera/point_budget.py) for the allocation and [sera.json](configs/sera.json) for the section selection settings.

## Evaluate a run

Outputs are written to `outputs/<method>/<problem>/seed<seed>/`. Use `--output` to specify a fresh destination.

- **Table 1.** Read `metrics.stress_rel_l2` in `summary.json` for the continuum problems and `metrics.force_rel_l2` for both truss cases. Every truss member has the same cross-sectional area, so the relative axial force and stress errors coincide. Multiply the mean over the ten seeds by 100 to obtain the percentage.
- **Table 2.** Run the command below for each seed and average the returned shear force and bending moment percentages separately. For the plate, keep `final.pt` beside `predictions.npz` to evaluate stresses at the integration points.

```bash
python section_balance.py --problem truss72_lc2 --predictions outputs/sera/truss72_lc2/seed1234/predictions.npz
```

## Reference solutions

The training scripts read the benchmark inputs and evaluation data in [data](data/). The reference displacement and stress fields are used for evaluation only. Regenerate the fields in a separate output directory with the following command.

```bash
python references/generate.py all
```

The individual targets are `beam2d`, `le1` and `truss72`. The truss solver produces distinct displacements, member forces and reactions for Load 1 and Load 2 in the same archive. The default destination is `outputs/references/`.
