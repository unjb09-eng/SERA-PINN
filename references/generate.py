"""Generate reference fields on the CPU without changing the evaluation data."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = {
    "beam2d": "BENDING_GT_gauss96x32.npz",
    "le1": "LE1_GT_samples_201x81.csv",
    "truss72": "truss_reference.npz",
}


def generate(case, path):
    import numpy as np

    if case == "beam2d":
        from cantilever import quadrature

        fields = quadrature()
        with path.open("xb") as f:
            np.savez_compressed(f, **fields)
    elif case == "le1":
        from plate import samples

        fields = samples()
        columns = "theta_param,t_param,x_mm,y_mm,ux_mm,uy_mm,sxx_MPa,syy_MPa,sxy_MPa"
        with path.open("x", encoding="utf-8", newline="") as f:
            np.savetxt(f, fields, delimiter=",", header=columns, fmt="%.12e")
    elif case == "truss72":
        from truss import solve_cases

        fields = solve_cases(ROOT / "data" / "truss_model.json")
        with path.open("xb") as f:
            np.savez(f, **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*OUTPUTS, "all"], nargs="?", default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "references")
    args = parser.parse_args()
    cases = list(OUTPUTS) if args.case == "all" else [args.case]
    dest = args.output_dir.resolve()
    data = (ROOT / "data").resolve()
    if dest == data or data in dest.parents:
        parser.error("Choose an output folder outside data/.")
    for case in cases:
        if (dest / OUTPUTS[case]).exists():
            parser.error(f"{OUTPUTS[case]} already exists. Choose another --output-dir.")
    dest.mkdir(parents=True, exist_ok=True)
    for case in cases:
        path = dest / OUTPUTS[case]
        generate(case, path)
        print(path)


if __name__ == "__main__":
    main()
